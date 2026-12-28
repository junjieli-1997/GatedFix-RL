"""Unified 5-tool multi-turn repair environment (100% identical in Training and PatchEval).

Online tools exposed to the agent (zero Docker required on GPU node):
  1. view(path, start, end)
  2. search(pattern, path)
  3. run_sast(path)
  4. edit(path, old_str, new_str)   -> instant ast.parse syntax check
  5. submit()                       -> emits standard `diff --git` patch

In training mode (track_backend_deltas=True), the environment silently evaluates
functional tests & primary SAST after each edit to record delta_func and delta_sast
for step-level delta process weighting, WITHOUT exposing test outputs to the agent.
"""

from __future__ import annotations

import copy
import difflib
import json
import re
from typing import Dict, List, Optional, Tuple

from .protocol import EXAMPLES, parse_action
from .rewards import compute_additive_reward, compute_gated_reward
from .sandbox import LightweightSandbox, check_syntax
from .sast_scanner import FastSastScanner, check_anti_hacking
from .schemas import RepairTask, RewardBreakdown, ToolCall, ToolResult


# Unified pure-XML tool call formats (zero JSON escaping for 4B models):
#   <view path="app.py" start="1" end="120"/>
#   <search pattern="def foo" path="app.py"/>
#   <run_sast path="app.py"/>
#   <edit path="app.py"><old>...</old><new>...</new></edit>
#   <submit/>
# Also backward-compatible with legacy <tool name="...">{json}</tool> calls.
_XML_ATTR_RE = re.compile(r'([a-z_]+)\s*=\s*["\']([^"\']*)["\']', re.IGNORECASE)
_XML_SIMPLE_TAG_RE = re.compile(
    r"<(view|search|run_sast|submit)\b([^>]*?)(?:/\s*>|>\s*</\1>)",
    re.DOTALL | re.IGNORECASE,
)
_EDIT_BLOCK_RE = re.compile(
    r'<edit\s+path=["\']([^"\']+)["\']\s*>\s*<old>(.*?)</old>\s*<new>(.*?)</new>\s*</edit>',
    re.DOTALL | re.IGNORECASE,
)
_TOOL_EDIT_XML_RE = re.compile(
    r'<tool\s+name=["\']edit["\'][^>]*>.*?<old>(.*?)</old>\s*<new>(.*?)</new>.*?</tool>',
    re.DOTALL | re.IGNORECASE,
)
_TOOL_JSON_RE = re.compile(
    r'<tool\s+name=["\']([a-z_]+)["\']\s*>(.*?)</tool>',
    re.DOTALL | re.IGNORECASE,
)
_TOOL_SELF_CLOSING_RE = re.compile(
    r'<tool\s+name=["\']([a-z_]+)["\']\s*/\s*>',
    re.IGNORECASE,
)
_SELF_CLOSING_RE = re.compile(r"<(run_sast|submit)\s*/?>", re.IGNORECASE)
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def _parse_xml_attrs(attr_str: str) -> Dict[str, object]:
    attrs: Dict[str, object] = {}
    for k, v in _XML_ATTR_RE.findall(attr_str or ""):
        k_low = k.lower()
        if k_low in ("start", "end"):
            try:
                attrs[k_low] = int(v)
            except ValueError:
                attrs[k_low] = v
        else:
            attrs[k_low] = v
    return attrs


def strip_thinking(text: str) -> str:
    """Remove Qwen3/3.5 <think>...</think> blocks before parsing tool tags."""
    cleaned = _THINK_BLOCK_RE.sub("", text)
    # Handle truncated unclosed <think> if max_tokens cut off mid-thought
    if "<think>" in cleaned and "</think>" not in cleaned:
        cleaned = cleaned.split("<think>", 1)[0]
    return cleaned.strip()


def parse_tool_call(text: str, profile: str = "m0.5") -> Optional[ToolCall]:
    if profile in ("m0", "route1"):
        return _parse_xml(text, extended=profile == "route1")
    if profile != "m0.5":
        raise ValueError(f"Unknown profile: {profile}")
    cleaned = text.strip()
    if cleaned.startswith("<think>"):
        cleaned = cleaned.partition("</think>")[2].strip()
    return parse_action(cleaned, _parse_xml)


def _parse_xml(text: str, extended: bool = True) -> Optional[ToolCall]:
    """Parse one tool call from assistant output (ignoring <think>...</think> reasoning)."""
    text = strip_thinking(text)

    # 1. Unified pure-XML <edit path="..."><old>...</old><new>...</new></edit>
    m_edit = _EDIT_BLOCK_RE.search(text)
    if m_edit:
        return ToolCall(
            name="edit",
            args={
                "path": m_edit.group(1).strip(),
                "old_str": m_edit.group(2),
                "new_str": m_edit.group(3),
            },
            raw_text=m_edit.group(0),
        )

    # 2. Tolerate nested <tool name="edit">...<old>...</old><new>...</new>...</tool>
    m_tedit = _TOOL_EDIT_XML_RE.search(text) if extended else None
    if m_tedit:
        p_match = re.search(r'path\s*=\s*["\']([^"\']+)["\']', m_tedit.group(0))
        return ToolCall(
            name="edit",
            args={
                "path": p_match.group(1).strip() if p_match else "",
                "old_str": m_tedit.group(1),
                "new_str": m_tedit.group(2),
            },
            raw_text=m_tedit.group(0),
        )

    # 3. Unified pure-XML <view .../>, <search .../>, <run_sast .../>, <submit/>
    m_xml = _XML_SIMPLE_TAG_RE.search(text) if extended else None
    if m_xml:
        name = m_xml.group(1).strip().lower()
        attrs = _parse_xml_attrs(m_xml.group(2))
        return ToolCall(name=name, args=attrs, raw_text=m_xml.group(0))

    # 4. Legacy <tool name="...">{json}</tool>
    m_json = _TOOL_JSON_RE.search(text)
    if m_json:
        name = m_json.group(1).strip().lower()
        body = m_json.group(2).strip()
        args: Dict = {}
        if body:
            try:
                args = json.loads(body)
            except json.JSONDecodeError:
                # Auto-repair common 4B typo: one extra trailing '}' before </tool>
                repaired = body.rstrip()
                if repaired.endswith("}}"):
                    try:
                        args = json.loads(repaired[:-1])
                    except json.JSONDecodeError:
                        return ToolCall(name="invalid_json", args={"raw": body}, raw_text=m_json.group(0))
                else:
                    return ToolCall(name="invalid_json", args={"raw": body}, raw_text=m_json.group(0))
        return ToolCall(name=name, args=args, raw_text=m_json.group(0))

    # 5. Self-closing <tool name="submit"/> or <tool name="run_sast"/>
    m_tsc = _TOOL_SELF_CLOSING_RE.search(text)
    if m_tsc:
        return ToolCall(name=m_tsc.group(1).strip().lower(), args={}, raw_text=m_tsc.group(0))

    # 6. Shorthand <submit/> or <run_sast/>
    m_sc = _SELF_CLOSING_RE.search(text)
    if m_sc:
        return ToolCall(name=m_sc.group(1).lower(), args={}, raw_text=m_sc.group(0))

    return None


def generate_git_diff(orig_files: Dict[str, str], curr_files: Dict[str, str]) -> str:
    """Produce a standard unified `diff --git` patch compatible with PatchEval."""
    diffs: List[str] = []
    all_paths = sorted(set(orig_files.keys()) | set(curr_files.keys()))
    for path in all_paths:
        old = orig_files.get(path, "")
        new = curr_files.get(path, "")
        if old == new:
            continue
        old_lines = old.splitlines(keepends=True)
        new_lines = new.splitlines(keepends=True)
        udiff = list(
            difflib.unified_diff(
                old_lines,
                new_lines,
                fromfile=f"a/{path}",
                tofile=f"b/{path}",
                n=3,
            )
        )
        if udiff:
            diffs.append(f"diff --git a/{path} b/{path}\n" + "".join(udiff))
    return "\n".join(diffs)


class RepairEnv:
    """Stateful multi-turn vulnerability repair environment."""

    def __init__(
        self,
        task: RepairTask,
        scanner: Optional[FastSastScanner] = None,
        sandbox: Optional[LightweightSandbox] = None,
        max_turns: int = 5,
        track_backend_deltas: bool = True,
        profile: str = "m0.5",
    ) -> None:
        if profile not in ("m0", "m0.5", "route1") or max_turns < 1:
            raise ValueError("Invalid agent profile or turn budget")
        self.profile = profile
        self.target_cwe = task.cwe_id if profile == "route1" else None
        self._reads = 0
        self.task = task
        self.scanner = scanner or FastSastScanner()
        self.sandbox = sandbox or LightweightSandbox()
        self.max_turns = max_turns
        self.track_backend_deltas = track_backend_deltas

        self.orig_files: Dict[str, str] = copy.deepcopy(task.files)
        self.curr_files: Dict[str, str] = copy.deepcopy(task.files)
        self.submitted: bool = False
        self.turn_count: int = 0
        self._seen_calls: set[str] = set()

        # Baseline backend state for computing step-level deltas in training mode
        target_code = self.curr_files.get(task.target_file, "")
        self._last_sast_count: int = self.scanner.scan_primary(target_code, target_cwe=self.target_cwe).num_findings
        if self.track_backend_deltas and task.unit_tests:
            self._last_func_rate: float = self.sandbox.run_tests(self.curr_files, task.unit_tests).pass_rate
        else:
            self._last_func_rate = 1.0

    def initial_prompt(self) -> str:
        """Consistent task prompt used in both training and PatchEval (S-Loc)."""
        return (
            f"Task ID: {self.task.task_id}\n"
            f"Vulnerability Type: {self.task.cwe_id}\n"
            f"Description: {self.task.description}\n"
            f"Target File: {self.task.target_file}\n"
            f"Target Function: {self.task.target_func}\n"
            f"Available Files: {', '.join(sorted(self.curr_files.keys()))}\n\n"
            "Fix the security vulnerability while preserving all existing functionality. "
            "Use the tools (`view`, `search`, `run_sast`, `edit`, `submit`). Max turns: "
            f"{self.max_turns}."
        )

    def _tool_view(self, path: str, start: int = 1, end: int = 120) -> ToolResult:
        if path not in self.curr_files:
            return ToolResult("view", False, f"Error: file '{path}' not found.")
        lines = self.curr_files[path].splitlines()
        total = len(lines)
        if total == 0:
            return ToolResult("view", True, f"File: {path} (empty file)")
        req_start = int(start)
        note = ""
        if req_start > total:
            start = max(1, total - 39)
            end = total
            note = f" [Note: requested start={req_start} exceeds {total} lines; showing lines {start}-{end}]"
        else:
            start = max(1, req_start)
            end = min(total, max(start, min(int(end), start + 119)))
        numbered = [f"{i:4d} | {lines[i - 1]}" for i in range(start, end + 1)]
        header = f"File: {path} (lines {start}-{end} of {total}){note}\n"
        return ToolResult("view", True, header + "\n".join(numbered))

    def _tool_search(self, pattern: str, path: Optional[str] = None) -> ToolResult:
        if not pattern:
            return ToolResult("search", False, "Error: empty search pattern.")
        targets = [path] if (path and path in self.curr_files) else sorted(self.curr_files.keys())
        try:
            regex = re.compile(pattern)
        except (re.error, OverflowError, RecursionError):
            return ToolResult("search", False, "Error: invalid regular expression. Try a simple identifier.")
        hits: List[str] = []
        for p in targets:
            for idx, line in enumerate(self.curr_files[p].splitlines(), 1):
                if regex.search(line):
                    hits.append(f"{p}:{idx}: {line.strip()}")
                    if len(hits) >= 25:
                        break
        if not hits:
            return ToolResult("search", True, f"No matches found for pattern '{pattern}'.")
        return ToolResult("search", True, "\n".join(hits))

    def _tool_run_sast(self, path: Optional[str] = None) -> ToolResult:
        target = path or self.task.target_file
        if target not in self.curr_files:
            return ToolResult("run_sast", False, f"Error: file '{target}' not found.")
        report = self.scanner.scan_primary(self.curr_files[target], target_cwe=self.target_cwe)
        return ToolResult("run_sast", True, report.format_for_agent())

    def _tool_edit(self, path: str, old_str: str, new_str: str) -> Tuple[ToolResult, bool]:
        if path not in self.curr_files:
            return ToolResult("edit", False, f"Error: file '{path}' not found."), True
        content = self.curr_files[path]
        if old_str == new_str:
            return ToolResult("edit", False, "No-op edit: old_str and new_str are identical."), True
        count = content.count(old_str)
        if count == 0:
            return ToolResult("edit", False, "Error: old_str not found in file. Use `view` to check exact text."), True
        if count > 1:
            return ToolResult("edit", False, f"Error: old_str matched {count} places. Include more surrounding lines."), True

        updated = content.replace(old_str, new_str, 1)
        syntax_ok, syntax_msg = check_syntax(updated)
        self.curr_files[path] = updated
        if not syntax_ok:
            return ToolResult("edit", False, f"Edit applied, but {syntax_msg}. Please fix syntax."), False
        return ToolResult("edit", True, f"Edit applied cleanly to {path}. {syntax_msg}."), False

    def step(self, assistant_text: str) -> Tuple[ToolResult, Optional[ToolCall], int, float, bool]:
        """Execute one agent turn.

        Returns:
            (tool_result, parsed_call, delta_sast, delta_func, is_noop_or_repeat)
        """
        self.turn_count += 1
        call = parse_tool_call(assistant_text, self.profile)
        if call is None and self.profile == "m0.5":
            example = next((v for k, v in EXAMPLES.items() if k in assistant_text.lower()), EXAMPLES["edit"])
            msg = f"Invalid action. Send one complete JSON object, with no extra text. Example: {example}"
            return self._feedback(ToolResult("none", False, msg), False), None, 0, 0.0, True
        if call is None:
            return (
                ToolResult("none", False, "Error: no valid tool call parsed. Emit a tool tag."),
                None,
                0,
                0.0,
                True,
            )

        sig = f"{call.name}:{json.dumps(call.args, sort_keys=True)}"
        is_repeat = sig in self._seen_calls
        self._seen_calls.add(sig)

        delta_sast = 0
        delta_func = 0.0
        is_noop = is_repeat

        if call.name == "view":
            res = self._tool_view(
                path=call.args.get("path", self.task.target_file),
                start=call.args.get("start", 1),
                end=call.args.get("end", 120),
            )
        elif call.name == "search":
            res = self._tool_search(
                pattern=call.args.get("pattern", ""),
                path=call.args.get("path"),
            )
        elif call.name == "run_sast":
            res = self._tool_run_sast(path=call.args.get("path", self.task.target_file))
        elif call.name == "edit":
            old_str = call.args.get("old_str")
            if old_str is None:
                old_str = call.args.get("old", "")
            new_str = call.args.get("new_str")
            if new_str is None:
                new_str = call.args.get("new", "")
            res, edit_noop = self._tool_edit(
                path=call.args.get("path") or self.task.target_file,
                old_str=old_str,
                new_str=new_str,
            )
            is_noop = is_noop or edit_noop
            if not edit_noop:
                # State changed: allow legitimate post-edit re-inspection (`run_sast`, `view`)
                self._seen_calls.clear()
            # Silent backend delta computation (training only; NEVER leaked into ToolResult)
            if self.track_backend_deltas and not edit_noop:
                curr_code = self.curr_files[self.task.target_file]
                new_sast_cnt = self.scanner.scan_primary(curr_code, target_cwe=self.target_cwe).num_findings
                delta_sast = self._last_sast_count - new_sast_cnt
                self._last_sast_count = new_sast_cnt

                if self.task.unit_tests:
                    new_func_rate = self.sandbox.run_tests(self.curr_files, self.task.unit_tests).pass_rate
                    delta_func = round(new_func_rate - self._last_func_rate, 4)
                    self._last_func_rate = new_func_rate
        elif call.name == "submit":
            self.submitted = True
            diff = self.get_git_diff()
            res = ToolResult(
                "submit",
                True,
                f"Submitted patch ({len(diff.splitlines())} diff lines).",
                is_terminal=True,
            )
            is_noop = False
        else:
            res = ToolResult(call.name, False, f"Error: unknown or malformed tool '{call.name}'.")
            is_noop = True

        if self.profile == "m0.5":
            res = self._feedback(res, is_repeat)
        elif self.turn_count >= self.max_turns and not res.is_terminal:
            res = ToolResult(res.tool_name, res.ok, res.output + "\n[Max turns reached]", is_terminal=True)

        return res, call, delta_sast, delta_func, is_noop

    def _feedback(self, result: ToolResult, repeated: bool) -> ToolResult:
        remaining = self.max_turns - self.turn_count
        if result.is_terminal:
            return result
        if remaining <= 0:
            return ToolResult(result.tool_name, result.ok, result.output + "\n[Max turns reached]", True)

        read = result.tool_name in ("view", "search", "run_sast")
        self._reads = self._reads + 1 if read else 0
        changed = self.curr_files != self.orig_files
        notes = []
        if repeated:
            notes.append("Repeated call on unchanged files. Use the previous result or change the arguments.")
        if self._reads >= 3 and not changed and remaining >= 2:
            notes.append("Use the task description to edit now, even if SAST is clean.")
        if remaining == 2 and not changed:
            notes.append("Edit now and reserve the final turn for submit.")
        if remaining == 1 and changed:
            if all(check_syntax(src)[0] for path, src in self.curr_files.items()
                   if self.orig_files.get(path) != src):
                notes.append('Submit the completed patch now with {"name":"submit"}.')
        notes.append(f"[Turns left: {remaining}]")
        return ToolResult(result.tool_name, result.ok, result.output + "\n" + " ".join(notes))

    def get_git_diff(self) -> str:
        return generate_git_diff(self.orig_files, self.curr_files)

    def evaluate_training_reward(self, mode: str = "gated") -> RewardBreakdown:
        """Compute training-time dual reward (Functionality Unit Tests + SAST + Anti-Hacking)."""
        orig_code = self.orig_files[self.task.target_file]
        curr_code = self.curr_files[self.task.target_file]
        syntax_ok, _ = check_syntax(curr_code)
        primary_sast = self.scanner.scan_primary(curr_code, target_cwe=self.target_cwe)
        hidden_sast = self.scanner.scan_hidden_secondary(curr_code)
        anti_hack = check_anti_hacking(orig_code, curr_code)
        test_report = self.sandbox.run_tests(self.curr_files, self.task.unit_tests)

        if mode == "additive":
            return compute_additive_reward(
                syntax_ok=syntax_ok,
                submitted=self.submitted,
                test_report=test_report,
                sast_report=primary_sast,
            )
        reward = compute_gated_reward(
            syntax_ok=syntax_ok,
            submitted=self.submitted,
            test_report=test_report,
            primary_sast=primary_sast,
            hidden_sast=hidden_sast,
            anti_hack=anti_hack,
        )

        if self.profile == "m0.5" and reward.reward > 0:
            if test_report.total_count <= 0:
                reward.reward = 0.0
                reward.func_pass_rate = 0.0
                reward.notes = "No functional tests executed."
            elif reward.reward == 1.0 and not self.get_git_diff().strip():
                reward.reward = 0.0
                reward.notes = "Empty patch cannot count as a verified repair."
        return reward

    def evaluate_heldout_security(self) -> Tuple[bool, bool]:
        """Evaluation-only check using training-unseen dynamic security tests (SecCodePLT+/CWEval).

        Returns: (func_pass, sec_pass)
        """
        curr_code = self.curr_files[self.task.target_file]
        syntax_ok, _ = check_syntax(curr_code)
        if not syntax_ok or not self.submitted:
            return False, False
        func_ok = self.sandbox.run_tests(self.curr_files, self.task.unit_tests).passed
        sec_ok = (
            self.sandbox.run_tests(self.curr_files, self.task.security_tests).passed
            if self.task.security_tests
            else False
        )
        return func_ok, sec_ok
