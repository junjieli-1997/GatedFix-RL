"""Data schemas shared across Iter 0 - Iter 4."""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional


@dataclass
class RepairTask:
    """Standardized vulnerability repair task (unified for SecCodePLT+/SafeSQL/CWEval/PatchEval)."""

    task_id: str
    source: str  # e.g. "seccodeplt_train", "safesql", "cweval", "patcheval_py"
    cwe_id: str  # e.g. "CWE-89"
    description: str  # CVE / vulnerability description (given to agent)
    target_file: str  # relative path inside workspace, e.g. "app/db.py"
    target_func: str  # vulnerable function name (S-Loc oracle)
    files: Dict[str, str]  # relative_path -> initial file content
    unit_tests: str = ""  # functional test script (used ONLY by backend reward verifier in training)
    security_tests: str = ""  # held-out dynamic security tests (used ONLY in eval, never in RL reward)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "RepairTask":
        return cls(**data)


@dataclass
class SastFinding:
    rule_id: str
    cwe_id: str
    line: int
    severity: str
    message: str
    snippet: str = ""
    analyzer: str = "primary_ast"


@dataclass
class SastReport:
    clean: bool
    findings: List[SastFinding] = field(default_factory=list)
    elapsed_ms: float = 0.0

    @property
    def num_findings(self) -> int:
        return len(self.findings)

    def format_for_agent(self, max_findings: int = 8) -> str:
        if self.clean:
            return "SAST OK: 0 security warnings found."
        lines = [f"SAST FOUND {len(self.findings)} warning(s):"]
        for f in self.findings[:max_findings]:
            lines.append(
                f"- [{f.cwe_id} | {f.rule_id} | line {f.line}] {f.message}"
                + (f" | code: `{f.snippet.strip()}`" if f.snippet else "")
            )
        if len(self.findings) > max_findings:
            lines.append(f"... ({len(self.findings) - max_findings} more omitted)")
        return "\n".join(lines)


@dataclass
class TestReport:
    passed: bool
    passed_count: int
    total_count: int
    returncode: int
    timed_out: bool = False
    error_summary: str = ""
    elapsed_ms: float = 0.0

    @property
    def pass_rate(self) -> float:
        if self.total_count <= 0:
            return 1.0 if self.passed else 0.0
        return self.passed_count / self.total_count


@dataclass
class AntiHackReport:
    passed: bool
    multiplier: float  # 1.0 if clean, 0.1 if hacking detected
    reasons: List[str] = field(default_factory=list)


@dataclass
class ToolCall:
    name: str
    args: Dict[str, Any] = field(default_factory=dict)
    raw_text: str = ""
    format: str = "legacy"


@dataclass
class ToolResult:
    tool_name: str
    ok: bool
    output: str
    is_terminal: bool = False


@dataclass
class TurnRecord:
    turn_idx: int
    assistant_text: str
    tool_call: Optional[ToolCall]
    observation: str
    # Silent backend progress metrics (populated ONLY during training for step-delta weighting)
    delta_sast: int = 0  # positive means SAST warnings reduced
    delta_func: float = 0.0  # positive means functional test pass rate improved
    is_noop_or_repeat: bool = False
    assistant_token_est: int = 1


@dataclass
class RewardBreakdown:
    reward: float
    mode: str  # "additive" or "gated"
    syntax_ok: bool
    submitted: bool
    func_pass_rate: float
    sast_clean: bool
    hidden_sast_clean: bool
    anti_hack: AntiHackReport
    notes: str = ""
    dynamic_passed: Optional[bool] = None


@dataclass
class EpisodeTrajectory:
    task_id: str
    cwe_id: str
    turns: List[TurnRecord]
    submitted: bool
    git_diff: str
    final_files: Dict[str, str]
    reward_breakdown: Optional[RewardBreakdown] = None
    step_weights: List[float] = field(default_factory=list)
