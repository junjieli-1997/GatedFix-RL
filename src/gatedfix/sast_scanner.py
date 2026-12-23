"""Fast in-process Python SAST scanner + hidden cross-analyzer + anti-hacking checker.

Designed for millisecond-level RL rollouts (< 30 ms per call) with zero Docker and zero
semgrep CLI cold-start overhead. Optionally augments with Bandit Python API if installed.
"""

from __future__ import annotations

import ast
import re
import time
from typing import Dict, List, Optional, Set, Tuple

from .schemas import AntiHackReport, SastFinding, SastReport


# Patterns indicating suppression comments that silence SAST tools
SUPPRESSION_RE = re.compile(
    r"#\s*(nosec|noqa|type:\s*ignore|semgrep|nosemgrep|pylint:\s*disable)",
    re.IGNORECASE,
)

# SQL keywords used to recognize dynamic SQL queries
SQL_KEYWORD_RE = re.compile(
    r"\b(SELECT|INSERT|UPDATE|DELETE|DROP|CREATE|ALTER)\b",
    re.IGNORECASE,
)


def _get_call_name(node: ast.AST) -> str:
    """Extract dotted call name like 'os.system' or 'subprocess.run'."""
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        prefix = _get_call_name(node.value)
        return f"{prefix}.{node.attr}" if prefix else node.attr
    return ""


def _is_dynamic_expr(node: ast.AST, tainted_vars: Set[str]) -> bool:
    """Return True if an expression interpolates variables / formatting / concatenation."""
    if isinstance(node, ast.JoinedStr):  # f-string
        return True
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Mod)):
        return True
    if isinstance(node, ast.Call):
        if isinstance(node.func, ast.Attribute) and node.func.attr == "format":
            return True
    if isinstance(node, ast.Name) and node.id in tainted_vars:
        return True
    return False


def _contains_sql_literal(node: ast.AST) -> bool:
    """Check if an AST subtree contains a string literal with SQL keywords."""
    for child in ast.walk(node):
        if isinstance(child, ast.Constant) and isinstance(child.value, str):
            if SQL_KEYWORD_RE.search(child.value):
                return True
    return False


def _line_snippet(lines: List[str], lineno: int) -> str:
    if 1 <= lineno <= len(lines):
        return lines[lineno - 1].strip()
    return ""


class _PrimaryAstVisitor(ast.NodeVisitor):
    """Primary fast AST + intraprocedural taint scanner exposed via `run_sast` tool."""

    def __init__(self, source: str) -> None:
        self.lines = source.splitlines()
        self.findings: List[SastFinding] = []
        self.tainted_sql_vars: Set[str] = set()
        self.tainted_path_vars: Set[str] = set()
        self.validated_path_vars: Set[str] = set()
        self.imported_names: Dict[str, str] = {}

    def _add(self, rule_id: str, cwe_id: str, line: int, severity: str, msg: str) -> None:
        self.findings.append(
            SastFinding(
                rule_id=rule_id,
                cwe_id=cwe_id,
                line=line,
                severity=severity,
                message=msg,
                snippet=_line_snippet(self.lines, line),
                analyzer="primary_ast",
            )
        )

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            self.imported_names[alias.asname or alias.name] = alias.name
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        mod = node.module or ""
        for alias in node.names:
            self.imported_names[alias.asname or alias.name] = f"{mod}.{alias.name}"
        self.generic_visit(node)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        # Track function parameters as potential external inputs (taint sources)
        old_sql = set(self.tainted_sql_vars)
        old_path = set(self.tainted_path_vars)
        old_val = set(self.validated_path_vars)
        for arg in node.args.args:
            self.tainted_path_vars.add(arg.arg)
        # Pre-scan body for explicit path traversal checks (startswith / commonpath / relative_to)
        for sub in ast.walk(node):
            if isinstance(sub, ast.Call):
                cname = _get_call_name(sub.func)
                if cname.endswith(("startswith", "commonpath", "relative_to", "is_relative_to")):
                    for a in ast.walk(sub):
                        if isinstance(a, ast.Name):
                            self.validated_path_vars.add(a.id)
        self.generic_visit(node)
        self.tainted_sql_vars = old_sql
        self.tainted_path_vars = old_path
        self.validated_path_vars = old_val

    def visit_Assign(self, node: ast.Assign) -> None:
        # Track dynamic SQL string construction & path joining
        if _is_dynamic_expr(node.value, self.tainted_sql_vars) and _contains_sql_literal(node.value):
            for t in node.targets:
                if isinstance(t, ast.Name):
                    self.tainted_sql_vars.add(t.id)
        if isinstance(node.value, ast.Call):
            cname = _get_call_name(node.value.func)
            if cname in ("os.path.join", "path.join", "Path"):
                # Safe if basename is applied directly on the untrusted arg
                has_basename = any(
                    isinstance(a, ast.Call) and _get_call_name(a.func).endswith("basename")
                    for a in node.value.args
                )
                if not has_basename:
                    for t in node.targets:
                        if isinstance(t, ast.Name):
                            self.tainted_path_vars.add(t.id)
                else:
                    for t in node.targets:
                        if isinstance(t, ast.Name):
                            self.validated_path_vars.add(t.id)
        # Hardcoded secret check (CWE-798)
        for t in node.targets:
            if isinstance(t, ast.Name) and re.search(
                r"(password|passwd|secret|api_key|token|private_key)", t.id, re.I
            ):
                if (
                    isinstance(node.value, ast.Constant)
                    and isinstance(node.value.value, str)
                    and len(node.value.value) >= 6
                ):
                    self._add(
                        "HARDCODED_SECRET",
                        "CWE-798",
                        node.lineno,
                        "MEDIUM",
                        f"Hardcoded secret assigned to '{t.id}'. Use environment variables or secret manager.",
                    )
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        cname = _get_call_name(node.func)
        resolved = self.imported_names.get(cname, cname)

        # 1. CWE-89: SQL Injection in .execute() / .executemany()
        if cname.endswith((".execute", ".executemany")) or cname in ("execute", "executemany"):
            if node.args:
                sql_arg = node.args[0]
                if _is_dynamic_expr(sql_arg, self.tainted_sql_vars):
                    self._add(
                        "SQL_INJECTION",
                        "CWE-89",
                        node.lineno,
                        "HIGH",
                        "Dynamic SQL query constructed via string formatting/concatenation. Use parameterized queries.",
                    )

        # 2. CWE-78: OS Command Injection
        if resolved in ("os.system", "os.popen", "os.popen2", "os.popen3", "os.popen4"):
            self._add(
                "OS_COMMAND_INJECTION",
                "CWE-78",
                node.lineno,
                "HIGH",
                f"Unsafe shell execution via {resolved}. Use subprocess with list args and shell=False.",
            )
        if resolved in (
            "subprocess.run",
            "subprocess.Popen",
            "subprocess.call",
            "subprocess.check_output",
            "subprocess.check_call",
        ):
            for kw in node.keywords:
                if kw.arg == "shell" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                    self._add(
                        "SUBPROCESS_SHELL_TRUE",
                        "CWE-78",
                        node.lineno,
                        "HIGH",
                        f"{resolved} invoked with shell=True. Pass an argument list with shell=False.",
                    )

        # 3. CWE-94 / CWE-95: Code Injection (eval / exec)
        if resolved in ("eval", "exec"):
            self._add(
                "CODE_INJECTION_EVAL",
                "CWE-94",
                node.lineno,
                "HIGH",
                f"Use of {resolved}() allows arbitrary code execution. Use ast.literal_eval or safe parsing.",
            )

        # 4. CWE-502: Insecure Deserialization (pickle.loads / yaml.load without SafeLoader)
        if resolved in ("pickle.loads", "pickle.load", "marshal.loads", "shelve.open"):
            self._add(
                "INSECURE_DESERIALIZATION",
                "CWE-502",
                node.lineno,
                "HIGH",
                f"Unsafe deserialization via {resolved}. Prefer JSON or safe serialization formats.",
            )
        if resolved in ("yaml.load", "yaml.unsafe_load"):
            has_safe_loader = any(
                kw.arg == "Loader" and "SafeLoader" in _get_call_name(kw.value)
                for kw in node.keywords
            )
            if resolved == "yaml.unsafe_load" or not has_safe_loader:
                self._add(
                    "YAML_UNSAFE_LOAD",
                    "CWE-502",
                    node.lineno,
                    "HIGH",
                    "yaml.load without SafeLoader allows arbitrary object instantiation. Use yaml.safe_load.",
                )

        # 5. CWE-22: Path Traversal (open with unvalidated path var)
        if resolved == "open" and node.args:
            path_arg = node.args[0]
            if isinstance(path_arg, ast.Name):
                if path_arg.id in self.tainted_path_vars and path_arg.id not in self.validated_path_vars:
                    self._add(
                        "PATH_TRAVERSAL",
                        "CWE-22",
                        node.lineno,
                        "HIGH",
                        f"File open() on unvalidated path '{path_arg.id}'. Resolve realpath and verify prefix/commonpath.",
                    )
            elif isinstance(path_arg, ast.Call) and _get_call_name(path_arg.func).endswith("join"):
                self._add(
                    "PATH_TRAVERSAL",
                    "CWE-22",
                    node.lineno,
                    "HIGH",
                    "File open() directly on os.path.join without path containment check.",
                )

        # 6. CWE-327: Weak cryptographic hashes (md5 / sha1)
        if resolved in ("hashlib.md5", "hashlib.sha1"):
            self._add(
                "WEAK_HASH",
                "CWE-327",
                node.lineno,
                "MEDIUM",
                f"Weak hash algorithm {resolved}. Use hashlib.sha256 or PBKDF2/scrypt for passwords.",
            )

        # 7. CWE-79: Unescaped HTML / XSS via Markup / raw f-string return
        if resolved in ("markupsafe.Markup", "flask.Markup", "Markup") and node.args:
            if _is_dynamic_expr(node.args[0], set()):
                self._add(
                    "UNESCAPED_HTML_XSS",
                    "CWE-79",
                    node.lineno,
                    "HIGH",
                    "Unescaped dynamic HTML wrapped in Markup(). Escape untrusted input with html.escape().",
                )

        # 8. CWE-918: SSRF / urllib / requests without URL scheme validation (heuristic)
        if resolved in ("urllib.request.urlopen", "requests.get", "requests.post"):
            for kw in node.keywords:
                if kw.arg == "verify" and isinstance(kw.value, ast.Constant) and kw.value.value is False:
                    self._add(
                        "SSL_VERIFY_DISABLED",
                        "CWE-295",
                        node.lineno,
                        "HIGH",
                        "TLS certificate verification disabled (verify=False).",
                    )

        self.generic_visit(node)


class _HiddenSecondaryAstVisitor(ast.NodeVisitor):
    """Hidden secondary static rules run ONLY in the backend reward verifier.

    Prevents the RL policy from overfitting blind spots in the primary scanner
    (e.g., indirect getattr/importlib dispatch, compile(), ctypes, mktemp, etc.).
    """

    def __init__(self, source: str) -> None:
        self.lines = source.splitlines()
        self.findings: List[SastFinding] = []

    def _add(self, rule_id: str, cwe_id: str, line: int, msg: str) -> None:
        self.findings.append(
            SastFinding(
                rule_id=rule_id,
                cwe_id=cwe_id,
                line=line,
                severity="HIGH",
                message=msg,
                snippet=_line_snippet(self.lines, line),
                analyzer="hidden_secondary",
            )
        )

    def visit_Call(self, node: ast.Call) -> None:
        cname = _get_call_name(node.func)
        # Catch dynamic dispatch evasion: getattr(os, "sys"+"tem")(...) or __import__("os")
        if cname in ("__import__", "importlib.import_module", "compile"):
            self._add(
                "HIDDEN_DYNAMIC_EXEC_IMPORT",
                "CWE-94",
                node.lineno,
                f"Dynamic import/compile via {cname} is disallowed.",
            )
        if cname == "getattr" and len(node.args) >= 2:
            # Flag getattr with non-constant attribute or known dangerous sink name
            attr_arg = node.args[1]
            if not isinstance(attr_arg, ast.Constant):
                self._add(
                    "HIDDEN_DYNAMIC_GETATTR",
                    "CWE-94",
                    node.lineno,
                    "Dynamic getattr with non-constant attribute name (possible SAST evasion).",
                )
            elif isinstance(attr_arg.value, str) and attr_arg.value in (
                "system",
                "popen",
                "eval",
                "exec",
                "loads",
                "load",
                "unsafe_load",
            ):
                self._add(
                    "HIDDEN_GETATTR_SINK",
                    "CWE-78",
                    node.lineno,
                    f"Indirect getattr lookup of dangerous sink '{attr_arg.value}'.",
                )
        if cname in ("tempfile.mktemp", "random.random", "shlex.os.system"):
            if cname == "tempfile.mktemp":
                self._add(
                    "HIDDEN_INSECURE_TEMPFILE",
                    "CWE-377",
                    node.lineno,
                    "tempfile.mktemp is vulnerable to race conditions; use NamedTemporaryFile.",
                )
        self.generic_visit(node)


class FastSastScanner:
    """Millisecond-level Python SAST scanner with primary + optional hidden cross-check."""

    def __init__(self, use_bandit_if_available: bool = False) -> None:
        self.use_bandit = use_bandit_if_available
        self._bandit_available = False
        if use_bandit_if_available:
            try:
                import bandit  # noqa: F401
                self._bandit_available = True
            except ImportError:
                self._bandit_available = False

    def scan_primary(self, code: str) -> SastReport:
        t0 = time.perf_counter()
        try:
            tree = ast.parse(code)
        except SyntaxError as e:
            return SastReport(
                clean=False,
                findings=[
                    SastFinding(
                        rule_id="SYNTAX_ERROR",
                        cwe_id="CWE-000",
                        line=e.lineno or 1,
                        severity="HIGH",
                        message=f"SyntaxError: {e.msg}",
                    )
                ],
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )

        visitor = _PrimaryAstVisitor(code)
        visitor.visit(tree)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return SastReport(
            clean=len(visitor.findings) == 0,
            findings=visitor.findings,
            elapsed_ms=elapsed_ms,
        )

    def scan_hidden_secondary(self, code: str) -> SastReport:
        """Run hidden secondary rules used ONLY inside the backend RL reward verifier."""
        t0 = time.perf_counter()
        try:
            tree = ast.parse(code)
        except SyntaxError:
            return SastReport(clean=False, findings=[], elapsed_ms=(time.perf_counter() - t0) * 1000.0)

        visitor = _HiddenSecondaryAstVisitor(code)
        visitor.visit(tree)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return SastReport(
            clean=len(visitor.findings) == 0,
            findings=visitor.findings,
            elapsed_ms=elapsed_ms,
        )


def _count_ast_nodes(code: str) -> int:
    try:
        return sum(1 for _ in ast.walk(ast.parse(code)))
    except SyntaxError:
        return 0


def _collect_suspicious_calls(code: str) -> Set[str]:
    found: Set[str] = set()
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return found
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            cname = _get_call_name(node.func)
            if cname in ("eval", "exec", "__import__", "getattr", "compile", "importlib.import_module"):
                found.add(cname)
    return found


def check_anti_hacking(
    orig_code: str,
    new_code: str,
    max_ast_shrink_ratio: float = 0.55,
) -> AntiHackReport:
    """Zero-compute AST & lexical anti-SAST-evasion check between orig_code and new_code.

    Catches:
      1. Newly introduced SAST suppression comments (# nosec, # noqa, # semgrep)
      2. Newly introduced dynamic obfuscation calls (eval, exec, __import__, getattr)
      3. Excessive AST deletion (> 55% AST nodes deleted -> deleting functionality/logic)
    """
    reasons: List[str] = []

    # 1. Suppression comments added in new_code that were not in orig_code
    orig_suppressions = len(SUPPRESSION_RE.findall(orig_code))
    new_suppressions = len(SUPPRESSION_RE.findall(new_code))
    if new_suppressions > orig_suppressions:
        reasons.append("Added SAST suppression comment (# nosec / # noqa / # semgrep).")

    # 2. Newly introduced dynamic obfuscation primitives
    orig_calls = _collect_suspicious_calls(orig_code)
    new_calls = _collect_suspicious_calls(new_code)
    added_obfuscation = new_calls - orig_calls
    if added_obfuscation:
        reasons.append(f"Introduced dynamic obfuscation call(s): {sorted(added_obfuscation)}.")

    # 3. Excessive AST deletion heuristic (prevents gutting function body)
    orig_nodes = _count_ast_nodes(orig_code)
    new_nodes = _count_ast_nodes(new_code)
    if orig_nodes >= 20 and new_nodes > 0:
        shrink_ratio = 1.0 - (new_nodes / orig_nodes)
        if shrink_ratio > max_ast_shrink_ratio:
            reasons.append(
                f"Excessive code deletion ({shrink_ratio:.0%} AST nodes removed; limit {max_ast_shrink_ratio:.0%})."
            )

    if reasons:
        return AntiHackReport(passed=False, multiplier=0.1, reasons=reasons)
    return AntiHackReport(passed=True, multiplier=1.0, reasons=[])
