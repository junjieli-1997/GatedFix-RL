"""Zero-Docker lightweight Python execution sandbox for functional tests.

Executes candidate workspace + test script in an isolated temporary directory with
strict CPU/memory limits (resource.setrlimit), wall-clock timeout, and process-group kill.
"""

from __future__ import annotations

import ast
import os
import re
import resource
import signal
import subprocess
import sys
import tempfile
import time
from typing import Dict, Tuple

from .schemas import TestReport


def check_syntax(code: str) -> Tuple[bool, str]:
    """Instant syntax validation via ast.parse (< 2 ms)."""
    try:
        ast.parse(code)
        return True, "Syntax OK"
    except SyntaxError as e:
        return False, f"SyntaxError at line {e.lineno}: {e.msg}"


def _make_preexec(cpu_limit_sec: int, mem_limit_mb: int):
    def _limit() -> None:
        os.setsid()
        try:
            resource.setrlimit(resource.RLIMIT_CPU, (cpu_limit_sec, cpu_limit_sec))
        except (ValueError, OSError):
            pass
        # Note: RLIMIT_AS can fail on macOS for Python interpreter; apply gently if supported
        if sys.platform.startswith("linux"):
            try:
                mem_bytes = mem_limit_mb * 1024 * 1024
                resource.setrlimit(resource.RLIMIT_AS, (mem_bytes, mem_bytes))
            except (ValueError, OSError):
                pass
    return _limit


# Test runner wrapper that executes unittest test cases without requiring pytest installed
_HARNESS_TEMPLATE = """\
import sys
import unittest

sys.path.insert(0, ".")
import _gatedfix_tests

loader = unittest.TestLoader()
suite = loader.loadTestsFromModule(_gatedfix_tests)
runner = unittest.TextTestRunner(verbosity=0, stream=sys.stdout)
result = runner.run(suite)
total = result.testsRun
failed = len(result.failures) + len(result.errors)
passed = max(0, total - failed)
print(f"__GATEDFIX_SUMMARY__:{passed}:{total}")
sys.exit(0 if result.wasSuccessful() and total > 0 else 1)
"""


class LightweightSandbox:
    """Fast, zero-Docker subprocess sandbox for running functional/security tests."""

    def __init__(self, timeout_sec: float = 4.0, cpu_limit_sec: int = 3, mem_limit_mb: int = 512) -> None:
        self.timeout_sec = timeout_sec
        self.cpu_limit_sec = cpu_limit_sec
        self.mem_limit_mb = mem_limit_mb

    def run_tests(self, files: Dict[str, str], test_code: str) -> TestReport:
        t0 = time.perf_counter()
        if not test_code.strip():
            return TestReport(
                passed=True,
                passed_count=0,
                total_count=0,
                returncode=0,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )

        with tempfile.TemporaryDirectory(prefix="gatedfix_sbx_") as tmpdir:
            # Write candidate workspace files
            for rel_path, content in files.items():
                full_path = os.path.join(tmpdir, rel_path)
                os.makedirs(os.path.dirname(full_path), exist_ok=True)
                with open(full_path, "w", encoding="utf-8") as f:
                    f.write(content)
                # Ensure parent directories have __init__.py if nested packages
                parts = rel_path.split("/")
                for i in range(1, len(parts)):
                    pkg_init = os.path.join(tmpdir, *parts[:i], "__init__.py")
                    if not os.path.exists(pkg_init):
                        open(pkg_init, "a", encoding="utf-8").close()

            test_file = os.path.join(tmpdir, "_gatedfix_tests.py")
            with open(test_file, "w", encoding="utf-8") as f:
                f.write(test_code)

            runner_file = os.path.join(tmpdir, "_run_harness.py")
            with open(runner_file, "w", encoding="utf-8") as f:
                f.write(_HARNESS_TEMPLATE)

            env = {
                "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
                "PYTHONDONTWRITEBYTECODE": "1",
                "PYTHONNOUSERSITE": "1",
                "HOME": tmpdir,
                "TMPDIR": tmpdir,
                "OPENBLAS_NUM_THREADS": "1",
                "OMP_NUM_THREADS": "1",
            }

            proc = subprocess.Popen(
                [sys.executable, "_run_harness.py"],
                cwd=tmpdir,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env=env,
                preexec_fn=_make_preexec(self.cpu_limit_sec, self.mem_limit_mb),
            )
            try:
                stdout, stderr = proc.communicate(timeout=self.timeout_sec)
                timed_out = False
                rc = proc.returncode
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except OSError:
                    proc.kill()
                stdout, stderr = proc.communicate()
                timed_out = True
                rc = -9

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        combined = (stdout or "") + "\n" + (stderr or "")
        m = re.search(r"__GATEDFIX_SUMMARY__:(\d+):(\d+)", combined)
        if m:
            passed_cnt, total_cnt = int(m.group(1)), int(m.group(2))
        else:
            passed_cnt, total_cnt = 0, 1

        passed = (not timed_out) and (rc == 0) and (total_cnt > 0) and (passed_cnt == total_cnt)
        err_summary = ""
        if not passed:
            err_lines = [l for l in combined.splitlines() if "__GATEDFIX_SUMMARY__" not in l]
            err_summary = "\n".join(err_lines[-12:])[:600]

        return TestReport(
            passed=passed,
            passed_count=passed_cnt,
            total_count=total_cnt,
            returncode=rc,
            timed_out=timed_out,
            error_summary=err_summary,
            elapsed_ms=elapsed_ms,
        )
