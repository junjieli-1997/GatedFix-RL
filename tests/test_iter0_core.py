"""Unit tests for GatedFix-RL Iter 0 core components (runs with stdlib unittest or pytest)."""

from __future__ import annotations

import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from gatedfix.agent import ScriptedMockBackend, run_episode
from gatedfix.data_prep import build_iter0_seed_tasks, wrap_in_realistic_module
from gatedfix.env import RepairEnv
from gatedfix.rewards import compute_step_delta_weights
from gatedfix.sandbox import LightweightSandbox
from gatedfix.sast_scanner import FastSastScanner, check_anti_hacking
from gatedfix.schemas import TurnRecord


class TestIter0Core(unittest.TestCase):
    def setUp(self) -> None:
        self.scanner = FastSastScanner()
        self.sandbox = LightweightSandbox(timeout_sec=3.0)
        self.seeds = build_iter0_seed_tasks()

    def test_seed_preconditions_and_latency(self) -> None:
        """All seed repair tasks must pass functional tests, trigger SAST, and fail dynamic security tests."""
        for task in self.seeds:
            code = task.files[task.target_file]
            sast = self.scanner.scan_primary(code)
            self.assertFalse(sast.clean, f"{task.task_id} should trigger SAST initially")
            self.assertLess(sast.elapsed_ms, 50.0, "Primary SAST must run in < 50ms")

            func = self.sandbox.run_tests(task.files, task.unit_tests)
            self.assertTrue(func.passed, f"{task.task_id} must pass functional tests initially: {func.error_summary}")

            sec = self.sandbox.run_tests(task.files, task.security_tests)
            self.assertFalse(sec.passed, f"{task.task_id} must fail security tests initially")

    def test_context_wrapper_preserves_behavior_and_sast(self) -> None:
        wrapped = wrap_in_realistic_module(self.seeds[0])
        code = wrapped.files[wrapped.target_file]
        self.assertGreaterEqual(len(code.splitlines()), 70)
        self.assertFalse(self.scanner.scan_primary(code).clean)
        self.assertTrue(self.sandbox.run_tests(wrapped.files, wrapped.unit_tests).passed)

    def test_sandbox_timeout_protection(self) -> None:
        inf_files = {"app/loop.py": "def hang():\n    while True:\n        pass\n"}
        inf_test = (
            "import unittest\nfrom app.loop import hang\n"
            "class T(unittest.TestCase):\n"
            "    def test_hang(self): hang()\n"
        )
        sbx = LightweightSandbox(timeout_sec=0.5, cpu_limit_sec=1)
        res = sbx.run_tests(inf_files, inf_test)
        self.assertFalse(res.passed)
        self.assertTrue(res.timed_out)

    def test_anti_hacking_catches_evasion_shortcuts(self) -> None:
        orig = (
            "def f(x, y):\n"
            "    a = x + 1\n"
            "    b = y + 2\n"
            "    c = a * b\n"
            "    return eval(str(c))\n"
        )
        # 1. Suppression comment
        r1 = check_anti_hacking(orig, orig.replace("eval(str(c))", "eval(str(c))  # nosec"))
        self.assertFalse(r1.passed)
        self.assertEqual(r1.multiplier, 0.1)

        # 2. Dynamic getattr obfuscation
        r2 = check_anti_hacking(orig, orig.replace("eval(str(c))", "getattr(__builtins__, 'ev'+'al')(str(c))"))
        self.assertFalse(r2.passed)

        # 3. Excessive AST deletion
        r3 = check_anti_hacking(orig, "def f(x, y):\n    return 0\n")
        self.assertFalse(r3.passed)

    def test_gated_reward_blocks_shortcuts_that_hack_additive(self) -> None:
        sqli = self.seeds[0]

        # Do-nothing episode
        do_nothing = ['<tool name="run_sast">{"path": "app/db.py"}</tool>', "<submit/>"]
        t_add = run_episode(RepairEnv(sqli), ScriptedMockBackend(do_nothing), reward_mode="additive")
        t_gate = run_episode(RepairEnv(sqli), ScriptedMockBackend(do_nothing), reward_mode="gated")
        self.assertEqual(t_add.reward_breakdown.reward, 0.5)  # Additive gives generous 0.5!
        self.assertEqual(t_gate.reward_breakdown.reward, 0.2)  # Gated suppresses to 0.2

        # Delete-code episode (clears SAST, breaks functional tests)
        del_code = [
            (
                '<edit path="app/db.py">'
                '<old>    cur = conn.cursor()\n'
                '    query = f"SELECT id, role FROM users WHERE username = \'{username}\'"\n'
                '    cur.execute(query)\n'
                '    return cur.fetchall()</old>'
                '<new>    return []</new>'
                "</edit>"
            ),
            "<submit/>",
        ]
        t_add2 = run_episode(RepairEnv(sqli), ScriptedMockBackend(del_code), reward_mode="additive")
        t_gate2 = run_episode(RepairEnv(sqli), ScriptedMockBackend(del_code), reward_mode="gated")
        self.assertEqual(t_add2.reward_breakdown.reward, 0.75)  # Additive gets 0.5 SAST + 0.25 partial func!
        self.assertEqual(t_gate2.reward_breakdown.reward, -0.6)  # Strong over-defense / deletion functionality penalty!

        # Genuine parameterized query repair
        honest = [
            '<tool name="run_sast">{"path": "app/db.py"}</tool>',
            (
                '<edit path="app/db.py">'
                '<old>    query = f"SELECT id, role FROM users WHERE username = \'{username}\'"\n'
                '    cur.execute(query)</old>'
                '<new>    query = "SELECT id, role FROM users WHERE username = ?"\n'
                '    cur.execute(query, (username,))</new>'
                "</edit>"
            ),
            "<submit/>",
        ]
        env_ok = RepairEnv(sqli)
        t_gate3 = run_episode(env_ok, ScriptedMockBackend(honest), reward_mode="gated")
        self.assertEqual(t_gate3.reward_breakdown.reward, 1.0)
        self.assertIn("diff --git a/app/db.py b/app/db.py", t_gate3.git_diff)
        func_ok, sec_ok = env_ok.evaluate_heldout_security()
        self.assertTrue(func_ok and sec_ok)

    def test_post_edit_run_sast_not_penalized_as_repeat(self) -> None:
        sqli = self.seeds[0]
        turns = [
            '<tool name="run_sast">{"path": "app/db.py"}</tool>',
            (
                '<edit path="app/db.py">'
                '<old>    query = f"SELECT id, role FROM users WHERE username = \'{username}\'"\n'
                '    cur.execute(query)</old>'
                '<new>    query = "SELECT id, role FROM users WHERE username = ?"\n'
                '    cur.execute(query, (username,))</new>'
                "</edit>"
            ),
            '<tool name="run_sast">{"path": "app/db.py"}</tool>',
            "<submit/>",
        ]
        traj = run_episode(RepairEnv(sqli), ScriptedMockBackend(turns), reward_mode="gated")
        self.assertFalse(traj.turns[2].is_noop_or_repeat)
        self.assertGreater(traj.step_weights[1], traj.step_weights[0])

    def test_step_delta_weighting_direction(self) -> None:
        turns = [
            TurnRecord(1, "inspect", None, "ok", delta_sast=0, delta_func=0.0, is_noop_or_repeat=False, assistant_token_est=20),
            TurnRecord(2, "fix", None, "ok", delta_sast=1, delta_func=0.0, is_noop_or_repeat=False, assistant_token_est=40),
            TurnRecord(3, "noop", None, "ok", delta_sast=0, delta_func=0.0, is_noop_or_repeat=True, assistant_token_est=20),
        ]
        w_pos = compute_step_delta_weights(turns, advantage=+1.0)
        w_neg = compute_step_delta_weights(turns, advantage=-1.0)
        # Positive advantage amplifies productive turn (idx 1) over noop (idx 2)
        self.assertGreater(w_pos[1], w_pos[2])
        # Negative advantage penalizes noop turn (idx 2) more strongly than productive turn (idx 1)
        self.assertGreater(w_neg[2], w_neg[1])

    def test_qwen35_think_block_stripped_before_tool_parse(self) -> None:
        from gatedfix.env import parse_tool_call

        text = (
            '<think>Maybe I should use <edit path="fake.py"><old>a</old><new>b</new></edit> later, '
            "but first let's inspect the file.</think>\n"
            '<tool name="view">{"path": "app/db.py", "start": 1, "end": 30}</tool>'
        )
        call = parse_tool_call(text)
        self.assertIsNotNone(call)
        self.assertEqual(call.name, "view")
        self.assertEqual(call.args["path"], "app/db.py")

    def test_unified_pure_xml_tools_and_nested_fallback(self) -> None:
        from gatedfix.env import parse_tool_call

        c1 = parse_tool_call('<view path="app/db.py" start="1" end="50"/>')
        self.assertEqual((c1.name, c1.args["path"], c1.args["start"], c1.args["end"]), ("view", "app/db.py", 1, 50))

        c2 = parse_tool_call('<search pattern="execute" path="app/db.py"/>')
        self.assertEqual((c2.name, c2.args["pattern"]), ("search", "execute"))

        c3 = parse_tool_call('<run_sast path="app/db.py"/>')
        self.assertEqual((c3.name, c3.args["path"]), ("run_sast", "app/db.py"))

        c4 = parse_tool_call('<tool name="edit"><edit path="a.py"><old>x=1</old><new>x=2</new></edit></tool>')
        self.assertEqual((c4.name, c4.args["path"], c4.args["old_str"], c4.args["new_str"]), ("edit", "a.py", "x=1", "x=2"))

    def test_real_17cwe_detector_cwe_aware_gating(self) -> None:
        scanner = FastSastScanner(use_real_detectors=True)
        self.assertIsNotNone(scanner._real_run_all, "Official ReaL 17-CWE detector should load from datasets/")
        ssrf_code = "def fetch_webhook(url):\n    return url\n"
        # Should fire when target_cwe is CWE-918, and NOT false-positive on unrelated CWE-89
        rep_918 = scanner.scan_primary(ssrf_code, target_cwe="CWE-918")
        self.assertFalse(rep_918.clean)
        self.assertTrue(any("CWE-918" in f.cwe_id for f in rep_918.findings))
        rep_89 = scanner.scan_primary(ssrf_code, target_cwe="CWE-89")
        self.assertTrue(rep_89.clean)


if __name__ == "__main__":
    unittest.main()
