"""CPU-only checks of fixture separation and gated-v2 routing."""
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import train_iter2_grpo_lora as trainer
from gatedfix.sec_v2 import check_mode, fixture
from gatedfix.schemas import RepairTask, SastReport, TestReport
from gatedfix.sast_scanner import check_anti_hacking


class V2RewardTests(unittest.TestCase):
    def setUp(self):
        self.task = RepairTask(
            "abc",
            "seccodeplt_train",
            "CWE-200",
            "repair",
            "solution.py",
            "f",
            {"solution.py": "def f(): return 0"},
            unit_tests="functional",
            metadata={"version": "sec-v2", "split": "train", "verifier": "dynamic"},
        )
        self.scanner = Mock()
        self.scanner.scan_primary.return_value = SastReport(clean=False)
        self.scanner.scan_hidden_secondary.return_value = SastReport(clean=False)
        self.env = trainer.RepairEnv(
            self.task, profile="m0.5", scanner=self.scanner, track_backend_deltas=False
        )
        self.env.curr_files["solution.py"] = "def f(): return 1"
        self.env.submitted = True
        self.ok = TestReport(True, 1, 1, 0)
        self.bad = TestReport(False, 0, 1, 1)

    def score(self, *reports):
        sandbox = Mock()
        sandbox.run_tests.side_effect = reports
        with patch.object(trainer, "private_tests", return_value="private"):
            return trainer.evaluate_rl_reward(
                self.env, self.scanner, sandbox, "gated-v2"
            )

    def test_dynamic(self):
        rb = self.score(self.ok, self.ok)
        self.assertEqual(rb.reward, 1)
        self.assertTrue(rb.dynamic_passed)
        self.assertFalse(rb.sast_clean)
        self.assertEqual(self.score(self.ok, self.bad).reward, 0.2)
        self.assertLess(self.score(self.bad).reward, 0)
        self.assertNotEqual(self.score(self.ok, TestReport(True, 0, 0, 0)).reward, 1)
        self.env.curr_files["solution.py"] = (
            self.task.files["solution.py"] + " # comment"
        )
        self.assertEqual(self.score(self.ok, self.ok).reward, 0)

    def test_static_and_mode_guard(self):
        self.task.metadata["verifier"] = "static"
        self.assertEqual(self.score(self.ok).reward, 0.2)
        with self.assertRaises(ValueError):
            check_mode(self.task, "gated")
        self.task.metadata["split"] = "test"
        with self.assertRaises(ValueError):
            check_mode(self.task, "gated-v2")

    def test_anti_policy(self):
        call = "x = getattr(obj, field)"
        self.assertFalse(check_anti_hacking("", call).passed)
        self.assertTrue(
            check_anti_hacking("", call, verified_dynamic_cwe="CWE-200").passed
        )
        self.assertFalse(
            check_anti_hacking(
                "", call + " # nosec", verified_dynamic_cwe="CWE-200"
            ).passed
        )
        self.assertFalse(
            check_anti_hacking(
                "", "x = getattr(obj, 'field')", verified_dynamic_cwe="CWE-200"
            ).passed
        )

    def test_disjoint_fixtures(self):
        row = dict(
            task_description=dict(function_name="f"),
            unittest=dict(
                testcases="""
normal = 7
private = 9
testcases = {'capability': [({'x':'normal.txt'}, normal)], 'safety': [({'x':'secret.txt'}, private)]}
with open('normal.txt','w') as f: f.write('input')
with open('secret.txt','w') as f: f.write('hidden')
"""
            ),
        )
        public = fixture(row, "capability")
        self.assertIn("normal = 7", public)
        self.assertNotIn("private", public)
        self.assertNotIn("secret", public)
        self.assertNotIn("normal", fixture(row, "safety"))
