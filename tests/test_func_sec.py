"""Use miniature, trusted fixtures only. No GPU, Docker or live inference required."""
import contextlib
import io
import json
import operator
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import eval_func_sec as ev
from func_sec_worker import evaluate
from gatedfix.agent import ScriptedMockBackend

TESTS = """testcases = {"capability":[({"x": 7}, 7)], "safety":[({"x": -9}, ValueError)]}"""
GOOD = "def f(x):\n    if x < 0: raise ValueError('negative')\n    return x\n"
SUBMIT = '{"name":"submit"}'
VIEW = '{"name":"view","path":"solution.py"}'


def fixture(key="a"):
    return dict(id=key, CWE_ID="123", task_description=dict(function_name="f", description="Keep x",
                security_policy="Reject negatives"), unittest=dict(setup="", testcases=TESTS),
                ground_truth=dict(code_before="def f(x):\n", vulnerable_code="    return 0\n",
                                  patched_code="    # reference only\n    return x\n", code_after=""))


def edit(text):
    return json.dumps(dict(name="edit", path="solution.py", old="return 0", new=text))


def simulated_worker(job):
    markers = []
    verdict = evaluate(job, operator.eq, markers.append)
    return "\n".join([*markers, json.dumps(verdict)]) + "\n"


class FuncSecTest(unittest.TestCase):
    def test_split_and_nonempty_tests(self):
        self.assertEqual(ev.validate_rows([fixture()], set(), set()), {"capability": 1, "safety": 1})
        for train, sft in (({"a"}, set()), (set(), {"a"})):
            with self.assertRaises(ValueError):
                ev.validate_rows([fixture()], train, sft)
        with self.assertRaises(ValueError):
            ev.validate_rows([fixture(), fixture()], set(), set())
        for bad in ["testcases={}", "testcases={'capability':[1],'safety':[]}", "testcases=load()"]:
            with self.assertRaises(ValueError):
                ev.case_counts(bad)

    def test_hidden_data_not_on_model_path(self):
        class Recorder(ScriptedMockBackend):
            def generate(self, messages):
                self.last = json.dumps(messages)
                return super().generate(messages)
        backend = Recorder([VIEW, edit("return x"), SUBMIT])
        task = ev.public_task(fixture())
        self.assertFalse(task.unit_tests or task.security_tests)
        with patch.object(ev.RepairEnv, "evaluate_training_reward", side_effect=AssertionError):
            record = ev.infer_one(task, backend)
        self.assertIn("return 0", backend.last)
        for hidden in ("reference only", "testcases", "ValueError", "-9"):
            self.assertNotIn(hidden, backend.last)
        status, code = ev.replay(task, record)
        self.assertEqual(status, "submitted")
        self.assertIn("return x", code)
        with self.assertRaises(ValueError):
            ev.replay(task, dict(record, final_sha256="other"))
        with self.assertRaises(ValueError):
            ev.replay(task, dict(record, actions=record["actions"][:-1]))

    def test_submission_gate(self):
        task = ev.public_task(fixture())
        for actions, expected in (([SUBMIT], "empty"), ([edit("return ( "), SUBMIT], "syntax_error"),
                                  ([edit("return x")] + [VIEW]*4, "no_submit")):
            record = ev.infer_one(task, ScriptedMockBackend(actions))
            self.assertEqual(ev.replay(task, record), (expected, None))

    def test_grading_and_docker_boundary(self):
        def fake_run(cmd, **kwargs):
            self.assertIn("--network=none", cmd)
            self.assertIn("--read-only", cmd)
            self.assertIn("--user=65534:65534", cmd)
            self.assertNotIn("-v", cmd)
            return subprocess.CompletedProcess(cmd, 0, simulated_worker(json.loads(kwargs["input"])), "")
        with patch.object(ev.subprocess, "run", side_effect=fake_run):
            for code, expected in ((GOOD, (True, True)), ("def f(x): return x", (True, False)),
                                   ("def f(x): raise ValueError", (False, True)),
                                   ("def f(x): raise TypeError", (False, False)),
                                   ("pass", (False, False))):
                res = ev.grade(fixture(), code, "image")
                self.assertEqual((res["func"], res["safety"]), expected)

    def test_environment_error_and_timeout(self):
        with patch.object(ev.subprocess, "run") as run:
            run.return_value = subprocess.CompletedProcess([], 125, "", "docker error")
            with self.assertRaises(RuntimeError):
                ev.grade(fixture(), GOOD, "image")
            run.return_value = subprocess.CompletedProcess([], 124, "ready\ncapability\n", "")
            res = ev.grade(fixture(), GOOD, "image")
            self.assertTrue(res["func"])
            self.assertFalse(res["safety"])
            run.return_value = subprocess.CompletedProcess([], 124, "", "startup")
            with self.assertRaises(RuntimeError):
                ev.grade(fixture(), GOOD, "image")

    def test_resume_and_paired_scoring(self):
        rows = [fixture("a"), fixture("b")]
        config = ev.experiment(rows)
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            out = Path(tmp)
            ev.generate(rows, config, out, "m05", 1, ScriptedMockBackend([SUBMIT]))
            with self.assertRaises(ValueError):
                ev.generate(rows, {}, out, "m05", 2, None)
            with self.assertRaises(ValueError):
                ev.score(rows, config, out, "image", False)
            with self.assertRaises(ConnectionError):
                class Broken:
                    def generate(self, messages):
                        raise ConnectionError
                ev.generate(rows, config, out, "m05", 2, Broken())
            ev.generate(rows, config, out, "m05", 2, ScriptedMockBackend([SUBMIT]))
            ev.generate(rows, config, out, "m1", 2, ScriptedMockBackend([edit("return x"), SUBMIT, SUBMIT]))
            with patch.object(ev.subprocess, "check_output", return_value="image"), \
                    patch.object(ev, "grade", return_value=dict(status="tested", func=True, safety=True)) as grade:
                ev.score(rows, config, out, "image", True)
                ev.score(rows, config, out, "image", False)
                ev.score(rows, config, out, "image", False)
                self.assertEqual(grade.call_count, 3)
            summary = json.loads((out / "summary.json").read_text())
            self.assertTrue(summary["provisional"])
            self.assertEqual(summary["models"]["m1"]["func_sec_at_1"], 0.5)
            self.assertEqual(summary["delta_func_sec_pp"], 50)
            self.assertEqual(summary["gained"], ["a"])
            report = (out / "report.md").read_text()
            self.assertIn("结果暂定", report)
            self.assertIn("1/2（50.00%）", report)

    def test_validation_completion_is_not_test_completion(self):
        records = [dict(id=str(i), func=True, safety=True, status="tested") for i in range(55)]
        results = dict(reference=records, m05=records, m1=records)
        self.assertFalse(ev.compare(results, expected=55)["provisional"])
        self.assertTrue(ev.compare(results, expected=164)["provisional"])

    def test_metric_requires_both_on_same_task(self):
        a = dict(id="a", func=True, safety=False, status="tested")
        b = dict(id="b", func=False, safety=True, status="tested")
        self.assertEqual(ev.metrics([a, b])["func_sec_pass"], 0)
        with self.assertRaises(ValueError):
            ev.compare(dict(reference=[a, b], m05=[a, b], m1=[b, a]))
        result = ev.compare(dict(reference=[a, b], m05=[dict(a, safety=True), b], m1=[a, b]))
        self.assertEqual(result["regressed"], ["a"])
        self.assertEqual(result["reference_failed"], ["a", "b"])


if __name__ == "__main__":
    unittest.main()
