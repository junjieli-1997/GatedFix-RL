import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from gatedfix.agent import ScriptedMockBackend, run_episode
from gatedfix.env import RepairEnv, parse_tool_call
from gatedfix.schemas import RepairTask


class TestM05(unittest.TestCase):
    def setUp(self):
        self.task = RepairTask("example", "demo", "test", "example", "a.py", "f",
                               {"a.py": "def f():\n    return 0\n"})
        self.env = RepairEnv(self.task)
        self.edit = {"path": "a.py", "old": "return 0", "new": "return 1"}
        self.view = '{"name":"view","path":"a.py"}'

    def test_profiles_keep_distinct_prompts_and_scanners(self):
        class Recorder:
            def generate(self, messages):
                self.prompt = messages[0]["content"]
                return "<submit/>"

        for profile, marker in (("m0", '<tool name="view">'), ("m0.5", "ONE JSON object"),
                                ("route1", "ONE pure XML tag")):
            with self.subTest(profile=profile):
                backend = Recorder()
                env = RepairEnv(self.task, profile=profile)
                episode = run_episode(env, backend, compute_reward=False)
                self.assertTrue(episode.submitted)
                self.assertIn(marker, backend.prompt)
                self.assertEqual(env.target_cwe, self.task.cwe_id if profile == "route1" else None)
        xml = '<view path="a.py" start="1" end="3"/>'
        self.assertIsNone(parse_tool_call(xml, "m0"))
        self.assertEqual(parse_tool_call(xml, "route1").args["end"], 3)
        self.assertIsNone(parse_tool_call(self.view, "route1"))

    def test_json_episode_and_feedback(self):
        actions = [self.view, self.view, '{"name":"run_sast"}',
                   json.dumps(dict(name="edit", **self.edit)), '{"name":"submit"}']
        t = run_episode(self.env, ScriptedMockBackend(actions), compute_reward=False)
        self.assertTrue(t.submitted and t.git_diff)
        self.assertTrue(all(step.tool_call.format == "json" for step in t.turns))
        self.assertIn("Repeated call", t.turns[1].observation)
        self.assertIn("reserve", t.turns[2].observation)
        self.assertIn("submit", t.turns[3].observation)
        self.assertNotIn("Repeated", t.turns[3].observation)

    def test_recovery_and_m0(self):
        msg = '<tool name="edit">' + json.dumps(self.edit)
        self.assertIsNone(parse_tool_call(msg, "m0"))
        for suffix in ("", "}", "]}", "]</tool>"):
            call = parse_tool_call(msg + suffix)
            self.assertEqual((call.format, call.args), ("recovered", self.edit))
        self.assertTrue(self.env.step(msg)[0].ok)
        self.assertIn("return 1", self.env.curr_files["a.py"])

    def test_reject_invalid(self):
        prefix = '<tool name="edit">'
        body = json.dumps(self.edit)
        for msg in [prefix + body + body, prefix + body[:-1], prefix + body + "<submit/>",
                    prefix + '{"path":"a.py","old":"return 0"}',
                    '{"name":"edit","path":"a.py","old":"return 0","new":null}',
                    '{"name":"submit","name":"submit"}', '{"name":"view","start":[]}',
                    '{"name":"submit"}{"name":"view"}', '<think>{"name":"submit"}',
                    '<tool name="submit">[]</tool>', '<submit/><submit/>']:
            with self.subTest(msg=msg):
                self.assertIsNone(parse_tool_call(msg))
        self.assertFalse(self.env.step('{"name":"search","pattern":"["}')[0].ok)

    def test_no_auto_submit(self):
        env = RepairEnv(self.task, max_turns=2)
        env.step(json.dumps(dict(name="edit", **self.edit)))
        result = env.step("bad edit")[0]
        self.assertTrue(result.is_terminal)
        self.assertFalse(env.submitted)

    def test_no_credit_for_missing_tests_or_empty_patch(self):
        self.env.step(json.dumps(dict(name="edit", **self.edit)))
        self.env.step('{"name":"submit"}')
        self.assertEqual(self.env.evaluate_training_reward().reward, 0.0)
        self.task.unit_tests = "import unittest\nclass T(unittest.TestCase):\n def test_it(self): pass"
        env = RepairEnv(self.task)
        env.step('{"name":"submit"}')
        self.assertEqual(env.evaluate_training_reward().reward, 0.0)
