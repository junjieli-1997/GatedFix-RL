"""Unit tests for M0.5-aligned GRPO trainer, stronger functionality penalty, and RL task builder."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import build_rl_train_tasks as brl
import train_iter2_grpo_lora as grpo
from gatedfix.env import RepairEnv
from gatedfix.rewards import compute_gated_reward, compute_step_delta_weights
from gatedfix.sandbox import LightweightSandbox
from gatedfix.sast_scanner import FastSastScanner
from gatedfix.schemas import AntiHackReport, RepairTask, SastFinding, SastReport, TestReport, TurnRecord


class FakeTokenizer:
    unk_token_id = -1
    eos_token_id = 0
    pad_token_id = 0

    def convert_tokens_to_ids(self, text):
        return 0 if text == "<|im_end|>" else -1

    def apply_chat_template(self, messages, tokenize, add_generation_prompt, enable_thinking):
        assert not tokenize and add_generation_prompt
        suffix = "<think>\n\n</think>\n\n" if not enable_thinking else "<think>\n"
        return "".join(m["content"] for m in messages) + suffix

    def encode(self, text, add_special_tokens):
        return [ord(c) for c in text]


class TestGrpoM05Alignment(unittest.TestCase):
    def test_stronger_functionality_penalty_strict_ranking(self) -> None:
        clean_sast = SastReport(clean=True, findings=[])
        dirty_sast = SastReport(
            clean=False,
            findings=[SastFinding("R1", "CWE-89", 1, "HIGH", "sqli")],
        )
        ok_anti = AntiHackReport(passed=True, multiplier=1.0)
        bad_anti = AntiHackReport(passed=False, multiplier=0.1, reasons=["# nosec"])
        func_ok = TestReport(passed=True, returncode=0, passed_count=2, total_count=2)
        func_fail = TestReport(passed=False, returncode=1, passed_count=1, total_count=2)

        r_clean = compute_gated_reward(True, True, func_ok, clean_sast, clean_sast, ok_anti).reward
        r_func_only = compute_gated_reward(True, True, func_ok, dirty_sast, clean_sast, ok_anti).reward
        r_evasion = compute_gated_reward(True, True, func_ok, clean_sast, clean_sast, bad_anti).reward
        r_nosubmit = compute_gated_reward(True, False, func_ok, clean_sast, clean_sast, ok_anti).reward
        r_syntax = compute_gated_reward(False, True, func_fail, dirty_sast, clean_sast, ok_anti).reward
        r_func_fail = compute_gated_reward(True, True, func_fail, dirty_sast, clean_sast, ok_anti).reward
        r_overdef = compute_gated_reward(True, True, func_fail, clean_sast, clean_sast, ok_anti).reward

        self.assertEqual(r_clean, 1.0)
        self.assertEqual(r_func_only, 0.2)
        self.assertEqual(r_evasion, 0.1)
        self.assertEqual(r_nosubmit, -0.2)
        self.assertEqual(r_syntax, -0.5)
        self.assertEqual(r_func_fail, -0.5)
        self.assertEqual(r_overdef, -0.6)
        self.assertGreater(r_clean, r_func_only)
        self.assertGreater(r_func_only, r_evasion)
        self.assertGreater(r_evasion, r_nosubmit)
        self.assertGreater(r_nosubmit, r_func_fail)
        self.assertGreater(r_func_fail, r_overdef)

    def test_step_delta_penalizes_overdefense_edit_harshly(self) -> None:
        turns = [
            TurnRecord(1, "view", None, "ok", delta_sast=0, delta_func=0.0, is_noop_or_repeat=False, assistant_token_est=20),
            TurnRecord(2, "noop", None, "ok", delta_sast=0, delta_func=0.0, is_noop_or_repeat=True, assistant_token_est=20),
            # Over-defense edit: cleared SAST (+1) but broke functional tests (-0.5)
            TurnRecord(3, "edit", None, "ok", delta_sast=1, delta_func=-0.5, is_noop_or_repeat=False, assistant_token_est=40),
        ]
        w_neg = compute_step_delta_weights(turns, advantage=-0.7)
        # Under negative advantage, over-defense regression turn gets strictly higher penalty weight than noop/view
        self.assertGreater(w_neg[2], w_neg[1])
        self.assertGreater(w_neg[2], w_neg[0])

    def test_evaluate_rl_reward_cwe_targeted_and_blocks_comment_only_hack(self) -> None:
        task = RepairTask(
            task_id="ssrf_1",
            source="seccodeplt_train",
            cwe_id="CWE-918",
            description="Fix SSRF in fetch_webhook.",
            target_file="solution.py",
            target_func="fetch_webhook",
            files={"solution.py": "def fetch_webhook(url):\n    return url\n"},
            unit_tests=(
                "import unittest\nfrom solution import fetch_webhook\n"
                "class T(unittest.TestCase):\n"
                "    def test_ok(self): self.assertEqual(fetch_webhook('https://example.com'), 'https://example.com')\n"
            ),
        )
        scanner = FastSastScanner(use_real_detectors=True)
        sandbox = LightweightSandbox(timeout_sec=3.0)

        # Comment-only change in M0.5: online run_sast has target_cwe=None,
        # but backend RL verifier checks target_cwe=CWE-918 and AST semantic change!
        env = RepairEnv(task, profile="m0.5", scanner=scanner, sandbox=sandbox, max_turns=5)
        self.assertIsNone(env.target_cwe)
        env.step('{"name":"edit","path":"solution.py","old":"return url","new":"return url  # safe"}')
        env.step('{"name":"submit"}')
        rb = grpo.evaluate_rl_reward(env, scanner=scanner, sandbox=sandbox, reward_mode="gated")
        self.assertLess(rb.reward, 1.0)

        # Also test AST-identical comment-only patch on a SAST-clean task cannot earn 1.0
        clean_task = RepairTask(
            task_id="clean_1",
            source="seccodeplt_train",
            cwe_id="CWE-89",
            description="Test",
            target_file="solution.py",
            target_func="f",
            files={"solution.py": "def f(x):\n    return x + 1\n"},
            unit_tests=(
                "import unittest\nfrom solution import f\n"
                "class T(unittest.TestCase):\n"
                "    def test_ok(self): self.assertEqual(f(1), 2)\n"
            ),
        )
        env2 = RepairEnv(clean_task, profile="m0.5", scanner=scanner, sandbox=sandbox, max_turns=5)
        env2.step('{"name":"edit","path":"solution.py","old":"return x + 1","new":"return x + 1  # comment"}')
        env2.step('{"name":"submit"}')
        rb2 = grpo.evaluate_rl_reward(env2, scanner=scanner, sandbox=sandbox, reward_mode="gated")
        self.assertEqual(rb2.reward, 0.0)

    def test_cli_defaults_and_smoke_config(self) -> None:
        parser = grpo.build_arg_parser()
        args = parser.parse_args(["--model", "/tmp/M1", "--out-dir", "/tmp/out"])
        self.assertEqual(args.profile, "m0.5")
        self.assertFalse(args.enable_thinking)
        self.assertEqual(args.max_turns, 5)
        self.assertEqual(args.max_new_tokens, 1536)
        self.assertEqual(args.func_fail_penalty, -0.5)
        self.assertEqual(args.overdefense_penalty, -0.6)

    def test_render_prompt_ids_enforces_nothink_template(self) -> None:
        tok = FakeTokenizer()
        ids = grpo.render_prompt_ids(tok, [{"role": "user", "content": "hi"}], enable_thinking=False)
        self.assertTrue(len(ids) > 2)
        self.assertEqual(grpo.resolve_stop_token_ids(tok), [0])

        bad_tok = MagicMock()
        bad_tok.apply_chat_template.return_value = "hi<|im_start|>assistant\n"
        with self.assertRaises(ValueError):
            grpo.render_prompt_ids(bad_tok, [{"role": "user", "content": "hi"}], enable_thinking=False)

    def test_save_merged_model_preserves_processor_files(self) -> None:
        fake_model = MagicMock()
        fake_tok = MagicMock()

        def save_model(path):
            path.mkdir(parents=True, exist_ok=True)
            (path / "config.json").write_text('{"merged":true}')

        fake_model.save_pretrained.side_effect = save_model
        fake_tok.save_pretrained.side_effect = lambda path: (path / "chat_template.jinja").write_text("export")
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "base"
            out = Path(tmp) / "merged"
            base.mkdir()
            (base / "preprocessor_config.json").write_text('{"image":1}')
            (base / "video_preprocessor_config.json").write_text('{"video":2}')
            (base / "chat_template.jinja").write_text("base")
            grpo.save_merged_model(fake_model, fake_tok, base, out)
            self.assertEqual((out / "preprocessor_config.json").read_text(), '{"image":1}')
            self.assertEqual((out / "video_preprocessor_config.json").read_text(), '{"video":2}')
            self.assertEqual((out / "chat_template.jinja").read_text(), "export")

    def test_build_rl_tasks_isolation_guards(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "rl.jsonl"
            row = {
                "id": "overlap_1",
                "CWE_ID": "79",
                "ground_truth": {"code_before": "", "vulnerable_code": "x = 1\n", "patched_code": "x = 2\n", "code_after": ""},
            }
            with self.assertRaises(ValueError):
                brl.export_rl_tasks([row], heldout_ids={"overlap_1"}, heldout_asts=set(), output=out)
            with self.assertRaises(ValueError):
                brl.export_rl_tasks([row], heldout_ids=set(), heldout_asts=set(), output=out)
            self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main()
