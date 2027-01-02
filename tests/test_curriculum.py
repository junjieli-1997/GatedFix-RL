"""CPU checks for the training sampler, batched scheduler and optimizer accounting."""
from collections import Counter
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import random
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import train_iter2_grpo_lora as trainer
from gatedfix.curriculum import Pools, classify, save_json


def task(i, cwe="a"):
    return NS(task_id=str(i), cwe_id=cwe, metadata={}, security_tests="")


class TestPools(unittest.TestCase):
    def test_switch_revisit_and_fallback(self):
        p = Pools([task(0), task(1)])
        p.observe("0", [1, 1])
        p.observe("1", [1, 1])
        self.assertEqual(p.pick(random.Random(42), {"0"}, True).task_id, "1")
        p.observe("0", [0, 1])
        self.assertEqual(p.labels["0"], "boundary")
        p.observe("0", [0.2, 0.2])
        self.assertEqual(p.summary()["a"], {"hard": 1, "easy": 1})
        with self.assertRaises(ValueError):
            classify([float("nan"), 0])

    def test_mix(self):
        p = Pools([task(i) for i in range(3)])
        for i, rewards in enumerate(([0, 1], [0, 0], [1, 1])):
            p.observe(str(i), rewards)
        rng = random.Random(42)
        counts = Counter(p.pick(rng, set(), False).task_id for _ in range(5000))
        for i, target in enumerate((0.7, 0.2, 0.1)):
            self.assertAlmostEqual(counts[str(i)] / 5000, target, delta=0.025)

    def test_mastery_downweight_but_keep_and_diversify(self):
        p = Pools([task(i, "a" if i < 10 else "b") for i in range(20)])
        for i in range(20):
            p.observe(str(i), [1, 1] if i < 10 else [0, 0])
        p.observe("10", [1, 1])
        rng = MagicMock()
        def pick(keys, weights):
            if keys == ["a", "b"]:
                recorded.append(weights)
            return [keys[0]]
        recorded = []
        rng.choices.side_effect = pick
        p.pick(rng, set(), True)
        p.pick(rng, {"0"}, True)
        a, b = recorded[0]
        self.assertTrue(0 < a < b)
        self.assertAlmostEqual(recorded[1][0], a / 2)
        p.pick(rng, set(), False)
        self.assertEqual(len(recorded), 2)

    def test_seed_checks(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "seed.json"
            cfg = dict(group_size=2)
            save_json(path, dict(config=cfg, phase="m1", rewards={"0": [1, 1]}))
            with self.assertRaises(ValueError):
                Pools([task(0)]).load_seed(path, dict(group_size=4))
            with self.assertRaises(ValueError):
                Pools([task(0), task(1)]).load_seed(path, cfg)
            p = Pools([task(0)])
            p.load_seed(path, cfg)
            self.assertEqual(p.labels, {"0": "easy"})


class TestRollouts(unittest.TestCase):
    def test_independent_episodes(self):
        calls = []
        def episode(i):
            a = yield [i], 5
            if i == 1:
                return a
            b = yield a, i
            return a + b

        def generate(prompts, budget):
            calls.append((len(prompts), budget))
            return [[p[0] + 10] for p in prompts]
        result = trainer.drive_episodes([episode(i) for i in (1, 2, 3)], generate)
        self.assertEqual(result, [[11], [12, 22], [13, 23]])
        self.assertEqual(calls, [(3, 5), (1, 2), (1, 3)])

    def test_padding_eos(self):
        model = MagicMock()
        torch = NS(tensor=lambda x, device: x)
        model.generate.return_value.__getitem__.return_value.tolist.return_value = [[7, 0, 0], [6, 5, 9]]
        with patch.dict(sys.modules, torch=torch):
            rows = trainer.generate_batch(model, NS(pad_token_id=0), [[4], [2, 3]], 3, 0.7, [0, 9])
        self.assertEqual(rows, [[7, 0], [6, 5, 9]])
        self.assertEqual(model.generate.call_args.kwargs["attention_mask"], [[0, 1], [1, 1]])
        self.assertEqual(model.generate.call_args.kwargs["input_ids"], [[0, 4], [2, 3]])
        self.assertFalse(model.config.use_cache)

    def test_truncation(self):
        group = [NS(reward=r, turn_rollouts=[NS(truncated=True, gen_ids=[1])]) for r in (0, 1)]
        self.assertIsNone(trainer.advantages(group))
        group[0].turn_rollouts[0].truncated = False
        self.assertEqual(trainer.advantages(group), [-0.5, 0.5])

    def test_training_loop_with_stub_model(self):
        # Two flat groups exhaust attempt 1. One mixed group on attempt 2 hits total cap.
        tasks = [task(0), task(1)]
        torch, peft, hf = MagicMock(), MagicMock(), MagicMock()
        torch.cuda.max_memory_allocated.return_value = torch.cuda.max_memory_reserved.return_value = 0
        model = peft.get_peft_model.return_value
        def ep(r):
            return NS(turn_rollouts=[trainer.TurnRollout([1], [2], [0.0], [0.0])],
                      turns=[None], reward=r, canonical_json_turns=1, parse_errors=0,
                      submitted=True, func_passed=True, is_overdefense=False,
                      anti_hack_passed=True, final_sha256="x", sast_clean=True, hidden_sast_clean=True)
        with tempfile.TemporaryDirectory() as folder, redirect_stdout(StringIO()), \
                patch.dict(sys.modules, torch=torch, peft=peft, transformers=hf), \
                patch.multiple(trainer, load_tasks_jsonl=lambda _: tasks,
                               validate_tasks_and_tokenizer=MagicMock(), resolve_stop_token_ids=MagicMock(),
                               find_qwen35_decoder_targets=MagicMock(), prepare_logprobs=MagicMock(),
                               _gen_token_logprobs=MagicMock(), collect_group=MagicMock(side_effect=[
                                   [ep(1), ep(1)], [ep(1), ep(1)],
                                   [ep(1), ep(1)], [ep(1), ep(1)], [ep(1), ep(0)]])):
            root = Path(folder)
            args = ["grpo", "--reward-mode", "gated", "--model", "M1", "--group-size", "2", "--tasks", __file__]
            with patch.object(sys, "argv", args + ["--init-pools-only", "--out-dir", str(root / "init")]):
                trainer.main()
            out = root / "run"
            with patch.object(sys, "argv", args + ["--sampler", "pool-cwe", "--pool-seed",
                              str(root / "init/m1_pools.json"), "--out-dir", str(out),
                              "--max-groups", "3", "--target-updates", "2"]):
                trainer.main()
            summary = json.loads((out / "run_summary.json").read_text())
            self.assertEqual(summary["stop_reason"], "group_limit")
            self.assertEqual(summary["updates"], 1)
            self.assertEqual(summary["sampled_groups"], 3)
            self.assertEqual(summary["active_tokens"], 2)
            torch.optim.AdamW.return_value.step.assert_called_once()
            model.save_pretrained.assert_called_once_with(out / "lora_update_001")
            rows = list(map(json.loads, (out / "train_metrics.jsonl").read_text().splitlines()))
            self.assertEqual([r["did_update"] for r in rows], [False, True])

    def test_two_live_envs_on_training_task(self):
        t = next(t for t in trainer.load_tasks_jsonl(str(trainer.DEFAULT_RL_TASKS)) if t.metadata["verifier"] == "static")
        tokenizer = MagicMock()
        tokenizer.apply_chat_template.return_value = "prompt</think>"
        tokenizer.encode.return_value = [1]
        tokenizer.decode.side_effect = lambda ids, **kw: (
            '{"name":"submit"}' if ids == [2] else '{"name":"run_sast"}')
        scanner = trainer.FastSastScanner(use_real_detectors=False)
        sandbox = MagicMock()
        sandbox.run_tests.return_value = NS(pass_rate=1., total_count=1, passed=True, timed_out=False)
        episodes = [trainer.rollout_episode(tokenizer, t, scanner, sandbox, "m0.5",
                                            "gated-v2", 2, 32, 1024, False, [0]) for _ in range(2)]
        generate = MagicMock(side_effect=[[[2], [3]], [[3]]])
        a, b = trainer.drive_episodes(episodes, generate)
        self.assertEqual((a.submitted, b.submitted), (True, False))
        self.assertEqual((len(a.turns), len(b.turns)), (1, 2))
        self.assertEqual(b.reward, -0.2)
