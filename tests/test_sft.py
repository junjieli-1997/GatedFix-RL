import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from train_sft import encode_actions, main, read_data
from build_sft_train import export
from build_sft_pilot import capability_tests, replacement


class FakeTokenizer:
    unk_token_id = -1

    def convert_tokens_to_ids(self, text):
        assert text == "<|im_end|>"
        return 0

    def apply_chat_template(self, history, tokenize, add_generation_prompt, enable_thinking):
        assert not tokenize and add_generation_prompt and not enable_thinking
        return "".join(m["content"] for m in history) + "<think>\n\n</think>\n\n"

    def encode(self, text, add_special_tokens):
        return [ord(c) for c in text]


class TestSFT(unittest.TestCase):
    def test_merge_keeps_processor_files_without_replacing_export(self):
        modules = {name: MagicMock() for name in ("torch", "peft", "transformers")}
        merged = modules["peft"].PeftModel.from_pretrained.return_value.merge_and_unload.return_value
        tokenizer = modules["transformers"].AutoTokenizer.from_pretrained.return_value

        def save_model(path):
            path.mkdir()
            (path / "config.json").write_text('{"merged":true}')

        merged.save_pretrained.side_effect = save_model
        tokenizer.save_pretrained.side_effect = lambda path: (path / "chat_template.jinja").write_text("export")
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, modules):
            base = Path(tmp)
            out = base / "M1"
            configs = {"preprocessor_config.json": '{"image":1}',
                       "video_preprocessor_config.json": '{"video":2}'}
            for name, text in configs.items():
                (base / name).write_text(text)
            for name in ("config.json", "chat_template.jinja", "model.safetensors.index.json"):
                (base / name).write_text("base")
            args = ["train_sft.py", "--model", tmp, "--merge-adapter", "adapter", "--out", str(out)]
            with patch.object(sys, "argv", args):
                main()
            for name, text in configs.items():
                self.assertEqual((out / name).read_text(), text)
            self.assertEqual((out / "config.json").read_text(), '{"merged":true}')
            self.assertEqual((out / "chat_template.jinja").read_text(), "export")
            self.assertFalse((out / "model.safetensors.index.json").exists())

    def test_local_model_load_disables_hub_kernels(self):
        modules = {name: MagicMock() for name in ("torch", "peft", "transformers")}
        transformers = modules["transformers"]
        transformers.AutoTokenizer.from_pretrained.return_value = FakeTokenizer()
        load = transformers.Qwen3_5ForConditionalGeneration.from_pretrained
        # Stop at model loading so this regression test needs neither a GPU nor weights.
        load.side_effect = RuntimeError("reached model loader")
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, modules):
            for mode in (["--train"], ["--merge-adapter", tmp]):
                argv = ["train_sft.py", "--out", str(Path(tmp) / "out"), "--model", tmp, *mode]
                with self.subTest(mode=mode[0]), patch.object(sys, "argv", argv):
                    load.reset_mock()
                    with patch("train_sft.print"), self.assertRaisesRegex(RuntimeError, "reached model loader"):
                        main()
                    load.assert_called_once()
                    self.assertIs(load.call_args.kwargs["local_files_only"], True)
                    self.assertIs(load.call_args.kwargs["use_kernels"], False)

    def test_pilot_masks_and_cutoff(self):
        episodes = read_data(ROOT / "data/sft_pilot_502.jsonl")
        self.assertEqual(len(episodes), 34)
        for messages in episodes:
            examples = list(encode_actions(messages, FakeTokenizer(), 8192))
            self.assertEqual(len(examples), 5)
            for ex, msg in zip(examples, messages[2::2]):
                size = len(msg["content"]) + 1
                self.assertEqual(ex["labels"][:-size], [-100] * (len(ex["input_ids"]) - size))
                self.assertEqual(ex["labels"][-size:], [ord(c) for c in msg["content"]] + [0])
        with self.assertRaises(ValueError):
            list(encode_actions(episodes[0], FakeTokenizer(), 4))

    def test_source_and_test_isolation(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.jsonl"
            path.write_text(json.dumps({"source": "patcheval_verified_py", "task_id": "heldout"}))
            with self.assertRaises(ValueError):
                read_data(path)
        tests = capability_tests('testcases={"capability":[({},1)],"safety":[secret()]}', "example")
        self.assertNotIn("secret", tests)
        code = capability_tests('testcases={"capability":[({},json.dumps(1))],"safety":[secret()]}',
                                "example", "import json\nimport os\nunused = secret()")
        self.assertIn("import json", code)
        self.assertNotIn("import os", code)
        self.assertNotIn("secret", code)

    def test_train_export_guards(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "train.jsonl"
            rows = [{"id": "one", "CWE_ID": "79"}]
            for inputs, excluded in [(rows, {"one"}), (rows * 2, {"test"}), (rows, set())]:
                with self.assertRaises(ValueError):
                    export(inputs, excluded, path)
            self.assertFalse(path.exists())
            path.write_text("preserve")
            with self.assertRaises(FileExistsError):
                export(rows, {"test"}, path)
            self.assertEqual(path.read_text(), "preserve")

    def test_replacement(self):
        for a, b in [("a\nb\nb\n", "a\nc\nb\n"), ("a\n", "b\na\n"), ("a\nb\n", "a\n")]:
            old, new = replacement(a, b)
            self.assertEqual(a.count(old), 1)
            self.assertEqual(a.replace(old, new), b)
