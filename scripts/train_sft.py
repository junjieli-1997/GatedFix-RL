"""Single-GPU Qwen3.5 LoRA SFT. Each example predicts one action with the real agent history."""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import random
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from gatedfix.env import parse_tool_call
from gatedfix.protocol import SYSTEM_PROMPT


def save_merged_model(model, tokenizer, base, output):
    """Keep the base processor metadata needed by vLLM even for text-only requests."""
    model.save_pretrained(output)
    tokenizer.save_pretrained(output)
    # This LoRA changes only text decoder layers. Keep the original processor
    # files verbatim without requiring image/video dependencies during merging.
    for name in ("preprocessor_config.json", "video_preprocessor_config.json",
                 "processor_config.json", "chat_template.jinja"):
        src, dst = Path(base) / name, output / name
        if src.is_file() and not dst.exists():
            shutil.copyfile(src, dst)


def read_data(path):
    episodes = []
    seen = set()
    counts = Counter()
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        row = json.loads(line)
        key = (row["source"], row["task_id"])
        if key in seen or key[0] not in {"seccodeplt_train", "safesql_train", "cweval_train"}:
            raise ValueError(f"Duplicate or non-training task at line {i}")
        seen.add(key)
        messages = row["messages"]
        roles = [m["role"] for m in messages]
        n = (len(messages) - 1) // 2
        if (row["profile"] != "m0.5" or not 2 <= n <= 5
                or roles != ["system"] + ["user", "assistant"] * n
                or messages[0]["content"] != SYSTEM_PROMPT):
            raise ValueError(f"Unexpected M0.5 conversation at line {i}")
        edited = False
        for j in range(2, len(messages), 2):
            text = messages[j]["content"]
            call = parse_tool_call(text)
            if (not call or call.format != "json" or not text.startswith("{")
                    or (call.name == "submit") != (j == len(messages) - 1)):
                raise ValueError(f"Unexpected action at line {i}, message {j}")
            edited |= call.name == "edit"
            counts[call.name] += 1
        if not edited:
            raise ValueError(f"No edit at line {i}")
        episodes.append(messages)
    if not episodes:
        raise ValueError("Empty SFT input")
    print(f"{len(episodes)} episodes, actions={dict(counts)}")
    return episodes


def encode_actions(messages, tokenizer, max_length):
    stop = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if stop is None or stop == tokenizer.unk_token_id:
        raise ValueError("Expected Qwen im_end token")
    for i in range(2, len(messages), 2):
        # Re-render each actual generation prefix. NoThink markers in past turns
        # may differ from those in the current generation prompt.
        prompt = tokenizer.apply_chat_template(messages[:i], tokenize=False,
                                               add_generation_prompt=True, enable_thinking=False)
        if not prompt.rstrip().endswith("</think>"):
            raise ValueError("Unexpected generation template. Check Qwen3.5 NoThink support.")
        prefix = tokenizer.encode(prompt, add_special_tokens=False)
        response = tokenizer.encode(messages[i]["content"], add_special_tokens=False) + [stop]
        if len(prefix) + len(response) > max_length:
            raise ValueError(f"Action would be truncated at {max_length}. Review input length.")
        yield {"input_ids": prefix + response, "labels": [-100] * len(prefix) + response}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/sft_pilot_502.jsonl")
    parser.add_argument("--model", default="/root/autodl-tmp/models/Qwen3.5-4B")
    parser.add_argument("--out", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check-data", action="store_true")
    mode.add_argument("--check-tokenizer", action="store_true")
    mode.add_argument("--train", action="store_true")
    mode.add_argument("--merge-adapter", type=Path)
    parser.add_argument("--max-length", type=int, default=6144)
    parser.add_argument("--max-steps", type=int, default=0, help="Optimizer steps, 0 for all epochs")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--accum", type=int, default=16)
    parser.add_argument("--rank", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.accum, args.epochs, args.rank, args.max_length) < 1 or args.max_steps < 0 or args.lr <= 0:
        parser.error("Invalid training settings")
    if (args.train or args.merge_adapter) and (not args.out or args.out.exists()):
        parser.error("Specify a new --out directory")
    if not args.merge_adapter:
        episodes = read_data(args.data)
        if args.check_data:
            return
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    if not args.merge_adapter:
        examples = [ex for episode in episodes for ex in encode_actions(episode, tok, args.max_length)]
        print("Decisions:", len(examples), "longest:", max(len(ex["input_ids"]) for ex in examples))
        if args.check_tokenizer:
            return

    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import Qwen3_5ForConditionalGeneration
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Use one CUDA GPU with BF16 support")
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    # local_files_only covers weights, but Transformers can still fetch Hub kernels.
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        args.model, dtype=torch.bfloat16, local_files_only=True, use_kernels=False, device_map={"": 0})
    if args.merge_adapter:
        merged = PeftModel.from_pretrained(model, str(args.merge_adapter)).merge_and_unload(safe_merge=True)
        save_merged_model(merged, tok, args.model, args.out)
        return

    # Only text decoder linear modules. Exclude the vision tower and the LM head.
    targets = [name for name, layer in model.named_modules()
               if ".language_model.layers." in name and isinstance(layer, torch.nn.Linear)]
    if not targets:
        raise RuntimeError("Cannot locate Qwen3.5 decoder projections")
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model = get_peft_model(model, LoraConfig(r=args.rank, lora_alpha=2 * args.rank,
                                           target_modules=targets, task_type="CAUSAL_LM"))
    model.print_trainable_parameters()
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    args.out.mkdir(parents=True)
    (args.out / "run.json").write_text(json.dumps(vars(args), default=str, indent=2))
    step = 0
    for epoch in range(args.epochs):
        rng.shuffle(examples)
        for start in range(0, len(examples), args.accum):
            batch = examples[start:start + args.accum]
            optimizer.zero_grad(set_to_none=True)
            loss_sum = 0.0
            for ex in batch:
                tensors = {k: torch.tensor([v], device="cuda") for k, v in ex.items()}
                loss = model(**tensors, use_cache=False).loss / len(batch)
                loss_sum += loss.detach().item()
                if not math.isfinite(loss_sum):
                    raise RuntimeError("Nonfinite loss")
                loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            optimizer.step()
            step += 1
            print(f"epoch={epoch+1} step={step} loss={loss_sum:.5f} grad_norm={float(norm):.4f}", flush=True)
            if args.max_steps and step >= args.max_steps:
                break
        model.save_pretrained(args.out / "adapter")
        if args.max_steps and step >= args.max_steps:
            break
    print("Saved LoRA to", args.out / "adapter")


if __name__ == "__main__":
    main()
