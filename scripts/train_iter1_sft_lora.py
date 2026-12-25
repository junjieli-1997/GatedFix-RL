#!/usr/bin/env python3
"""Iter 1: Lightweight LoRA SFT with strict assistant-only loss masking + weight merge.

Designed for single-GPU RTX 6000D (84GB) or A800/A100 (80GB) on AutoDL.
Trains LoRA (r=64, alpha=128, all-linear) on rejection-sampled multi-turn trajectories,
masks out system/user/observation tokens (labels = -100), and merges weights into
`--merge-out` so Iter 2 RL attaches a fresh LoRA cleanly.

Example:
  python3 scripts/train_iter1_sft_lora.py \
      --model /root/autodl-fs/models/Qwen3.5-4B \
      --data data/sft_trajectories.jsonl \
      --lora-out /root/autodl-fs/outputs/m1_sft_lora \
      --merge-out /root/autodl-fs/models/Qwen3.5-4B-SFT-merged \
      --epochs 2 --lr 3e-5
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List

import torch
from torch.utils.data import DataLoader, Dataset


def build_assistant_masked_sample(tokenizer, messages: List[Dict[str, str]], max_len: int) -> Dict[str, List[int]]:
    """Tokenize multi-turn chat and mask everything except assistant turns with -100."""
    input_ids: List[int] = []
    labels: List[int] = []

    for i, msg in enumerate(messages):
        prefix_ids = tokenizer.apply_chat_template(
            messages[: i + 1],
            tokenize=True,
            add_generation_prompt=False,
        )
        prev_ids = (
            tokenizer.apply_chat_template(
                messages[:i],
                tokenize=True,
                add_generation_prompt=False,
            )
            if i > 0
            else []
        )
        new_tokens = prefix_ids[len(prev_ids) :]
        input_ids.extend(new_tokens)
        if msg["role"] == "assistant":
            labels.extend(new_tokens)
        else:
            labels.extend([-100] * len(new_tokens))

    input_ids = input_ids[:max_len]
    labels = labels[:max_len]
    return {"input_ids": input_ids, "labels": labels}


class SftDataset(Dataset):
    def __init__(self, samples: List[Dict[str, List[int]]]) -> None:
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, List[int]]:
        return self.samples[idx]


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Iter 1 cold-start LoRA SFT and merge weights.")
    parser.add_argument("--model", required=True, help="Base model local path (e.g. /root/autodl-fs/models/Qwen3.5-4B)")
    parser.add_argument("--data", required=True, help="SFT trajectories JSONL from collect_sft_trajectories.py")
    parser.add_argument("--lora-out", required=True, help="Directory to save SFT LoRA adapter")
    parser.add_argument("--merge-out", default=None, help="Optional directory to save merged bf16 model for RL")
    parser.add_argument("--max-len", type=int, default=6144)
    parser.add_argument("--lora-r", type=int, default=64)
    parser.add_argument("--lora-alpha", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=8)
    args = parser.parse_args()

    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    raw_rows = [json.loads(l) for l in Path(args.data).read_text(encoding="utf-8").splitlines() if l.strip()]
    samples = [build_assistant_masked_sample(tokenizer, r["messages"], args.max_len) for r in raw_rows]
    print(f"Loaded {len(samples)} SFT trajectories (assistant-only loss masked).")

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    model.gradient_checkpointing_enable()
    model.config.use_cache = False

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    loader = DataLoader(SftDataset(samples), batch_size=1, shuffle=True, collate_fn=lambda b: b[0])
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = max(1, math.ceil(len(samples) * args.epochs / args.grad_accum))
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=max(1, total_steps // 10), num_training_steps=total_steps)

    model.train()
    step = 0
    optimizer.zero_grad()
    for epoch in range(1, args.epochs + 1):
        running_loss = 0.0
        for i, item in enumerate(loader, 1):
            inp = torch.tensor([item["input_ids"]], dtype=torch.long, device=model.device)
            lbl = torch.tensor([item["labels"]], dtype=torch.long, device=model.device)
            out = model(input_ids=inp, labels=lbl)
            loss = out.loss / args.grad_accum
            loss.backward()
            running_loss += out.loss.item()

            if i % args.grad_accum == 0 or i == len(loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                step += 1
                if step % 5 == 0 or i == len(loader):
                    print(f"[Epoch {epoch}/{args.epochs} | Step {step}/{total_steps}] loss={running_loss / min(i, args.grad_accum):.4f}")
                    running_loss = 0.0

    Path(args.lora_out).mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.lora_out)
    tokenizer.save_pretrained(args.lora_out)
    print(f"Saved SFT LoRA adapter -> {args.lora_out}")

    if args.merge_out:
        print(f"Merging SFT LoRA into base model -> {args.merge_out}")
        merged = model.merge_and_unload()
        Path(args.merge_out).mkdir(parents=True, exist_ok=True)
        merged.save_pretrained(args.merge_out, safe_serialization=True)
        tokenizer.save_pretrained(args.merge_out)
        print("Merge complete! Ready for Iter 2 RL.")


if __name__ == "__main__":
    main()
