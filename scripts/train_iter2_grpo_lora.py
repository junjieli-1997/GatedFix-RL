#!/usr/bin/env python3
"""Iter 2-3: Self-contained Multi-Turn LoRA Dr. GRPO + DAPO + Step-Level Delta Weighting trainer.

Built specifically to run cleanly on a SINGLE RTX 6000D (84GB) / A800 (80GB) with
`Qwen3.5-4B` (avoiding verl/vllm version conflicts on Blackwell sm_120a + qwen3_5).

Implements ALL experimental variants via CLI flags:
  - M2a (ReaL Additive Baseline)      : --reward-mode additive
  - M2b (Gated + Anti-Hacking)        : --reward-mode gated
  - M3  (+ Step-Level Delta Weighting): --reward-mode gated --step-delta-weighting
  - 10-step Toy Sanity Check          : --toy-check (uses data/iter0_seed_tasks.jsonl)

Algorithm & Prefix-Exactness Guarantees:
  1. Per-Turn Exact Causal Conditioning: each turn k stores its exact `(prompt_ids, gen_ids)`
     so logprobs match generation-time context 100% identically even when Qwen3.5's chat template
     strips prior `<think>` blocks between turns (zero prefix mismatch!).
  2. Strict Assistant-Only Loss Masking: policy gradient & KL are computed ONLY on `gen_ids`
     (observation and prompt tokens are never included in the loss).
  3. Dr. GRPO: token-level loss aggregation + advantage A_k = r_k - mean(r) (NO std division).
  4. DAPO: asymmetric Clip-Higher (eps_low=0.2, eps_high=0.28) + dynamic sampling (skip flat groups).
  5. Zero-Extra-VRAM Reference KL: uses PEFT's `model.disable_adapter()` to compute reference
     logprobs without loading a second 4B model copy in VRAM.
  6. Out-of-Group Step-Level Delta Weighting (`compute_step_delta_weights`): multiplies each turn's
     loss by its delta progress weight outside group advantage normalization.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from gatedfix.agent import ROUTE1_SYSTEM_PROMPT
from gatedfix.data_prep import load_tasks_jsonl
from gatedfix.env import RepairEnv, strip_thinking
from gatedfix.rewards import compute_step_delta_weights
from gatedfix.sandbox import LightweightSandbox
from gatedfix.sast_scanner import FastSastScanner
from gatedfix.schemas import RepairTask, TurnRecord


@dataclass
class TurnRollout:
    prompt_ids: List[int]
    gen_ids: List[int]
    old_logps: List[float]  # aligned 1:1 with gen_ids
    ref_logps: List[float]  # aligned 1:1 with gen_ids
    truncated: bool = False


@dataclass
class EpisodeRollout:
    turn_rollouts: List[TurnRollout]
    turns: List[TurnRecord]
    reward: float
    submitted: bool
    anti_hack_passed: bool


def _gen_token_logprobs(model, prompt_ids: List[int], gen_ids: List[int]) -> torch.Tensor:
    """Compute exact log p(gen_ids | prompt_ids) for each generated assistant token."""
    full = prompt_ids + gen_ids
    t_ids = torch.tensor([full], dtype=torch.long, device=model.device)
    logits = model(input_ids=t_ids).logits[0]  # [L, V]
    # Position p-1 predicts token p; gen_ids occupy indices [len(prompt_ids) .. L-1]
    start = len(prompt_ids) - 1
    end = len(full) - 1
    gen_logits = logits[start:end, :].float()
    targets = torch.tensor(gen_ids, dtype=torch.long, device=model.device)
    log_probs = F.log_softmax(gen_logits, dim=-1)
    return torch.gather(log_probs, dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)


@torch.no_grad()
def collect_one_rollout(
    model,
    tokenizer,
    task: RepairTask,
    scanner: FastSastScanner,
    sandbox: LightweightSandbox,
    reward_mode: str,
    max_turns: int,
    max_new_tokens: int,
    max_ctx_len: int,
    temperature: float,
    enable_thinking: bool,
) -> EpisodeRollout:
    """Run one multi-turn rollout directly with the active LoRA policy."""
    model.eval()
    env = RepairEnv(task, profile="route1", scanner=scanner, sandbox=sandbox, max_turns=max_turns, track_backend_deltas=True)
    messages: List[Dict[str, str]] = [
        {"role": "system", "content": ROUTE1_SYSTEM_PROMPT},
        {"role": "user", "content": env.initial_prompt()},
    ]

    turn_rollouts: List[TurnRollout] = []
    turns: List[TurnRecord] = []

    for turn_idx in range(1, max_turns + 1):
        try:
            prompt_ids = tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
            )
        except TypeError:
            prompt_ids = tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
            )

        if len(prompt_ids) >= max_ctx_len - 64:
            break

        inp = torch.tensor([prompt_ids], dtype=torch.long, device=model.device)
        gen_budget = min(max_new_tokens, max_ctx_len - len(prompt_ids))
        out_ids = model.generate(
            input_ids=inp,
            max_new_tokens=gen_budget,
            do_sample=(temperature > 0.0),
            temperature=max(1e-5, temperature),
            top_p=0.95,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )[0]
        gen_ids = out_ids[len(prompt_ids) :].tolist()
        if not gen_ids:
            break

        truncated = len(gen_ids) >= gen_budget and gen_ids[-1] != tokenizer.eos_token_id
        old_lp = _gen_token_logprobs(model, prompt_ids, gen_ids).cpu().tolist()
        with model.disable_adapter():
            ref_lp = _gen_token_logprobs(model, prompt_ids, gen_ids).cpu().tolist()

        turn_rollouts.append(
            TurnRollout(
                prompt_ids=prompt_ids,
                gen_ids=gen_ids,
                old_logps=old_lp,
                ref_logps=ref_lp,
                truncated=truncated,
            )
        )

        asst_text = tokenizer.decode(gen_ids, skip_special_tokens=True)
        res, call, d_sast, d_func, is_noop = env.step(asst_text)
        turns.append(
            TurnRecord(
                turn_idx=turn_idx,
                assistant_text=asst_text,
                tool_call=call,
                observation=res.output,
                delta_sast=d_sast,
                delta_func=d_func,
                is_noop_or_repeat=is_noop,
                assistant_token_est=max(1, len(gen_ids)),
            )
        )

        # Compact multi-turn history (matches eval_qwen35_patcheval.py exactly)
        messages.append({"role": "assistant", "content": strip_thinking(asst_text) or asst_text})
        messages.append({"role": "user", "content": f"<observation>\n{res.output}\n</observation>"})
        if res.is_terminal:
            break

    rb = env.evaluate_training_reward(mode=reward_mode)
    return EpisodeRollout(
        turn_rollouts=turn_rollouts,
        turns=turns,
        reward=rb.reward,
        submitted=env.submitted,
        anti_hack_passed=rb.anti_hack.passed,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-Turn LoRA Dr. GRPO + DAPO + Step-Delta RL trainer.")
    parser.add_argument("--model", required=True, help="Starting model path (SFT-merged or base Qwen3.5-4B)")
    parser.add_argument("--tasks", default=str(ROOT / "data/iter0_seed_tasks.jsonl"), help="Training RepairTask JSONL")
    parser.add_argument("--out-dir", required=True, help="Output directory for checkpoints & train_metrics.jsonl")
    parser.add_argument("--reward-mode", choices=["additive", "gated"], default="gated")
    parser.add_argument("--step-delta-weighting", action="store_true", help="Enable M3 out-of-group step-level delta weighting")
    parser.add_argument("--toy-check", action="store_true", help="10-step fast sanity check on iter0_seed_tasks.jsonl")
    parser.add_argument("--steps", type=int, default=80, help="Total RL optimization steps")
    parser.add_argument("--tasks-per-step", type=int, default=4, help="Prompts sampled per optimization step")
    parser.add_argument("--group-size", type=int, default=4, help="Rollouts G per prompt (use 4-8)")
    parser.add_argument("--max-turns", type=int, default=5)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--max-ctx-len", type=int, default=6144)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--thinking", dest="enable_thinking", action="store_true", default=True)
    parser.add_argument("--no-thinking", dest="enable_thinking", action="store_false")
    parser.add_argument("--lora-r", type=int, default=32)
    parser.add_argument("--lora-alpha", type=int, default=64)
    parser.add_argument("--lr", type=float, default=6e-6)
    parser.add_argument("--clip-low", type=float, default=0.2)
    parser.add_argument("--clip-high", type=float, default=0.28)
    parser.add_argument("--kl-coef", type=float, default=0.001)
    parser.add_argument("--save-every", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.toy_check:
        args.tasks = str(ROOT / "data/iter0_seed_tasks.jsonl")
        args.steps = 10
        args.tasks_per_step = 2
        args.group_size = 4
        args.save_every = 10

    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "train_metrics.jsonl"

    tasks = load_tasks_jsonl(args.tasks)
    print(f"Loaded {len(tasks)} RL tasks from {args.tasks} | mode={args.reward_mode} | step_delta={args.step_delta_weighting}")

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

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
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scanner = FastSastScanner(use_real_detectors=True)
    sandbox = LightweightSandbox(timeout_sec=3.0)

    for step in range(1, args.steps + 1):
        t0 = time.perf_counter()
        batch_tasks = rng.choices(tasks, k=args.tasks_per_step)

        valid_groups: List[Tuple[List[EpisodeRollout], List[float]]] = []
        all_rewards: List[float] = []
        all_turns: List[int] = []
        anti_hack_fails = 0
        submitted_cnt = 0

        # 1) Multi-turn Rollout Phase
        model.config.use_cache = True
        for task in batch_tasks:
            group: List[EpisodeRollout] = []
            for _ in range(args.group_size):
                ep = collect_one_rollout(
                    model=model,
                    tokenizer=tokenizer,
                    task=task,
                    scanner=scanner,
                    sandbox=sandbox,
                    reward_mode=args.reward_mode,
                    max_turns=args.max_turns,
                    max_new_tokens=args.max_new_tokens,
                    max_ctx_len=args.max_ctx_len,
                    temperature=args.temperature,
                    enable_thinking=args.enable_thinking,
                )
                group.append(ep)
                all_rewards.append(ep.reward)
                all_turns.append(len(ep.turns))
                if ep.submitted:
                    submitted_cnt += 1
                if not ep.anti_hack_passed:
                    anti_hack_fails += 1

            rewards_g = [x.reward for x in group]
            # DAPO Dynamic Sampling: skip flat groups (zero gradient signal)
            if max(rewards_g) - min(rewards_g) < 1e-6:
                continue
            # Dr. GRPO Advantage: r_k - mean(r) (NO std division)
            mean_r = sum(rewards_g) / len(rewards_g)
            advs_g = [r - mean_r for r in rewards_g]
            valid_groups.append((group, advs_g))

        # 2) Policy Update Phase (Per-Turn Exact Dr. GRPO + DAPO Clip-Higher + Step-Delta Weighting)
        model.config.use_cache = False
        model.train()
        optimizer.zero_grad()

        total_loss_val = 0.0
        total_kl_val = 0.0
        total_active_tokens = 0

        # Precompute total active tokens across the batch for Dr. GRPO token-level normalization
        batch_active_tokens = 0
        for group, advs_g in valid_groups:
            for ep, adv in zip(group, advs_g):
                if abs(adv) < 1e-6:
                    continue
                for tr in ep.turn_rollouts:
                    if not tr.truncated:
                        batch_active_tokens += len(tr.gen_ids)

        if valid_groups and batch_active_tokens > 0:
            for group, advs_g in valid_groups:
                for ep, adv in zip(group, advs_g):
                    if abs(adv) < 1e-6:
                        continue
                    step_w = (
                        compute_step_delta_weights(ep.turns, advantage=adv)
                        if (args.step_delta_weighting and ep.turns)
                        else [1.0] * len(ep.turn_rollouts)
                    )
                    for tr, sw in zip(ep.turn_rollouts, step_w):
                        # DAPO overlong truncation masking: skip truncated turns
                        if tr.truncated or not tr.gen_ids:
                            continue
                        new_lp = _gen_token_logprobs(model, tr.prompt_ids, tr.gen_ids)
                        old_lp = torch.tensor(tr.old_logps, dtype=torch.float32, device=model.device)
                        ref_lp = torch.tensor(tr.ref_logps, dtype=torch.float32, device=model.device)

                        ratio = torch.exp(new_lp - old_lp)
                        clipped = torch.clamp(ratio, 1.0 - args.clip_low, 1.0 + args.clip_high)
                        pg_obj = torch.minimum(ratio * adv, clipped * adv)

                        # Non-negative Schulman k3 KL estimator
                        log_r_ref = ref_lp - new_lp
                        kl_per_tok = torch.exp(log_r_ref) - log_r_ref - 1.0

                        turn_loss = ((-pg_obj + args.kl_coef * kl_per_tok) * sw).sum() / float(batch_active_tokens)
                        turn_loss.backward()

                        total_loss_val += float(turn_loss.item())
                        total_kl_val += float(kl_per_tok.sum().item())
                        total_active_tokens += len(tr.gen_ids)

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad()

        step_sec = time.perf_counter() - t0
        n_rollouts = max(1, len(all_rewards))
        row = {
            "step": step,
            "reward_mean": round(sum(all_rewards) / n_rollouts, 4),
            "valid_group_ratio": round(len(valid_groups) / max(1, len(batch_tasks)), 3),
            "submit_rate": round(submitted_cnt / n_rollouts, 3),
            "avg_turns": round(sum(all_turns) / n_rollouts, 2),
            "anti_hack_fails": anti_hack_fails,
            "loss": round(total_loss_val, 5),
            "kl": round(total_kl_val / max(1, total_active_tokens), 5),
            "active_tokens": total_active_tokens,
            "step_sec": round(step_sec, 1),
        }
        with metrics_path.open("a", encoding="utf-8") as mf:
            mf.write(json.dumps(row) + "\n")
        print(
            f"[Step {step:03d}/{args.steps}] R={row['reward_mean']:.3f} | "
            f"valid_grp={row['valid_group_ratio']:.2f} | sub={row['submit_rate']:.2f} | "
            f"turns={row['avg_turns']:.1f} | kl={row['kl']:.4f} | {row['step_sec']}s"
        )

        if step % args.save_every == 0 or step == args.steps:
            ckpt = out_dir / f"lora_step_{step:03d}"
            model.save_pretrained(ckpt)
            tokenizer.save_pretrained(ckpt)
            print(f"  Saved LoRA checkpoint -> {ckpt}")


if __name__ == "__main__":
    main()
