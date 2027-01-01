#!/usr/bin/env python3
"""Iter 2-3: Self-contained Multi-Turn LoRA Dr. GRPO + DAPO + Step-Level Delta Weighting trainer.

Aligned to the M0.5 JSON protocol used by M1 SFT (`scripts/train_sft.py`) and the 164-task
SecCodePLT+ Docker evaluation (`scripts/eval_func_sec.py`), and built specifically to run cleanly
on a SINGLE RTX 6000D (84GB) / A800 (80GB) with `Qwen3.5-4B` (including `M1-akvaQe`).

Implements ALL experimental variants via CLI flags:
  - Pre-RL Smoke Test                 : --smoke-test (3 steps, 2 tasks/step, G=4, VRAM/time report)
  - Offline Check (no GPU needed)     : --check-only (validates tasks, tokenizer, NoThink template)
  - M2a (ReaL Additive Baseline)      : --reward-mode additive
  - M2b (Gated + Strong Func Penalty) : --reward-mode gated
  - M3  (+ Step-Level Delta Weighting): --reward-mode gated --step-delta-weighting
  - Merge LoRA for vLLM eval          : --merge-adapter <adapter_dir> --out-dir <merged_dir>

Algorithm & Protocol-Alignment Guarantees:
  1. Exact M0.5 Protocol Parity: uses `profile="m0.5"`, `SYSTEM_PROMPTS["m0.5"]`, `enable_thinking=False`,
     `max_turns=5`, `<|im_end|>` stop token check, and `<observation>...</observation>` turns —
     identical to `train_sft.py` and `eval_func_sec.py`.
  2. Exact Qwen3.5 Offline Loading & Decoder-Only LoRA: loads `Qwen3_5ForConditionalGeneration` with
     `local_files_only=True, use_kernels=False` and attaches LoRA ONLY to `.language_model.layers.`
     linear projections (excluding vision tower and LM head).
  3. Per-Turn Exact Causal Conditioning: each turn stores `(prompt_ids, gen_ids)` so logprobs match
     generation-time context 100% identically.
  4. Strict Assistant-Only Loss Masking + Dr. GRPO (no std division) + DAPO Clip-Higher & Dynamic
     Sampling + Zero-Extra-VRAM Reference KL via `model.disable_adapter()`.
  5. Stronger Functionality Failure Penalty: over-defense (`func_fail & sast_clean`) receives `-0.6`,
     general functional failure receives `-0.5`, and comment/AST-noop edits cannot earn `1.0`.
  6. CWE-Targeted Backend Reward Verifier: keeps online `run_sast` identical to M0.5 (`target_cwe=None`),
     while backend reward & step-delta SAST check all 12 SecCodePLT+ CWEs with `target_cwe=task.cwe_id`.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import random
import shutil
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from gatedfix.curriculum import EPS, Pools, classify, save_json
from gatedfix.agent import SYSTEM_PROMPTS
from gatedfix.data_prep import load_tasks_jsonl
from gatedfix.env import RepairEnv, strip_thinking
from gatedfix.rewards import (
    compute_additive_reward,
    compute_gated_reward,
    compute_step_delta_weights,
)
from gatedfix.sandbox import LightweightSandbox, check_syntax
from gatedfix.sast_scanner import FastSastScanner, check_anti_hacking
from gatedfix.schemas import RepairTask, RewardBreakdown, TurnRecord

DEFAULT_RL_TASKS = ROOT / "data/rl_train_tasks.jsonl"
DEFAULT_SEED_TASKS = ROOT / "data/iter0_seed_tasks.jsonl"


@dataclass
class TurnRollout:
    prompt_ids: List[int]
    gen_ids: List[int]
    old_logps: List[float]  # aligned 1:1 with gen_ids
    ref_logps: List[float]  # aligned 1:1 with gen_ids
    truncated: bool = False


@dataclass
class EpisodeRollout:
    task_id: str
    cwe_id: str
    turn_rollouts: List[TurnRollout]
    turns: List[TurnRecord]
    reward: float
    submitted: bool
    syntax_ok: bool
    func_passed: bool
    sast_clean: bool
    anti_hack_passed: bool
    is_overdefense: bool
    canonical_json_turns: int
    parse_errors: int
    final_sha256: str
    hidden_sast_clean: bool


def save_merged_model(model, tokenizer, base: str | Path, output: Path) -> None:
    """Save merged BF16 weights and preserve Qwen3.5 processor configs needed by vLLM."""
    model.save_pretrained(output)
    tokenizer.save_pretrained(output)
    for name in (
        "preprocessor_config.json",
        "video_preprocessor_config.json",
        "processor_config.json",
        "chat_template.jinja",
    ):
        src, dst = Path(base) / name, output / name
        if src.is_file() and not dst.exists():
            shutil.copyfile(src, dst)


def find_qwen35_decoder_targets(model) -> List[str]:
    """Select only Qwen3.5 text decoder linear modules (exclude vision tower & LM head)."""
    import torch

    targets = [
        name
        for name, layer in model.named_modules()
        if ".language_model.layers." in name and isinstance(layer, torch.nn.Linear)
    ]
    if not targets:
        raise RuntimeError("Cannot locate Qwen3.5 text decoder linear projections (.language_model.layers.)")
    return targets


def render_prompt_ids(
    tokenizer,
    messages: List[Dict[str, str]],
    enable_thinking: bool,
) -> List[int]:
    """Render chat messages into exact token IDs matching train_sft.py / eval_func_sec.py."""
    try:
        prompt_text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
    except TypeError:
        if not enable_thinking:
            raise ValueError("Tokenizer chat template does not support enable_thinking=False.")
        prompt_text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
    if not enable_thinking and not prompt_text.rstrip().endswith("</think>"):
        raise ValueError("Unexpected generation template. Check Qwen3.5 NoThink support.")
    return tokenizer.encode(prompt_text, add_special_tokens=False)


def resolve_stop_token_ids(tokenizer) -> List[int]:
    """Collect valid stop token IDs, requiring Qwen <|im_end|> when present in vocab."""
    stop_ids: List[int] = []
    im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if im_end is not None and im_end != tokenizer.unk_token_id:
        stop_ids.append(int(im_end))
    if tokenizer.eos_token_id is not None:
        eos = tokenizer.eos_token_id
        if isinstance(eos, int) and eos not in stop_ids:
            stop_ids.append(eos)
        elif isinstance(eos, (list, tuple)):
            for tid in eos:
                if int(tid) not in stop_ids:
                    stop_ids.append(int(tid))
    if not stop_ids:
        raise ValueError("Tokenizer has neither <|im_end|> nor eos_token_id.")
    return stop_ids


def _has_semantic_ast_change(orig_code: str, curr_code: str) -> bool:
    """Return True only if Python AST changed (blocks comment/whitespace-only reward hacking)."""
    try:
        return ast.dump(ast.parse(orig_code)) != ast.dump(ast.parse(curr_code))
    except SyntaxError:
        return orig_code != curr_code


def evaluate_rl_reward(
    env: RepairEnv,
    scanner: FastSastScanner,
    sandbox: LightweightSandbox,
    reward_mode: str = "gated",
    func_fail_penalty: float = -0.5,
    overdefense_penalty: float = -0.6,
    syntax_fail_penalty: float = -0.5,
    no_submit_penalty: float = -0.2,
) -> RewardBreakdown:
    """Compute backend RL reward with CWE-targeted SAST + strong functionality failure penalty.

    Keeps the agent-facing `RepairEnv` 100% aligned with `M0.5` inference (`eval_func_sec.py`),
    while evaluating backend SAST with `target_cwe=env.task.cwe_id` so all 12 SecCodePLT+ CWEs
    get real static security verification during RL.
    """
    orig_code = env.orig_files[env.task.target_file]
    curr_code = env.curr_files[env.task.target_file]
    syntax_ok, _ = check_syntax(curr_code)
    primary_sast = scanner.scan_primary(curr_code, target_cwe=env.task.cwe_id)
    hidden_sast = scanner.scan_hidden_secondary(curr_code)
    anti_hack = check_anti_hacking(orig_code, curr_code)
    test_report = sandbox.run_tests(env.curr_files, env.task.unit_tests)

    if reward_mode == "additive":
        return compute_additive_reward(
            syntax_ok=syntax_ok,
            submitted=env.submitted,
            test_report=test_report,
            sast_report=primary_sast,
        )

    rb = compute_gated_reward(
        syntax_ok=syntax_ok,
        submitted=env.submitted,
        test_report=test_report,
        primary_sast=primary_sast,
        hidden_sast=hidden_sast,
        anti_hack=anti_hack,
        func_fail_penalty=func_fail_penalty,
        overdefense_penalty=overdefense_penalty,
        syntax_fail_penalty=syntax_fail_penalty,
        no_submit_penalty=no_submit_penalty,
    )

    if env.profile == "m0.5" and rb.reward > 0:
        if test_report.total_count <= 0:
            rb.reward = 0.0
            rb.func_pass_rate = 0.0
            rb.notes = "No functional tests executed."
        elif rb.reward >= 0.999 and (
            not env.get_git_diff().strip() or not _has_semantic_ast_change(orig_code, curr_code)
        ):
            rb.reward = 0.0
            rb.notes = "Empty or comment-only patch cannot count as a verified repair."
    return rb


def _gen_token_logprobs(model, prompt_ids: List[int], gen_ids: List[int]):
    """Compute exact log p(gen_ids | prompt_ids) for each generated assistant token.

    Uses fused `-F.cross_entropy` to avoid materializing an extra `[G, V]` FP32 log_probs tensor
    on Qwen3.5's ~248K vocabulary, and always forces `use_cache=False`.
    """
    import torch
    import torch.nn.functional as F

    full = prompt_ids + gen_ids
    t_ids = torch.tensor([full], dtype=torch.long, device=model.device)
    logits = model(input_ids=t_ids, use_cache=False).logits[0]  # [L, V]
    start = len(prompt_ids) - 1
    end = len(full) - 1
    gen_logits = logits[start:end, :].float()
    targets = torch.tensor(gen_ids, dtype=torch.long, device=model.device)
    return -F.cross_entropy(gen_logits, targets, reduction="none")


def generate_batch(model, tokenizer, prompts, budget, temperature, stop_ids):
    """Left-pad only for generation. Keep the first stop token but no trailing padding."""
    import torch

    width = max(map(len, prompts))
    padded = [[tokenizer.pad_token_id] * (width - len(p)) + p for p in prompts]
    masks = [[0] * (width - len(p)) + [1] * len(p) for p in prompts]
    model.config.use_cache = True
    try:
        out = model.generate(
            input_ids=torch.tensor(padded, device=model.device),
            attention_mask=torch.tensor(masks, device=model.device),
            max_new_tokens=budget, do_sample=temperature > 0,
            temperature=max(1e-5, temperature), top_p=0.95,
            pad_token_id=tokenizer.pad_token_id, eos_token_id=list(stop_ids), use_cache=True,
        )
        rows = out[:, width:].tolist()
    finally:
        model.config.use_cache = False
    return [row[:next((i + 1 for i, token in enumerate(row) if token in stop_ids), len(row))]
            for row in rows]


def drive_episodes(episodes, generate):
    """Each coroutine owns a RepairEnv. Batch live turns with the same generation budget."""
    results = [None] * len(episodes)
    pending = dict.fromkeys(range(len(episodes)))
    while pending:
        buckets = {}
        for i, response in pending.items():
            try:
                prompt, budget = episodes[i].send(response)
            except StopIteration as done:
                results[i] = done.value
            else:
                buckets.setdefault(budget, []).append((i, prompt))
        pending = {}
        for budget, batch in buckets.items():
            rows = generate([p for _, p in batch], budget)
            if len(rows) != len(batch):
                raise RuntimeError("Wrong generation batch size")
            pending.update((i, row) for (i, _), row in zip(batch, rows))
    return results


def collect_group(model, tokenizer, task, scanner, sandbox, args, stop_ids):
    import torch

    model.eval()
    def generate(prompts, budget):
        return generate_batch(model, tokenizer, prompts, budget, args.temperature, stop_ids)

    group = []
    with torch.no_grad():
        while len(group) < args.group_size:
            size = min(args.rollout_batch_size, args.group_size - len(group))
            episodes = [
                rollout_episode(tokenizer, task, scanner, sandbox, args.profile, args.reward_mode,
                                args.max_turns, args.max_new_tokens, args.max_ctx_len,
                                args.enable_thinking, stop_ids, args.func_fail_penalty,
                                args.overdefense_penalty, args.no_submit_penalty)
                for _ in range(size)
            ]
            group.extend(drive_episodes(episodes, generate))
    return group


def prepare_logprobs(model, groups):
    """No parameter changes during collection. Skip both forward passes on filtered turns."""
    import torch

    model.eval()
    with torch.no_grad():
        for group, advantages in groups:
            for ep, adv in zip(group, advantages):
                if abs(adv) < EPS:
                    continue
                for tr in ep.turn_rollouts:
                    if tr.truncated or not tr.gen_ids:
                        continue
                    tr.old_logps = _gen_token_logprobs(model, tr.prompt_ids, tr.gen_ids).cpu().tolist()
                    with model.disable_adapter():
                        tr.ref_logps = _gen_token_logprobs(model, tr.prompt_ids, tr.gen_ids).cpu().tolist()


def rollout_episode(
    tokenizer,
    task: RepairTask,
    scanner: FastSastScanner,
    sandbox: LightweightSandbox,
    profile: str,
    reward_mode: str,
    max_turns: int,
    max_new_tokens: int,
    max_ctx_len: int,
    enable_thinking: bool,
    stop_token_ids: Sequence[int],
    func_fail_penalty: float = -0.5,
    overdefense_penalty: float = -0.6,
    no_submit_penalty: float = -0.2,
):
    env = RepairEnv(
        task,
        profile=profile,
        scanner=scanner,
        sandbox=sandbox,
        max_turns=max_turns,
        track_backend_deltas=True,
    )
    messages: List[Dict[str, str]] = [
        {"role": "system", "content": SYSTEM_PROMPTS[profile]},
        {"role": "user", "content": env.initial_prompt()},
    ]

    # Track CWE-targeted backend SAST count independently for M3 step-delta weighting
    prev_backend_sast = scanner.scan_primary(
        env.curr_files[task.target_file], target_cwe=task.cwe_id
    ).num_findings

    turn_rollouts: List[TurnRollout] = []
    turns: List[TurnRecord] = []
    canonical_json_turns = 0
    parse_errors = 0
    stop_set = set(stop_token_ids)

    for turn_idx in range(1, max_turns + 1):
        prompt_ids = render_prompt_ids(tokenizer, messages, enable_thinking=enable_thinking)
        if len(prompt_ids) >= max_ctx_len - 64:
            break

        gen_budget = min(max_new_tokens, max_ctx_len - len(prompt_ids))
        gen_ids = yield prompt_ids, gen_budget
        if not gen_ids:
            break

        truncated = len(gen_ids) >= gen_budget and gen_ids[-1] not in stop_set
        turn_rollouts.append(
            TurnRollout(
                prompt_ids=prompt_ids,
                gen_ids=gen_ids,
                old_logps=[],
                ref_logps=[],
                truncated=truncated,
            )
        )

        asst_text = tokenizer.decode(gen_ids, skip_special_tokens=True)
        res, call, _env_d_sast, d_func, is_noop = env.step(asst_text)

        if call is None:
            parse_errors += 1
        elif call.format == "json":
            canonical_json_turns += 1

        d_sast = 0
        if call is not None and call.name == "edit" and not is_noop:
            curr_backend_sast = scanner.scan_primary(
                env.curr_files[task.target_file], target_cwe=task.cwe_id
            ).num_findings
            d_sast = prev_backend_sast - curr_backend_sast
            prev_backend_sast = curr_backend_sast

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

        messages.append({"role": "assistant", "content": strip_thinking(asst_text) or asst_text})
        messages.append({"role": "user", "content": f"<observation>\n{res.output}\n</observation>"})
        if res.is_terminal:
            break

    rb = evaluate_rl_reward(
        env=env,
        scanner=scanner,
        sandbox=sandbox,
        reward_mode=reward_mode,
        func_fail_penalty=func_fail_penalty,
        overdefense_penalty=overdefense_penalty,
        no_submit_penalty=no_submit_penalty,
    )
    func_passed = rb.syntax_ok and rb.submitted and rb.func_pass_rate >= 1.0
    is_overdefense = rb.syntax_ok and rb.submitted and (rb.func_pass_rate < 1.0) and rb.sast_clean
    return EpisodeRollout(
        task_id=task.task_id,
        cwe_id=task.cwe_id,
        turn_rollouts=turn_rollouts,
        turns=turns,
        reward=rb.reward,
        submitted=env.submitted,
        syntax_ok=rb.syntax_ok,
        func_passed=func_passed,
        sast_clean=rb.sast_clean,
        hidden_sast_clean=rb.hidden_sast_clean,
        anti_hack_passed=rb.anti_hack.passed,
        is_overdefense=is_overdefense,
        canonical_json_turns=canonical_json_turns,
        parse_errors=parse_errors,
        final_sha256=hashlib.sha256(json.dumps(env.curr_files, sort_keys=True).encode()).hexdigest(),
    )


def group_record(task, group):
    return dict(task_id=task.task_id, cwe=task.cwe_id,
                rewards=[ep.reward for ep in group],
                final_sha256=[ep.final_sha256 for ep in group],
                submitted=[ep.submitted for ep in group],
                func_passed=[ep.func_passed for ep in group],
                sast_clean=[ep.sast_clean for ep in group],
                hidden_sast_clean=[ep.hidden_sast_clean for ep in group],
                anti_hack_passed=[ep.anti_hack_passed for ep in group],
                truncated=[any(t.truncated for t in ep.turn_rollouts) for ep in group])


def initialize_pools(args, tasks, collect, out_dir):
    import torch

    pools = Pools(tasks)
    config = {k: getattr(args, k) for k in (
        "model", "group_size", "profile", "reward_mode", "temperature", "max_turns",
        "max_ctx_len", "max_new_tokens", "enable_thinking", "func_fail_penalty",
        "overdefense_penalty", "no_submit_penalty", "seed")}
    config["tasks_sha256"] = hashlib.sha256(Path(args.tasks).read_bytes()).hexdigest()
    path = out_dir / "m1_pools.json"
    if args.pool_seed:
        pools.load_seed(args.pool_seed, config)
    else:
        if path.exists():
            pools.load_seed(path, config, partial=True)
            data = json.loads(path.read_text())
        else:
            data = dict(phase="m1", config=config, rewards={}, diagnostics={})
        for index, task in enumerate(tasks):
            if task.task_id in pools.labels:
                continue
            torch.manual_seed(args.seed + index + 1)
            start = time.perf_counter()
            info = group_record(task, collect(task))
            info["seconds"] = round(time.perf_counter() - start, 3)
            rewards = info.pop("rewards")
            pools.observe(task.task_id, rewards)
            data["rewards"][task.task_id] = rewards
            data["diagnostics"][task.task_id] = info
            data["by_cwe"] = pools.summary()
            save_json(path, data)
            print(f"M1 probe {index+1}/{len(tasks)} {task.task_id} {rewards}", flush=True)
    torch.manual_seed(args.seed)
    print("M1_POOLS", json.dumps(pools.summary()), flush=True)
    return pools


def advantages(group):
    rewards = [ep.reward for ep in group]
    if classify(rewards) != "boundary":
        return None
    mean = sum(rewards) / len(group)
    advs = [r - mean for r in rewards]
    if any(abs(a) >= EPS and any(not t.truncated and t.gen_ids for t in ep.turn_rollouts)
           for ep, a in zip(group, advs)):
        return advs
    return None


def validate_tasks_and_tokenizer(
    tasks: List[RepairTask],
    model_path: str,
    profile: str,
    max_turns: int,
    max_ctx_len: int,
    enable_thinking: bool,
) -> Dict:
    """Offline preflight check: verify tasks have tests and tokenizer matches M0.5 NoThink template."""
    if not tasks:
        raise ValueError("Task file is empty.")
    missing_tests = [t.task_id for t in tasks if not t.unit_tests.strip()]
    if missing_tests:
        raise ValueError(f"Tasks missing unit_tests (first 5): {missing_tests[:5]}")

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    stop_ids = resolve_stop_token_ids(tokenizer)
    scanner = FastSastScanner(use_real_detectors=True)
    prompt_lens: List[int] = []
    for t in tasks:
        env = RepairEnv(t, profile=profile, scanner=scanner, max_turns=max_turns, track_backend_deltas=False)
        msgs = [
            {"role": "system", "content": SYSTEM_PROMPTS[profile]},
            {"role": "user", "content": env.initial_prompt()},
        ]
        ids = render_prompt_ids(tokenizer, msgs, enable_thinking=enable_thinking)
        prompt_lens.append(len(ids))
        if len(ids) >= max_ctx_len - 256:
            raise ValueError(f"Initial prompt too long for {t.task_id}: {len(ids)} >= {max_ctx_len - 256}")

    summary = {
        "tasks": len(tasks),
        "profile": profile,
        "enable_thinking": enable_thinking,
        "stop_token_ids": stop_ids,
        "min_init_prompt_tokens": min(prompt_lens),
        "max_init_prompt_tokens": max(prompt_lens),
    }
    print("CHECK_OK", json.dumps(summary))
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    default_tasks = str(DEFAULT_RL_TASKS if DEFAULT_RL_TASKS.is_file() else DEFAULT_SEED_TASKS)
    parser = argparse.ArgumentParser(
        description="M0.5-aligned Multi-Turn LoRA Dr. GRPO + DAPO + Step-Delta RL trainer."
    )
    parser.add_argument("--model", required=True, help="Local model path (M1-akvaQe or base Qwen3.5-4B)")
    parser.add_argument("--tasks", default=default_tasks, help="Training RepairTask JSONL")
    parser.add_argument("--out-dir", help="Output directory for checkpoints, metrics, and summary")
    parser.add_argument("--profile", choices=["m0.5", "route1"], default="m0.5")
    parser.add_argument("--reward-mode", choices=["additive", "gated"], default="gated")
    parser.add_argument("--func-fail-penalty", type=float, default=-0.5)
    parser.add_argument("--overdefense-penalty", type=float, default=-0.6)
    parser.add_argument("--no-submit-penalty", type=float, default=-0.2)
    parser.add_argument("--step-delta-weighting", action="store_true", help="Enable M3 out-of-group step-level delta weighting")
    parser.add_argument("--check-only", action="store_true", help="Offline task & tokenizer template check only (no GPU)")
    parser.add_argument("--smoke-test", action="store_true", help="3-step pre-RL smoke test with VRAM & timing projection")
    parser.add_argument("--toy-check", action="store_true", help="10-step sanity check on iter0_seed_tasks.jsonl")
    parser.add_argument("--merge-adapter", type=Path, help="Merge saved LoRA adapter into --out-dir and exit")
    parser.add_argument("--steps", type=int, default=60, help="Maximum sampling attempts")
    parser.add_argument("--tasks-per-step", type=int, default=4, help="Prompts sampled per optimization step")
    parser.add_argument("--group-size", type=int, default=4, help="Rollouts G per prompt (4-6 recommended)")
    parser.add_argument("--max-turns", type=int, default=5)
    parser.add_argument("--max-new-tokens", type=int, default=1536)
    parser.add_argument("--max-ctx-len", type=int, default=6144)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--thinking", dest="enable_thinking", action="store_true", default=False)
    parser.add_argument("--no-thinking", dest="enable_thinking", action="store_false")
    parser.add_argument("--lora-r", type=int, default=32)
    parser.add_argument("--lora-alpha", type=int, default=64)
    parser.add_argument("--lr", type=float, default=5e-6)
    parser.add_argument("--clip-low", type=float, default=0.2)
    parser.add_argument("--clip-high", type=float, default=0.28)
    parser.add_argument("--kl-coef", type=float, default=0.002)
    parser.add_argument("--save-every", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sampler", choices=["uniform", "pool", "pool-cwe"], default="uniform")
    parser.add_argument("--init-pools-only", action="store_true", help="Probe all training tasks with the frozen base")
    parser.add_argument("--pool-seed", type=Path, help="Shared m1_pools.json for paired runs")
    parser.add_argument("--rollout-batch-size", type=int, default=1, help="Concurrent generations per task")
    parser.add_argument("--target-updates", type=int, help="Stop after this many optimizer steps or --steps attempts")
    parser.add_argument("--max-groups", type=int, help="Total training group budget, excluding frozen M1 probes")
    parser.add_argument("--target-groups", type=int, default=2)
    parser.add_argument("--candidate-cap", type=int, default=16, help="Maximum pool draws per attempt")
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()

    if args.smoke_test:
        args.steps = 3
        args.tasks_per_step = 2
        args.group_size = 4
        if not (args.pool_seed or args.init_pools_only):
            args.max_new_tokens = min(args.max_new_tokens, 1024)
        args.save_every = 3
    elif args.toy_check:
        args.tasks = str(DEFAULT_SEED_TASKS)
        args.steps = 10
        args.tasks_per_step = 2
        args.group_size = 4
        args.save_every = 10

    if min(args.steps, args.save_every, args.tasks_per_step, args.rollout_batch_size,
           args.target_groups, args.candidate_cap) < 1 or args.group_size < 2:
        parser.error("Positive budgets and group-size >= 2 required")
    if args.max_groups is not None and args.max_groups < 1:
        parser.error("max-groups must be positive")
    if args.target_updates is not None and args.target_updates < 1:
        parser.error("target-updates must be positive")
    if args.pool_seed and (args.init_pools_only or args.sampler == "uniform"):
        parser.error("--pool-seed requires pool or pool-cwe training")
    if args.sampler != "uniform" and not (args.init_pools_only or args.pool_seed):
        parser.error("Run --init-pools-only first and supply --pool-seed")
    if args.check_only:
        tasks = load_tasks_jsonl(args.tasks)
        validate_tasks_and_tokenizer(
            tasks=tasks,
            model_path=args.model,
            profile=args.profile,
            max_turns=args.max_turns,
            max_ctx_len=args.max_ctx_len,
            enable_thinking=args.enable_thinking,
        )
        return

    if not args.out_dir:
        parser.error("--out-dir is required unless --check-only is set")

    out_dir = Path(args.out_dir)

    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Use one CUDA GPU with BF16 support")

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    if args.merge_adapter:
        if out_dir.exists():
            parser.error("Specify a new --out-dir for merged model output")
        base_model = Qwen3_5ForConditionalGeneration.from_pretrained(
            args.model,
            dtype=torch.bfloat16,
            local_files_only=True,
            use_kernels=False,
            device_map={"": 0},
        )
        merged = PeftModel.from_pretrained(base_model, str(args.merge_adapter)).merge_and_unload(safe_merge=True)
        save_merged_model(merged, tokenizer, args.model, out_dir)
        print(f"MERGED_OK -> {out_dir}")
        return

    tasks = load_tasks_jsonl(args.tasks)
    validate_tasks_and_tokenizer(
        tasks=tasks,
        model_path=args.model,
        profile=args.profile,
        max_turns=args.max_turns,
        max_ctx_len=args.max_ctx_len,
        enable_thinking=args.enable_thinking,
    )
    stop_token_ids = resolve_stop_token_ids(tokenizer)

    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)

    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "train_metrics.jsonl"
    if metrics_path.exists() or ((out_dir / "run_config.json").exists() and not args.init_pools_only):
        parser.error("Use a fresh training output directory")
    (out_dir / "run_config.json").write_text(
        json.dumps(vars(args), default=str, indent=2) + "\n",
        encoding="utf-8",
    )

    print(
        f"Loaded {len(tasks)} RL tasks from {args.tasks} | profile={args.profile} | "
        f"mode={args.reward_mode} | step_delta={args.step_delta_weighting} | "
        f"thinking={args.enable_thinking} | func_fail={args.func_fail_penalty} | "
        f"overdef={args.overdefense_penalty}",
        flush=True,
    )

    t_load0 = time.perf_counter()
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        local_files_only=True,
        use_kernels=False,
        device_map={"": 0},
    )
    targets = find_qwen35_decoder_targets(model)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=targets,
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()
    load_sec = time.perf_counter() - t_load0

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=0.01)
    scanner = FastSastScanner(use_real_detectors=True)
    sandbox = LightweightSandbox(timeout_sec=3.0)

    def collect(task):
        return collect_group(model, tokenizer, task, scanner, sandbox, args, stop_token_ids)

    pools = None
    if args.init_pools_only or args.pool_seed:
        if any(t.security_tests or t.metadata.get("split", "train") != "train" for t in tasks):
            parser.error("Pool sampling requires training tasks without held-out security tests")
        pools = initialize_pools(args, tasks, collect, out_dir)
        if args.init_pools_only:
            return

    update_step = sampled_groups = last_saved = 0
    step_rows: List[Dict] = []
    global_peak_alloc_gib = 0.0
    global_peak_reserved_gib = 0.0
    run_t0 = time.perf_counter()

    for step in range(1, args.steps + 1):
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        batch_tasks = []
        if pools:
            limit = min(args.candidate_cap, len(tasks))
        else:
            limit = args.tasks_per_step
            baseline = rng.sample(tasks, limit) if len(tasks) >= limit else rng.choices(tasks, k=limit)

        if args.max_groups is not None:
            limit = min(limit, args.max_groups - sampled_groups)

        valid_groups: List[Tuple[List[EpisodeRollout], List[float]]] = []
        all_rewards: List[float] = []
        all_turns: List[int] = []
        anti_hack_fails = 0
        submitted_cnt = 0
        func_pass_cnt = 0
        overdef_cnt = 0
        canon_turns_sum = 0
        parse_err_sum = 0
        total_turn_sum = 0

        # 1) Multi-turn Rollout Phase
        t_roll0 = time.perf_counter()
        used = set()
        for i in range(limit):
            task = pools.pick(rng, used, args.sampler == "pool-cwe") if pools else baseline[i]
            batch_tasks.append(task)
            used.add(task.task_id)
            group_start = time.perf_counter()
            group = collect(task)
            for ep in group:
                all_rewards.append(ep.reward)
                all_turns.append(len(ep.turns))
                total_turn_sum += len(ep.turns)
                canon_turns_sum += ep.canonical_json_turns
                parse_err_sum += ep.parse_errors
                if ep.submitted:
                    submitted_cnt += 1
                if ep.func_passed:
                    func_pass_cnt += 1
                if ep.is_overdefense:
                    overdef_cnt += 1
                if not ep.anti_hack_passed:
                    anti_hack_fails += 1

            info = group_record(task, group)
            info["seconds"] = round(time.perf_counter() - group_start, 3)
            advs = advantages(group)
            info.update(attempt_step=step, policy_update=update_step, trainable=advs is not None)
            if pools:
                info["before"] = pools.labels[task.task_id]
                pools.observe(task.task_id, info["rewards"])
                info["after"] = pools.labels[task.task_id]
            with (out_dir / "groups.jsonl").open("a") as f:
                f.write(json.dumps(info) + "\n")
            if advs is not None:
                valid_groups.append((group, advs))
            if pools and len(valid_groups) >= args.target_groups:
                break
        sampled_groups += len(batch_tasks)
        prepare_logprobs(model, valid_groups)
        rollout_sec = time.perf_counter() - t_roll0

        # 2) Policy Update Phase (Per-Turn Exact Dr. GRPO + DAPO Clip-Higher + Step-Delta Weighting)
        t_upd0 = time.perf_counter()
        model.config.use_cache = False
        model.train()
        optimizer.zero_grad(set_to_none=True)

        total_loss_val = 0.0
        total_kl_val = 0.0
        total_active_tokens = 0
        grad_norm_val = 0.0

        batch_active_tokens = 0
        for group, advs_g in valid_groups:
            for ep, adv in zip(group, advs_g):
                if abs(adv) < 1e-6:
                    continue
                for tr in ep.turn_rollouts:
                    if not tr.truncated:
                        batch_active_tokens += len(tr.gen_ids)

        did_update = False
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
                        loss_item = float(turn_loss.detach().item())
                        if not math.isfinite(loss_item):
                            raise RuntimeError(f"Non-finite loss at step {step}: {loss_item}")
                        turn_loss.backward()

                        total_loss_val += loss_item
                        total_kl_val += float(kl_per_tok.detach().sum().item())
                        total_active_tokens += len(tr.gen_ids)
                        del new_lp, old_lp, ref_lp, ratio, clipped, pg_obj, log_r_ref, kl_per_tok, turn_loss

            grad_norm_val = float(torch.nn.utils.clip_grad_norm_(trainable_params, 1.0))
            if not math.isfinite(grad_norm_val):
                raise RuntimeError(f"Non-finite grad_norm at step {step}: {grad_norm_val}")
            optimizer.step()
            update_step += 1
            did_update = True
            optimizer.zero_grad(set_to_none=True)

        update_sec = time.perf_counter() - t_upd0
        step_sec = time.perf_counter() - t0
        peak_alloc_gib = torch.cuda.max_memory_allocated() / (1024 ** 3)
        peak_reserved_gib = torch.cuda.max_memory_reserved() / (1024 ** 3)
        global_peak_alloc_gib = max(global_peak_alloc_gib, peak_alloc_gib)
        global_peak_reserved_gib = max(global_peak_reserved_gib, peak_reserved_gib)

        n_rollouts = max(1, len(all_rewards))
        row = {
            "step": step, "attempt_step": step, "update_step": update_step,
            "did_update": did_update, "sampled_groups": sampled_groups,
            "candidate_groups": len(batch_tasks), "valid_groups": len(valid_groups),
            "skip_reason": None if did_update else "no_trainable_group",
            "pools_by_cwe": pools.summary() if pools else None,
            "reward_mean": round(sum(all_rewards) / n_rollouts, 4),
            "valid_group_ratio": round(len(valid_groups) / max(1, len(batch_tasks)), 3),
            "submit_rate": round(submitted_cnt / n_rollouts, 3),
            "func_pass_rate": round(func_pass_cnt / n_rollouts, 3),
            "overdefense_rate": round(overdef_cnt / n_rollouts, 3),
            "canonical_json_rate": round(canon_turns_sum / max(1, total_turn_sum), 3),
            "parse_errors": parse_err_sum,
            "avg_turns": round(sum(all_turns) / n_rollouts, 2),
            "anti_hack_fails": anti_hack_fails,
            "loss": round(total_loss_val, 5),
            "grad_norm": round(grad_norm_val, 4),
            "kl": round(total_kl_val / max(1, total_active_tokens), 5),
            "active_tokens": total_active_tokens,
            "rollout_sec": round(rollout_sec, 1),
            "update_sec": round(update_sec, 1),
            "step_sec": round(step_sec, 1),
            "peak_alloc_gib": round(peak_alloc_gib, 2),
            "peak_reserved_gib": round(peak_reserved_gib, 2),
        }
        step_rows.append(row)
        with metrics_path.open("a", encoding="utf-8") as mf:
            mf.write(json.dumps(row) + "\n")
        print(
            f"[Attempt {step:03d}/{args.steps} Update {update_step}] R={row['reward_mean']:+.3f} | "
            f"func={row['func_pass_rate']:.2f} | overdef={row['overdefense_rate']:.2f} | "
            f"sub={row['submit_rate']:.2f} | json={row['canonical_json_rate']:.2f} | "
            f"vgrp={row['valid_group_ratio']:.2f} | kl={row['kl']:.4f} | "
            f"vram={row['peak_alloc_gib']:.1f}/{row['peak_reserved_gib']:.1f}G | "
            f"t={row['rollout_sec']}+{row['update_sec']}s",
            flush=True,
        )

        reached = args.target_updates is not None and update_step >= args.target_updates
        exhausted = args.max_groups is not None and sampled_groups >= args.max_groups
        final = reached or exhausted or step == args.steps
        by_update = pools is not None or args.target_updates is not None
        count = update_step if by_update else step
        if count > last_saved and (count % args.save_every == 0 or final):
            prefix = "lora_update" if by_update else "lora_step"
            ckpt = out_dir / f"{prefix}_{count:03d}"
            model.save_pretrained(ckpt)
            tokenizer.save_pretrained(ckpt)
            last_saved = count
            print(f"  Saved LoRA checkpoint -> {ckpt}", flush=True)
        if final:
            break

    total_wall_sec = time.perf_counter() - run_t0
    avg_step_sec = sum(r["step_sec"] for r in step_rows) / max(1, len(step_rows))
    avg_rollout_sec = sum(r["rollout_sec"] for r in step_rows) / max(1, len(step_rows))
    avg_update_sec = sum(r["update_sec"] for r in step_rows) / max(1, len(step_rows))
    rollouts_per_step = sampled_groups * args.group_size / len(step_rows)
    sec_per_rollout = avg_step_sec / max(1, rollouts_per_step)

    run_summary = {
        "mode": "smoke_test" if args.smoke_test else ("toy_check" if args.toy_check else "train"),
        "profile": args.profile,
        "reward_mode": args.reward_mode,
        "step_delta_weighting": args.step_delta_weighting,
        "steps_completed": len(step_rows),
        "updates": update_step, "sampled_groups": sampled_groups,
        "valid_groups": sum(r["valid_groups"] for r in step_rows),
        "active_tokens": sum(r["active_tokens"] for r in step_rows),
        "stop_reason": "target_updates" if reached else ("group_limit" if exhausted else "attempt_limit"),
        "sampler": args.sampler,
        "updates_per_hour": 3600 * update_step / total_wall_sec,
        "rollouts_per_step": rollouts_per_step,
        "model_load_sec": round(load_sec, 1),
        "total_wall_sec": round(total_wall_sec, 1),
        "avg_rollout_sec": round(avg_rollout_sec, 1),
        "avg_update_sec": round(avg_update_sec, 1),
        "avg_step_sec": round(avg_step_sec, 1),
        "sec_per_rollout": round(sec_per_rollout, 2),
        "global_peak_alloc_gib": round(global_peak_alloc_gib, 2),
        "global_peak_reserved_gib": round(global_peak_reserved_gib, 2),
        "projected_full_run_hours": {
            "60steps_4x4_960rollouts": round((sec_per_rollout * 960) / 3600.0, 2),
            "80steps_4x4_1280rollouts": round((sec_per_rollout * 1280) / 3600.0, 2),
            "60steps_4x6_1440rollouts": round((sec_per_rollout * 1440) / 3600.0, 2),
        },
    }
    (out_dir / "run_summary.json").write_text(json.dumps(run_summary, indent=2) + "\n", encoding="utf-8")
    print("RUN_SUMMARY", json.dumps(run_summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
