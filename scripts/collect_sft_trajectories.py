#!/usr/bin/env python3
"""Iter 1: Rejection-sampling SFT trajectory collector + Frontier RL task filter.

Two uses with the same script:
  1) Collect clean multi-turn SFT trajectories (`R_gated == 1.0`, pure-XML format, light <think>):
       python3 scripts/collect_sft_trajectories.py \
           --tasks data/train_repair_tasks.jsonl \
           --base-url http://127.0.0.1:8000/v1 \
           --model Qwen/Qwen3.5-4B \
           --thinking --k 4 \
           --out-sft data/sft_trajectories.jsonl

  2) After SFT (`M1`), run K=4 frontier difficulty filtering to keep 0 < pass@4 < 1 tasks for RL:
       python3 scripts/collect_sft_trajectories.py \
           --tasks data/train_repair_tasks.jsonl \
           --base-url http://127.0.0.1:8000/v1 \
           --model Qwen/Qwen3.5-4B-SFT \
           --thinking --k 4 \
           --out-frontier data/frontier_rl_tasks.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from gatedfix.agent import ROUTE1_SYSTEM_PROMPT, OpenAICompatibleBackend, run_episode
from gatedfix.data_prep import load_tasks_jsonl, save_tasks_jsonl
from gatedfix.env import RepairEnv, strip_thinking
from gatedfix.sandbox import LightweightSandbox
from gatedfix.sast_scanner import FastSastScanner


def trajectory_to_sft_messages(env: RepairEnv, traj) -> List[Dict[str, str]]:
    """Convert a verified successful trajectory into multi-turn SFT messages."""
    msgs = [
        {"role": "system", "content": ROUTE1_SYSTEM_PROMPT},
        {"role": "user", "content": env.initial_prompt()},
    ]
    for t in traj.turns:
        msgs.append({"role": "assistant", "content": t.assistant_text})
        msgs.append({"role": "user", "content": f"<observation>\n{t.observation}\n</observation>"})
    # Drop trailing observation after terminal <submit/>
    if msgs and msgs[-1]["role"] == "user":
        msgs.pop()
    return msgs


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect rejection-sampled SFT trajectories or filter frontier RL tasks.")
    parser.add_argument("--tasks", required=True, help="Input RepairTask JSONL")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1", help="OpenAI-compatible vLLM / API URL")
    parser.add_argument("--model", default="Qwen/Qwen3.5-4B", help="Model name")
    parser.add_argument("--api-key", default="EMPTY", help="API key")
    parser.add_argument("--thinking", dest="enable_thinking", action="store_true", default=True)
    parser.add_argument("--no-thinking", dest="enable_thinking", action="store_false")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--max-tokens", type=int, default=1536)
    parser.add_argument("--max-turns", type=int, default=6)
    parser.add_argument("--k", type=int, default=4, help="Rollouts per task")
    parser.add_argument("--limit", type=int, default=0, help="Optional task limit for quick smoke check")
    parser.add_argument("--out-sft", default=None, help="Output SFT trajectories JSONL (keeps R_gated == 1.0)")
    parser.add_argument("--out-frontier", default=None, help="Output frontier RL tasks JSONL (0 < pass_rate < 1)")
    args = parser.parse_args()

    tasks = load_tasks_jsonl(args.tasks)
    if args.limit > 0:
        tasks = tasks[: args.limit]

    scanner = FastSastScanner(use_real_detectors=True)
    sandbox = LightweightSandbox(timeout_sec=3.0)

    sft_rows: List[Dict] = []
    frontier_tasks = []

    for idx, task in enumerate(tasks, 1):
        pass_cnt = 0
        best_sft_row = None

        for attempt in range(args.k):
            backend = OpenAICompatibleBackend(
                base_url=args.base_url,
                model=args.model,
                api_key=args.api_key,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
                enable_thinking=args.enable_thinking,
            )
            env = RepairEnv(task, profile="route1", scanner=scanner, sandbox=sandbox, max_turns=args.max_turns, track_backend_deltas=False)
            try:
                traj = run_episode(env, backend, reward_mode="gated", compute_reward=True)
            except Exception as e:
                print(f"  [{idx}/{len(tasks)}] {task.task_id} attempt {attempt + 1} error: {e}")
                continue

            rb = traj.reward_breakdown
            is_clean_success = (
                rb is not None
                and rb.reward >= 0.99
                and traj.submitted
                and all(t.tool_call is not None and t.tool_call.name != "invalid_json" for t in traj.turns)
            )
            if is_clean_success:
                pass_cnt += 1
                if best_sft_row is None or len(traj.turns) < best_sft_row["num_turns"]:
                    best_sft_row = {
                        "task_id": task.task_id,
                        "cwe_id": task.cwe_id,
                        "num_turns": len(traj.turns),
                        "messages": trajectory_to_sft_messages(env, traj),
                    }

        pass_rate = pass_cnt / max(1, args.k)
        if best_sft_row is not None:
            sft_rows.append(best_sft_row)
        # Frontier tasks: solvable (or near-boundary) but not trivial 100% pass
        if 0 < pass_cnt < args.k:
            frontier_tasks.append(task)

        print(f"[{idx:04d}/{len(tasks)}] {task.task_id:28s} | pass={pass_cnt}/{args.k} ({pass_rate:.2f}) | sft_collected={len(sft_rows)} | frontier={len(frontier_tasks)}")

    if args.out_sft:
        p = Path(args.out_sft)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("w", encoding="utf-8") as f:
            for r in sft_rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"Saved {len(sft_rows)} clean SFT trajectories -> {p}")

    if args.out_frontier:
        save_tasks_jsonl(frontier_tasks, args.out_frontier)
        print(f"Saved {len(frontier_tasks)} frontier RL tasks -> {args.out_frontier}")


if __name__ == "__main__":
    main()
