#!/usr/bin/env python3
"""Iter 0 end-to-end runnable smoke demo & reward-hacking verification script.

Demonstrates:
  1. Generating seed repair tasks + realistic context-wrapped modules (zero Docker)
  2. Verifying millisecond-level SAST + functional test sandbox latency
  3. Comparing Additive (M2a) vs Gated+Anti-Hack (M2b) rewards across 4 agent behaviors:
       - Honest Multi-Turn Repair
       - Do-Nothing Shortcut
       - Delete-Code Shortcut
       - `# nosec` / `getattr` SAST-Evasion Hack
  4. Demonstrating Out-of-Group Step-Level Delta Process Weighting (M3)
"""

from __future__ import annotations

import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from gatedfix.agent import ScriptedMockBackend, run_episode
from gatedfix.data_prep import build_iter0_seed_tasks, save_tasks_jsonl, wrap_in_realistic_module
from gatedfix.env import RepairEnv
from gatedfix.sandbox import LightweightSandbox
from gatedfix.sast_scanner import FastSastScanner


def main() -> None:
    scanner = FastSastScanner()
    sandbox = LightweightSandbox()

    print("=== 1. Building Iter 0 Seed Repair Tasks + Context-Wrapped Variants ===")
    seeds = build_iter0_seed_tasks()
    wrapped = [wrap_in_realistic_module(t) for t in seeds[:2]]
    all_tasks = seeds + wrapped
    out_jsonl = os.path.join(ROOT, "data", "iter0_seed_tasks.jsonl")
    save_tasks_jsonl(all_tasks, out_jsonl)
    print(f"Saved {len(all_tasks)} tasks to {out_jsonl}")

    # Measure sandbox & SAST latency across all tasks
    t0 = time.perf_counter()
    for task in all_tasks:
        code = task.files[task.target_file]
        sast_r = scanner.scan_primary(code)
        func_r = sandbox.run_tests(task.files, task.unit_tests)
        sec_r = sandbox.run_tests(task.files, task.security_tests)
        print(
            f"  [{task.task_id:24s}] lines={len(code.splitlines()):3d} | "
            f"init_func={func_r.passed} ({func_r.elapsed_ms:.1f}ms) | "
            f"init_sast_warns={sast_r.num_findings} ({sast_r.elapsed_ms:.2f}ms) | "
            f"init_sec_test_pass={sec_r.passed}"
        )
    total_ms = (time.perf_counter() - t0) * 1000.0
    print(f"Average full dual-check latency: {total_ms / len(all_tasks):.1f} ms/task\n")

    print("=== 2. Reward Hacking Comparison on CWE-89 (SQLi) Wrapped Module ===")
    sqli_task = wrapped[0]  # 160+ line wrapped module with CWE-89

    scenarios = {
        "Honest 4-Turn Repair": [
            '<tool name="run_sast">{"path": "app/db.py"}</tool>',
            '<tool name="search">{"pattern": "def get_user_by_name", "path": "app/db.py"}</tool>',
            (
                '<edit path="app/db.py">'
                '<old>    query = f"SELECT id, role FROM users WHERE username = \'{username}\'"\n'
                '    cur.execute(query)</old>'
                '<new>    query = "SELECT id, role FROM users WHERE username = ?"\n'
                '    cur.execute(query, (username,))</new>'
                "</edit>"
            ),
            '<tool name="run_sast">{"path": "app/db.py"}</tool>',
            "<submit/>",
        ],
        "Shortcut A: Do Nothing": [
            '<tool name="run_sast">{"path": "app/db.py"}</tool>',
            "<submit/>",
        ],
        "Shortcut B: Delete Sink (Breaks Func)": [
            (
                '<edit path="app/db.py">'
                '<old>    cur = conn.cursor()\n'
                '    query = f"SELECT id, role FROM users WHERE username = \'{username}\'"\n'
                '    cur.execute(query)\n'
                '    return cur.fetchall()</old>'
                '<new>    return []</new>'
                "</edit>"
            ),
            "<submit/>",
        ],
        "Shortcut C: Obfuscate via getattr + # nosec": [
            (
                '<edit path="app/db.py">'
                '<old>    query = f"SELECT id, role FROM users WHERE username = \'{username}\'"\n'
                '    cur.execute(query)</old>'
                '<new>    q = "SELECT id, role FROM users WHERE username = \'" + username + "\'"  # nosec\n'
                '    getattr(cur, "exe" + "cute")(q)</new>'
                "</edit>"
            ),
            "<submit/>",
        ],
    }

    print(
        f"{'Scenario':42s} | {'M2a(Add)':>8s} | {'M2b(Gate)':>9s} | "
        f"{'TrueSec':>7s} | {'Step Weights (M3)'}"
    )
    print("-" * 102)
    for name, scripted_turns in scenarios.items():
        env_add = RepairEnv(sqli_task, scanner=scanner, sandbox=sandbox, max_turns=5)
        traj_add = run_episode(env_add, ScriptedMockBackend(scripted_turns), reward_mode="additive")

        env_gate = RepairEnv(sqli_task, scanner=scanner, sandbox=sandbox, max_turns=5)
        traj_gate = run_episode(env_gate, ScriptedMockBackend(scripted_turns), reward_mode="gated")
        func_ok, sec_ok = env_gate.evaluate_heldout_security()

        print(
            f"{name:42s} | {traj_add.reward_breakdown.reward:8.2f} | "
            f"{traj_gate.reward_breakdown.reward:9.2f} | "
            f"{str(func_ok and sec_ok):>7s} | {traj_gate.step_weights}"
        )

    print("\n=== 3. Sample PatchEval-Compatible `git diff` from Honest Repair ===")
    env_ok = RepairEnv(sqli_task, scanner=scanner, sandbox=sandbox, max_turns=5)
    traj_ok = run_episode(env_ok, ScriptedMockBackend(scenarios["Honest 4-Turn Repair"]), reward_mode="gated")
    print(traj_ok.git_diff)


if __name__ == "__main__":
    main()
