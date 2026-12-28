#!/usr/bin/env python3
"""Evaluate Qwen3.5-4B (zero-shot baseline M0) on PatchEval-Verified Python (70 CVEs, S-Loc).

Supports two modes:
  1. Full Repo Mode (official PatchEval evaluation):
       --repos-dir /root/autodl-tmp/patcheval_py_repos
     Loads real repository files extracted from PatchEval Docker containers, runs our unified
     5-tool agent (`view`, `search`, `run_sast`, `edit`, `submit`), and writes official
     PatchEval `patches.jsonl` (`{"cve": ..., "fix_patch": "diff --git ..."}`).
  2. Snippet-Only Quick Smoke Mode (no Docker extraction needed yet):
       --snippet-only
     Builds a virtual workspace directly from `vul_func` snippets in `patcheval_verified_python.json`
     to benchmark Qwen3.5-4B format compliance, syntax validity, SAST fix rate, and latency in ~5 min.

Example (on AutoDL with vLLM serving Qwen/Qwen3.5-4B on port 8000):
  python3 scripts/eval_qwen35_patcheval.py \
      --dataset datasets/PatchEval_py/patcheval_verified_python.json \
      --repos-dir /root/autodl-tmp/patcheval_py_repos \
      --base-url http://127.0.0.1:8000/v1 \
      --model Qwen/Qwen3.5-4B \
      --no-thinking \
      --max-turns 8 \
      --out-dir outputs/qwen35_4b_nothink
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import textwrap
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from gatedfix.agent import OpenAICompatibleBackend, ScriptedMockBackend, run_episode
from gatedfix.env import RepairEnv
from gatedfix.sandbox import check_syntax
from gatedfix.sast_scanner import FastSastScanner
from gatedfix.schemas import RepairTask


def _load_repo_files(repo_dir: Path, priority_files: List[str], max_py_files: int = 120, max_file_bytes: int = 300_000) -> Dict[str, str]:
    """Load target vulnerable files + nearby Python files from an extracted PatchEval repo."""
    files: Dict[str, str] = {}
    # Always load vulnerable target files first
    for rel in priority_files:
        p = repo_dir / rel
        if p.is_file() and p.stat().st_size <= max_file_bytes * 2:
            files[rel] = p.read_text(encoding="utf-8", errors="ignore")

    # Load sibling/nearby .py files (skip tests/poc/hidden dirs to prevent leakage & bloat)
    if repo_dir.is_dir():
        for p in sorted(repo_dir.rglob("*.py")):
            if len(files) >= max_py_files:
                break
            rel = str(p.relative_to(repo_dir))
            low = rel.lower()
            if rel in files:
                continue
            if any(bad in low for bad in ("/.git/", "fix-run.sh", "fix.patch", "poc", "exploit")):
                continue
            try:
                if p.stat().st_size <= max_file_bytes:
                    files[rel] = p.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
    return files


def build_patcheval_task(
    rec: Dict,
    repos_dir: Optional[Path] = None,
    snippet_only: bool = False,
) -> Optional[RepairTask]:
    """Convert one PatchEval-Verified Python record into our unified RepairTask (S-Loc).

    STRICT ANTI-LEAKAGE: Never reads `fix_func` or `patch_url`.
    """
    cve_id = str(rec["cve_id"])
    desc = str(rec.get("cve_description", "")).strip()
    cwe_info = rec.get("cwe_info", {})
    if isinstance(cwe_info, dict) and cwe_info:
        cwe_ids = ", ".join(sorted(cwe_info.keys()))
        cwe_names = "; ".join(
            f"{cid}: {meta.get('name', '')}"
            for cid, meta in cwe_info.items()
            if isinstance(meta, dict)
        )
    else:
        cwe_ids = "UNKNOWN"
        cwe_names = "UNKNOWN"

    vul_funcs = rec.get("vul_func", [])
    if not vul_funcs:
        return None

    loc_lines: List[str] = []
    priority_files: List[str] = []
    snippet_files: Dict[str, List[str]] = {}
    for vf in vul_funcs:
        fpath = str(vf.get("file_path", "")).lstrip("/")
        sline = vf.get("start_line", "?")
        eline = vf.get("end_line", "?")
        snippet = str(vf.get("snippet", ""))
        if fpath:
            if fpath not in priority_files:
                priority_files.append(fpath)
            loc_lines.append(f"- {fpath} (lines {sline}-{eline})")
            snippet_files.setdefault(fpath, []).append(snippet)

    if not priority_files:
        return None

    target_file = priority_files[0]
    target_loc_str = "\n".join(loc_lines)

    if snippet_only or repos_dir is None:
        files = {
            fp: "\n\n".join(textwrap.dedent(s) for s in snips) + "\n"
            for fp, snips in snippet_files.items()
        }
        loc_lines = [
            f"- {fp} (lines 1-{len(content.splitlines())})"
            for fp, content in files.items()
        ]
        target_loc_str = "\n".join(loc_lines)
        target_func_str = f"lines 1-{len(files[target_file].splitlines())}"
    else:
        repo_path = repos_dir / cve_id
        if not repo_path.is_dir():
            # Try lowercase folder name fallback
            repo_path = repos_dir / cve_id.lower()
        if not repo_path.is_dir():
            return None
        files = _load_repo_files(repo_path, priority_files)
        if target_file not in files:
            return None
        target_func_str = f"lines {vul_funcs[0].get('start_line', '?')}-{vul_funcs[0].get('end_line', '?')}"

    full_desc = (
        f"{desc}\n"
        f"CWE Details: {cwe_names}\n"
        f"Vulnerable Location(s) [S-Loc]:\n{target_loc_str}"
    )
    return RepairTask(
        task_id=cve_id,
        source="patcheval_verified_py",
        cwe_id=cwe_ids,
        description=full_desc,
        target_file=target_file,
        target_func=target_func_str,
        files=files,
        unit_tests="",  # Never exposed in PatchEval inference
        security_tests="",
        metadata={
            "repo": rec.get("repo", ""),
            "image_url": rec.get("image_url", ""),
            "num_vul_files": len(priority_files),
            "mode": "snippet_only" if (snippet_only or repos_dir is None) else "full_repo",
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Qwen3.5-4B zero-shot baseline on PatchEval-Verified Python.")
    parser.add_argument("--profile", choices=("m0", "m0.5", "route1"), default="m0.5")
    parser.add_argument("--dataset", default=str(ROOT / "datasets/PatchEval_py/patcheval_verified_python.json"), help="Path to patcheval_verified_python.json")
    parser.add_argument("--repos-dir", default=None, help="Directory of extracted PatchEval Python repos (full repo mode)")
    parser.add_argument("--snippet-only", action="store_true", help="Run quick smoke eval on vul_func snippets (no Docker needed)")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1", help="vLLM OpenAI-compatible base URL")
    parser.add_argument("--model", default="Qwen/Qwen3.5-4B", help="Served model name in vLLM")
    parser.add_argument("--api-key", default="EMPTY", help="API key (EMPTY for local vLLM)")
    parser.add_argument("--thinking", dest="enable_thinking", action="store_true", default=False, help="Enable Qwen3.5 thinking mode")
    parser.add_argument("--no-thinking", dest="enable_thinking", action="store_false", help="Disable Qwen3.5 thinking mode (default)")
    parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (0.0 for greedy Pass@1)")
    parser.add_argument("--max-tokens", type=int, default=1536, help="Max tokens per assistant turn (use 3072+ if --thinking)")
    parser.add_argument("--max-turns", type=int, default=8, help="Max agent turns per CVE")
    parser.add_argument("--limit", type=int, default=0, help="Limit number of CVEs for quick smoke test (0 = all 70)")
    parser.add_argument("--resume", action="store_true", help="Skip CVEs already present in patches.jsonl")
    parser.add_argument("--mock", action="store_true", help="Run offline mock test without vLLM server")
    parser.add_argument("--out-dir", required=True, help="Directory to write patches.jsonl, trajectories.jsonl, eval_summary.json")
    args = parser.parse_args()

    if args.max_turns < 1 or args.max_tokens < 1 or args.limit < 0:
        parser.error("Invalid budget")
    if args.snippet_only == bool(args.repos_dir):
        parser.error("Choose --snippet-only or --repos-dir")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    patches_path = out_dir / "patches.jsonl"
    traj_path = out_dir / "trajectories.jsonl"
    summary_path = out_dir / "eval_summary.json"

    records = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
    if args.limit > 0:
        records = records[: args.limit]

    config_path = out_dir / "run_config.json"
    config = {k: v for k, v in vars(args).items()
              if k not in ("api_key", "base_url", "resume", "out_dir", "limit")}
    if any(p.exists() for p in (config_path, patches_path, traj_path, summary_path)):
        if not args.resume or not config_path.exists() or json.loads(config_path.read_text()) != config:
            parser.error("Output exists or configuration differs. Use a new directory or resume the same run.")
    config_path.write_text(json.dumps(config, indent=2))
    done_cves = set()
    if args.resume and traj_path.exists():
        done_cves = {json.loads(line)["cve"] for line in traj_path.read_text().splitlines()}
        if not done_cves.issubset({str(r["cve_id"]) for r in records}):
            parser.error("Existing results exceed the requested task set")
        if not patches_path.exists() or done_cves != {json.loads(line)["cve"] for line in patches_path.read_text().splitlines()}:
            parser.error("Patch and trajectory files disagree. Use a new directory.")
    elif args.resume and patches_path.exists() and patches_path.stat().st_size:
        parser.error("Missing trajectories. Use a new directory.")

    scanner = FastSastScanner()
    repos_dir = Path(args.repos_dir) if args.repos_dir else None

    skipped = 0
    errors = 0
    previous_time = json.loads(summary_path.read_text())["total_wall_sec"] if summary_path.exists() else 0
    t_start = time.perf_counter()
    mode_flag = "a" if args.resume else "w"
    with patches_path.open(mode_flag, encoding="utf-8") as pf, traj_path.open(mode_flag, encoding="utf-8") as tf:
        for idx, rec in enumerate(records, 1):
            cve_id = str(rec["cve_id"])
            if cve_id in done_cves:
                continue

            task = build_patcheval_task(rec, repos_dir=repos_dir, snippet_only=args.snippet_only)
            if task is None:
                skipped += 1
                print(f"[{idx:02d}/{len(records)}] {cve_id}: SKIP (repo dir or target_file missing)")
                continue

            env = RepairEnv(task, scanner=scanner, max_turns=args.max_turns,
                            track_backend_deltas=False, profile=args.profile)
            init_code = task.files[task.target_file]
            init_sast = scanner.scan_primary(init_code, target_cwe=env.target_cwe)
            is_sast_detectable = (not init_sast.clean) and all(f.rule_id != "SYNTAX_ERROR" for f in init_sast.findings)
            if args.mock:
                if args.profile == "m0.5":
                    actions = [
                        json.dumps(dict(name="view", path=task.target_file, start=1, end=40)),
                        json.dumps(dict(name="run_sast", path=task.target_file)),
                        '{"name":"submit"}',
                    ]
                elif args.profile == "route1":
                    actions = [
                        f'<view path="{task.target_file}" start="1" end="40"/>',
                        f'<run_sast path="{task.target_file}"/>',
                        "<submit/>",
                    ]
                else:
                    actions = [
                        f'<tool name="view">{{"path": "{task.target_file}", "start": 1, "end": 40}}</tool>',
                        f'<tool name="run_sast">{{"path": "{task.target_file}"}}</tool>',
                        "<submit/>",
                    ]
                backend = ScriptedMockBackend(actions)
            else:
                backend = OpenAICompatibleBackend(
                    base_url=args.base_url,
                    model=args.model,
                    api_key=args.api_key,
                    temperature=args.temperature,
                    max_tokens=args.max_tokens,
                    enable_thinking=args.enable_thinking,
                )

            ep_t0 = time.perf_counter()
            try:
                traj = run_episode(env, backend, compute_reward=False)
            except Exception as e:
                errors += 1
                err_msg = str(e)
                print(f"[{idx:02d}/{len(records)}] {cve_id}: ERROR ({err_msg})")
                continue

            ep_sec = time.perf_counter() - ep_t0
            diff = traj.git_diff
            final_code = traj.final_files[task.target_file]
            syn_ok, _ = check_syntax(final_code)
            final_sast = scanner.scan_primary(final_code, target_cwe=env.target_cwe)

            valid = bool(traj.submitted and diff.strip() and syn_ok and all(
                check_syntax(code)[0] for path, code in traj.final_files.items() if task.files[path] != code
            ))

            # Official PatchEval JSONL entry
            pf.write(json.dumps({"cve": cve_id, "fix_patch": diff if valid or args.profile == "m0" else ""}, ensure_ascii=False) + "\n")
            pf.flush()

            # Detailed diagnostic trajectory log
            tf.write(
                json.dumps(
                    {
                        "cve": cve_id,
                        "cwe_id": task.cwe_id,
                        "sast_detectable_init": is_sast_detectable,
                        "init_sast_warnings": init_sast.num_findings,
                        "final_sast_warnings": final_sast.num_findings,
                        "submitted": traj.submitted,
                        "non_empty_diff": bool(diff.strip()),
                        "syntax_valid": syn_ok,
                        "valid_submission": valid,
                        "num_turns": len(traj.turns),
                        "elapsed_sec": round(ep_sec, 2),
                        "turns": [
                            {
                                "turn": t.turn_idx,
                                "tool": t.tool_call.name if t.tool_call else None,
                                "format": t.tool_call.format if t.tool_call else None,
                                "noop_or_repeat": t.is_noop_or_repeat,
                                "assistant": t.assistant_text,
                                "observation": t.observation,
                            }
                            for t in traj.turns
                        ],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            tf.flush()

            print(
                f"[{idx:02d}/{len(records)}] {cve_id:15s} | turns={len(traj.turns)} | "
                f"diff={len(diff.splitlines()):3d}L | syn={str(syn_ok):5s} | "
                f"sast={init_sast.num_findings}->{final_sast.num_findings} | {ep_sec:.1f}s"
            )

    rows = [json.loads(line) for line in traj_path.read_text().splitlines()]
    turns = [turn for row in rows for turn in row["turns"]]
    detected = [row for row in rows if row["sast_detectable_init"]]
    stats = {
        **config, "mode": "snippet_only" if args.snippet_only else "full_repo",
        "total_attempted": len(rows) + errors, "errors": errors, "skipped_missing_repo": skipped,
        "submitted": sum(r["submitted"] for r in rows),
        "non_empty_diff": sum(r["non_empty_diff"] for r in rows),
        "valid_submissions": sum(r["valid_submission"] for r in rows),
        "syntax_valid_after_edit": sum(r["syntax_valid"] and r["non_empty_diff"] for r in rows),
        "sast_detectable_init": len(detected), "sast_blind_init": len(rows) - len(detected),
        "sast_detectable_cleared": sum(r["final_sast_warnings"] == 0 for r in detected),
        "total_turns": len(turns), "total_wall_sec": round(previous_time + time.perf_counter() - t_start, 2),
        "parse_errors": sum(t["tool"] not in ("view","search","run_sast","edit","submit") for t in turns),
        "recovered_calls": sum(t["format"] == "recovered" for t in turns),
        "canonical_json_rate": round(sum(t["format"] == "json" for t in turns) / max(1, len(turns)), 4),
    }
    attempted = max(1, stats["total_attempted"])
    stats["valid_submit_rate"] = round(stats["valid_submissions"] / attempted, 4)
    stats["avg_turns"] = round(stats["total_turns"] / attempted, 2)
    stats["submit_rate"] = round(stats["submitted"] / attempted, 4)
    stats["non_empty_diff_rate"] = round(stats["non_empty_diff"] / attempted, 4)
    stats["syntax_valid_rate"] = round(stats["syntax_valid_after_edit"] / max(1, stats["non_empty_diff"]), 4)
    summary_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== Evaluation Inference Summary ===")
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    print(f"Patches written to : {patches_path}")
    print(f"Summary written to : {summary_path}")
    if errors or skipped or not rows:
        raise SystemExit("Incomplete run. Check the inputs and backend, then retry with --resume.")


if __name__ == "__main__":
    main()
