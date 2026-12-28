"""Compare parsers on recorded M0 states. No model calls or candidate execution."""
import argparse
from collections import Counter
import json
from pathlib import Path

from eval_qwen35_patcheval import ROOT, build_patcheval_task
from gatedfix.env import RepairEnv, parse_tool_call


def replay(path, tasks):
    stats = Counter()
    affected = set()
    for line in path.read_text().splitlines():
        row = json.loads(line)
        task = tasks[row["cve"]]
        original = RepairEnv(task, max_turns=8, track_backend_deltas=False, profile="m0")
        stats["episodes"] += 1
        for t in row["turns"]:
            stats["turns"] += 1
            text = t["assistant"]
            before = original.curr_files.copy()
            result, old, *_ = original.step(text)
            if result.output != t["observation"]:
                stats["observation_differences"] += 1  # e.g. interpreter-specific syntax errors
            if (old.name if old else None) != t["tool"]:
                raise ValueError(f'M0 state mismatch: {row["cve"]}, turn {t["turn"]}')
            new = parse_tool_call(text)
            if t["tool"] not in (None, "invalid_json"):
                if not new or old.name != new.name:
                    stats["lost_calls"] += 1
                continue
            stats["original_parse_errors"] += 1
            if new is None:
                continue
            stats["newly_parsed"] += 1
            if new.name != "edit":
                continue
            # Do not propagate counterfactual state to later recorded turns.
            trial = RepairEnv(task, track_backend_deltas=False)
            trial.curr_files = before
            if trial.step(text)[0].ok:
                stats["additional_syntax_valid_edits"] += 1
                if not row["non_empty_diff"]:
                    affected.add(row["cve"])
    return {**stats, "lost_calls": stats["lost_calls"], "previously_empty_with_possible_edit": len(affected)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outputs", type=Path, default=ROOT / "outputs")
    args = parser.parse_args()
    dataset = ROOT / "datasets/PatchEval_py/patcheval_verified_python.json"
    tasks = {r["cve_id"]: build_patcheval_task(r, snippet_only=True) for r in json.loads(dataset.read_text())}
    report = {"mode": "offline_parser_replay"}
    for mode in ("nothink", "think"):
        report[mode] = replay(args.outputs / f"m0_qwen35_4b_{mode}/trajectories.jsonl", tasks)
    print(json.dumps(report, indent=2))
