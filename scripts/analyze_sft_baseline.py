"""Audit a complete M0.5-profile PatchEval snippet run without executing candidate code."""
from __future__ import annotations

import argparse
import ast
from collections import Counter
import csv
import json
from pathlib import Path

from eval_qwen35_patcheval import ROOT, build_patcheval_task
from gatedfix.env import RepairEnv
from gatedfix.sandbox import check_syntax


def rejected(text):
    try:
        action = json.loads(text)
    except json.JSONDecodeError:
        return "invalid_json"
    if (isinstance(action, dict) and action.get("name") == "edit"
            and "old" in action and action["old"] == action.get("new")):
        return "identical_edit"
    return "other_rejection"


def outcome(row, actions, rejects):
    if row["valid_submission"]:
        return "valid"
    if row["submitted"]:
        return "submitted_invalid" if row["non_empty_diff"] else "empty_submit"
    if row["non_empty_diff"]:
        return "unsubmitted_syntax_ok" if row["syntax_valid"] else "unsubmitted_syntax_error"
    if rejects:
        return "rejected_no_diff"
    if "edit" in actions:
        return "edit_no_diff"
    return "read_only"


def audit_case(task, row, patch, budget):
    env = RepairEnv(task, max_turns=budget, track_backend_deltas=False, profile="m0.5")
    cve = row["cve"]
    turns = row["turns"]
    if not 0 < len(turns) <= budget or len(turns) != row["num_turns"]:
        raise ValueError(f"Unexpected turn count for {cve}")
    actions, rejects = [], []
    changed_at, mismatches = [], []
    for i, turn in enumerate(turns, 1):
        before = env.curr_files.copy()
        result, call, *_ = env.step(turn["assistant"])
        tool = call.name if call else None
        if (turn["turn"] != i or tool != turn["tool"] or (call and call.format != turn["format"])
                or result.is_terminal != (i == len(turns))):
            raise ValueError(f"Turn mismatch for {cve} at {i}")
        if result.output != turn["observation"]:
            mismatches.append(str(i))
        if call:
            actions.append(call.name)
        else:
            rejects.append(rejected(turn["assistant"]))
            actions.append(rejects[-1])
        if before != env.curr_files:
            changed_at.append(i)

    diff = env.get_git_diff()
    changed = [p for p, code in env.curr_files.items() if code != task.files[p]]
    syntax_ok = check_syntax(env.curr_files[task.target_file])[0]
    valid = bool(env.submitted and diff.strip() and syntax_ok
                 and all(check_syntax(env.curr_files[p])[0] for p in changed))
    flags = dict(submitted=env.submitted, non_empty_diff=bool(diff.strip()),
                 syntax_valid=syntax_ok, valid_submission=valid)
    if any(row[k] != v for k, v in flags.items()) or patch != (diff if valid else ""):
        raise ValueError(f"Submission or patch mismatch for {cve}")

    ast_changed = None
    if valid and all(check_syntax(task.files[p])[0] for p in changed):
        ast_changed = any(ast.dump(ast.parse(task.files[p])) != ast.dump(ast.parse(env.curr_files[p]))
                          for p in changed)
    return dict(cve=cve, outcome=outcome(row, actions, rejects), actions=" ".join(actions),
                files=len(task.files), lines=sum(len(s.splitlines()) for s in task.files.values()),
                searches=actions.count("search"),
                missed_searches=sum(t["tool"] == "search" and t["observation"].startswith("No matches")
                                    for t in turns),
                first_change=changed_at[0] if changed_at else None,
                old_not_found=sum(t["observation"].startswith("Error: old_str not found") for t in turns),
                rejected=len(rejects), invalid_json=rejects.count("invalid_json"),
                identical_edit=rejects.count("identical_edit"), ast_changed=ast_changed,
                observation_mismatches=" ".join(mismatches), **flags)


def read_index(path):
    result = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["cve"] in result:
            raise ValueError(f"Duplicate {row['cve']} in {path}")
        result[row["cve"]] = row
    return result


def audit(folder):
    config = json.loads((folder / "run_config.json").read_text())
    summary = json.loads((folder / "eval_summary.json").read_text())
    if (config["profile"] != "m0.5" or config["mock"] or not config["snippet_only"]
            or any(summary[k] != v for k, v in config.items())):
        raise ValueError("Expected matching M0.5 snippet run metadata and real inference")
    rows = read_index(folder / "trajectories.jsonl")
    patches = read_index(folder / "patches.jsonl")
    dataset = json.loads((ROOT / "datasets/PatchEval_py/patcheval_verified_python.json").read_text())
    if not (len(dataset) == len(rows) and rows.keys() == patches.keys() == {x["cve_id"] for x in dataset}):
        raise ValueError("Expected exactly one trajectory and patch record per dataset ID")
    cases = []
    for item in dataset:
        task = build_patcheval_task(item, snippet_only=True)
        cases.append(audit_case(task, rows[task.task_id], patches[task.task_id]["fix_patch"],
                                config["max_turns"]))
    turns = [t for r in rows.values() for t in r["turns"]]
    detected = [r for r in rows.values() if r["sast_detectable_init"]]
    expected = dict(total_attempted=len(cases), total_turns=len(turns), errors=0, skipped_missing_repo=0,
                    sast_detectable_init=len(detected), sast_blind_init=len(cases) - len(detected),
                    sast_detectable_cleared=sum(r["final_sast_warnings"] == 0 for r in detected),
                    recovered_calls=sum(t["format"] == "recovered" for t in turns),
                    valid_submissions=sum(c["valid_submission"] for c in cases),
                    non_empty_diff=sum(c["non_empty_diff"] for c in cases),
                    submitted=sum(c["submitted"] for c in cases),
                    parse_errors=sum(c["rejected"] for c in cases),
                    syntax_valid_after_edit=sum(c["syntax_valid"] and c["non_empty_diff"] for c in cases),
                    canonical_json_rate=round(sum(t["format"] == "json" for t in turns) / len(turns), 4))
    expected.update(valid_submit_rate=round(expected["valid_submissions"] / len(cases), 4),
                    submit_rate=round(expected["submitted"] / len(cases), 4),
                    non_empty_diff_rate=round(expected["non_empty_diff"] / len(cases), 4),
                    syntax_valid_rate=round(expected["syntax_valid_after_edit"] / max(1, expected["non_empty_diff"]), 4),
                    avg_turns=round(len(turns) / len(cases), 2))
    for key, value in expected.items():
        if summary[key] != value:
            raise ValueError(f"{key}: expected {value}, found {summary[key]}")
    return cases


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--csv", type=Path, help="Write per-case diagnostics to a new file")
    args = parser.parse_args()
    cases = audit(args.folder)
    if args.csv:
        with args.csv.open("x", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(cases[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(cases)
    print(json.dumps(dict(outcomes=Counter(c["outcome"] for c in cases),
                          affected_by_rejection=sum(c["rejected"] > 0 for c in cases),
                          observation_mismatch_cases=[c["cve"] for c in cases if c["observation_mismatches"]],
                          unchanged_ast=[c["cve"] for c in cases if c["ast_changed"] is False],
                          totals={k: sum(c[k] for c in cases) for k in
                                  ("searches", "missed_searches", "old_not_found", "rejected",
                                   "invalid_json", "identical_edit")}), indent=2))
