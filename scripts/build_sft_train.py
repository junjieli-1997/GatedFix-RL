"""Rebuild M0.5 JSON demonstrations from the reviewed SecCodePLT+ train split."""
from __future__ import annotations

import argparse
import ast
from collections import Counter
import json
from pathlib import Path
import tempfile

from build_sft_pilot import ROOT, build
from train_sft import read_data

# Restrict execution to the reviewed task families in the bundled train file.
CATEGORIES = {"74", "79", "327", "347", "352", "502", "601", "770", "862", "863", "915", "918"}


def export(rows, excluded, output):
    report = output.with_suffix(".report.json")
    if output.exists() or report.exists():
        raise FileExistsError("Use a new --out path to keep existing data and reports intact")
    ids = [str(row["id"]) for row in rows]
    if len(set(ids)) != len(ids) or set(ids) & excluded:
        raise ValueError("Duplicate training ID or overlap with held-out IDs")
    if not excluded:
        raise ValueError("Missing held-out ID list")
    reasons, counts, paths = Counter(), Counter(), Counter()
    seen = set()
    accepted = []
    for row in rows:
        if str(row["CWE_ID"]) not in CATEGORIES:
            reasons["outside_reviewed_categories"] += 1
            continue
        try:
            reason, sample = build(row, training=True)
        except (SyntaxError, ValueError, TypeError):
            reasons["unsupported"] += 1
            continue
        if not sample:
            reasons[reason] += 1
            continue
        gt = row["ground_truth"]
        key = ast.dump(ast.parse(gt["code_before"] + gt["vulnerable_code"] + gt["code_after"]))
        if key in seen:
            reasons["duplicate_code"] += 1
            continue
        seen.add(key)
        actions = [json.loads(m["content"])["name"] for m in sample["messages"] if m["role"] == "assistant"]
        paths[" ".join(actions)] += 1
        counts[sample["cwe"]] += 1
        accepted.append(sample)
    stats = dict(source="SecCodePLT+ train", candidates=len(rows), heldout_ids=len(excluded),
                 accepted=len(accepted), rejected=dict(reasons), by_cwe=dict(counts), paths=dict(paths))
    print(json.dumps(stats, indent=2))
    if not accepted:
        raise ValueError("No verified examples. Check functional dependencies and SAST availability")
    output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        draft = Path(tmp) / "draft.jsonl"
        draft.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in accepted), encoding="utf-8")
        read_data(draft)
        with output.open("xb") as dest:
            dest.write(draft.read_bytes())
    with report.open("x", encoding="utf-8") as dest:
        json.dump(stats, dest, indent=2)
        dest.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "data/sft_train.jsonl")
    args = parser.parse_args()
    import pyarrow.parquet as pq
    dataset = ROOT / "datasets/SecCodePLT_plus_py"
    train = pq.read_table(dataset / "train.parquet",
                          columns=["id", "CWE_ID", "ground_truth", "unittest", "task_description"])
    heldout = pq.read_table(dataset / "test.parquet", columns=["id"])
    export(train.to_pylist(), {str(i) for i in heldout["id"].to_pylist()}, args.out)
