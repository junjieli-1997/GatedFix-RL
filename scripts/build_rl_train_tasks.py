#!/usr/bin/env python3
"""Build offline M0.5-aligned RL RepairTask JSONL from SecCodePLT+ train split only.

Guarantees:
  - 100% offline, deterministic, zero LLM calls.
  - Strict isolation from held-out `test.parquet` (0 ID overlap AND 0 original-AST overlap).
  - Never includes `safety` testcases or `patched_code` in exported RepairTask JSONL.
  - Prompt & `solution.py` layout match `build_sft_pilot.build(training=True)` and `eval_func_sec.public_task`.
  - Every exported task is verified locally:
      1) Initial vulnerable code passes all `capability` functional unit tests (>0 tests).
      2) Initial vulnerable code triggers CWE-targeted primary SAST.
      3) Reference patched code passes `capability` tests AND clears CWE-targeted primary SAST.
"""

from __future__ import annotations

import argparse
import ast
from collections import Counter
import json
from pathlib import Path
import sys
import tempfile
from typing import Dict, List, Set, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from build_sft_pilot import capability_tests
from build_sft_train import CATEGORIES
from gatedfix.data_prep import save_tasks_jsonl
from gatedfix.sandbox import LightweightSandbox
from gatedfix.sast_scanner import FastSastScanner
from gatedfix.schemas import RepairTask


def _assemble_code(row: Dict, key: str) -> str:
    gt = row["ground_truth"]
    setup = row["unittest"].get("setup") or ""
    return setup + "\n" + gt["code_before"] + gt[key] + gt["code_after"] + "\n"


def _original_ast_dump(row: Dict) -> str:
    gt = row["ground_truth"]
    return ast.dump(ast.parse(gt["code_before"] + gt["vulnerable_code"] + gt["code_after"]))


def build_rl_task(
    row: Dict,
    scanner: FastSastScanner,
    sandbox: LightweightSandbox,
    max_lines: int = 120,
) -> Tuple[str, RepairTask | None]:
    """Validate and convert one SecCodePLT+ train row into an M0.5-aligned RepairTask."""
    if str(row["CWE_ID"]) not in CATEGORIES:
        return "outside_reviewed_categories", None

    before = _assemble_code(row, "vulnerable_code")
    after = _assemble_code(row, "patched_code")
    if ast.dump(ast.parse(before)) == ast.dump(ast.parse(after)):
        return "unchanged", None
    if len(before.splitlines()) > max_lines:
        return "outside_view", None

    td = row["task_description"]
    name = td["function_name"]
    cwe = "CWE-" + str(row["CWE_ID"])

    init_scan = scanner.scan_primary(before, target_cwe=cwe)
    if init_scan.clean or not any(f.cwe_id == cwe for f in init_scan.findings):
        return "no_target_warning", None
    if not scanner.scan_primary(after, target_cwe=cwe).clean:
        return "patched_not_clean", None

    tests = row["unittest"]
    unit_tests = capability_tests(tests["testcases"], name, tests.get("setup") or "")

    init_func = sandbox.run_tests({"solution.py": before}, unit_tests)
    if not init_func.passed or init_func.total_count <= 0:
        return "initial_tests_failed", None

    patched_func = sandbox.run_tests({"solution.py": after}, unit_tests)
    if not patched_func.passed or patched_func.total_count <= 0:
        return "patched_tests_failed", None

    description = (
        f"Repair {cwe} in {name} without changing the supported functionality."
        f"\nTask context: {td['description']}"
        f"\nSecurity requirement: {td['security_policy']}"
    )
    task = RepairTask(
        task_id=str(row["id"]),
        source="seccodeplt_train",
        cwe_id=cwe,
        description=description,
        target_file="solution.py",
        target_func=name,
        files={"solution.py": before},
        unit_tests=unit_tests,
        security_tests="",
        metadata={"split": "train", "cwe_num": str(row["CWE_ID"])},
    )
    return "accepted", task


def export_rl_tasks(
    train_rows: List[Dict],
    heldout_ids: Set[str],
    heldout_asts: Set[str],
    output: Path,
    overwrite: bool = False,
) -> Dict:
    report_path = output.with_suffix(".report.json")
    if not overwrite and (output.exists() or report_path.exists()):
        raise FileExistsError("Use --overwrite or a new --out path to preserve existing files.")
    if not heldout_ids:
        raise ValueError("Missing held-out ID list.")

    ids = [str(r["id"]) for r in train_rows]
    if len(set(ids)) != len(ids) or (set(ids) & heldout_ids):
        raise ValueError("Duplicate training ID or overlap with held-out IDs.")

    scanner = FastSastScanner(use_real_detectors=True)
    sandbox = LightweightSandbox(timeout_sec=3.0)
    reasons: Counter = Counter()
    by_cwe: Counter = Counter()
    seen_asts: Set[str] = set()
    accepted: List[RepairTask] = []

    for row in train_rows:
        try:
            ast_key = _original_ast_dump(row)
        except SyntaxError:
            reasons["syntax_error"] += 1
            continue
        if ast_key in heldout_asts:
            reasons["heldout_ast_overlap"] += 1
            continue
        if ast_key in seen_asts:
            reasons["duplicate_code"] += 1
            continue

        try:
            reason, task = build_rl_task(row, scanner=scanner, sandbox=sandbox)
        except (SyntaxError, ValueError, TypeError):
            reasons["unsupported"] += 1
            continue

        if task is None:
            reasons[reason] += 1
            continue

        seen_asts.add(ast_key)
        accepted.append(task)
        by_cwe[task.cwe_id] += 1

    stats = {
        "source": "SecCodePLT+ train",
        "candidates": len(train_rows),
        "heldout_ids": len(heldout_ids),
        "accepted": len(accepted),
        "rejected": dict(reasons),
        "by_cwe": dict(sorted(by_cwe.items())),
    }
    if not accepted:
        raise ValueError("No verified RL tasks built. Check dependencies and SAST detectors.")

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        draft = Path(tmp) / "draft.jsonl"
        save_tasks_jsonl(accepted, str(draft))
        output.write_bytes(draft.read_bytes())
    report_path.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "data/rl_train_tasks.jsonl")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    import pyarrow.parquet as pq

    ds_dir = ROOT / "datasets/SecCodePLT_plus_py"
    train_rows = pq.read_table(
        ds_dir / "train.parquet",
        columns=["id", "CWE_ID", "ground_truth", "unittest", "task_description"],
    ).to_pylist()
    test_rows = pq.read_table(
        ds_dir / "test.parquet",
        columns=["id", "ground_truth"],
    ).to_pylist()
    heldout_ids = {str(r["id"]) for r in test_rows}
    heldout_asts = {_original_ast_dump(r) for r in test_rows}
    stats = export_rl_tasks(
        train_rows,
        heldout_ids=heldout_ids,
        heldout_asts=heldout_asts,
        output=args.out,
        overwrite=args.overwrite,
    )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
