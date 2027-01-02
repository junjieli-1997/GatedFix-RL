"""Export only the frozen 100 demos and 500 training tasks, without security tests."""
from pathlib import Path
import argparse
import json
from collections import Counter
from eval_func_sec import ROOT, public_task, solution
from gatedfix.sec_v2 import fixture, VERSION
from gatedfix.sast_scanner import FastSastScanner, check_anti_hacking
from train_sft import read_data


def tasks_and_rows():
    import pyarrow.parquet as pq

    ids = json.loads((ROOT / "data/seccodeplt_v2_ids.json").read_text())
    if len(set().union(*ids.values())) != 819 or [
        len(ids[k]) for k in ("sft", "rl", "validation", "test")
    ] != [100, 500, 55, 164]:
        raise ValueError("Invalid split")
    rows = pq.read_table(
        ROOT / "datasets/SecCodePLT_plus_py/train.parquet",
        filters=[("id", "in", ids["rl"])],
    ).to_pylist()
    if len(rows) != 500 or {r["id"] for r in rows} != set(ids["rl"]):
        raise ValueError("Invalid RL records")
    scanner = FastSastScanner()
    if scanner._real_run_all is None:
        raise RuntimeError("Missing ReaL detector")
    for r in sorted(rows, key=lambda x: x["id"]):
        task = public_task(r)
        task.source = "seccodeplt_train"
        task.unit_tests = fixture(r, "capability")
        before = task.files["solution.py"]
        after = solution(r, "patched_code")
        static = (
            any(
                f.cwe_id == task.cwe_id
                for f in scanner.scan_primary(before, task.cwe_id).findings
            )
            and scanner.scan_primary(after, task.cwe_id).clean
            and scanner.scan_hidden_secondary(after).clean
            and check_anti_hacking(before, after).passed
        )
        task.metadata = dict(
            split="train", version=VERSION, verifier="static" if static else "dynamic"
        )
        yield task, r


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out", type=Path, default=ROOT / "outputs/seccodeplt-v2-ready"
    )
    out = parser.parse_args().out
    ids = json.loads((ROOT / "data/seccodeplt_v2_ids.json").read_text())
    demos = {
        r["task_id"]: r
        for r in map(
            json.loads, (ROOT / "data/sft_v2_100.jsonl").read_text().splitlines()
        )
    }
    records = [t for t, r in tasks_and_rows()]
    out.mkdir(parents=True, exist_ok=False)
    for name, rows in [
        ("sft", [demos[i] for i in ids["sft"]]),
        ("rl", [t.to_dict() for t in records]),
    ]:
        (out / (name + ".jsonl")).write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        )
    read_data(out / "sft.jsonl")
    print(Counter(t.metadata["verifier"] for t in records))


if __name__ == "__main__":
    main()
