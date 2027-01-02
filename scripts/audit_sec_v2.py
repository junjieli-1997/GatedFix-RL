"""Offline train-only replay. No task code is run on the host."""
import concurrent.futures
import json
import subprocess
from hashlib import sha256
from pathlib import Path

import pyarrow.parquet as pq
from eval_func_sec import DATA, WORKER, grade, solution


def main():
    src = DATA / "train.parquet"
    rows = pq.read_table(src).to_pylist()
    image = subprocess.check_output(
        ["docker", "image", "inspect", "--format={{.Id}}", "gatedfix-verifier:1"],
        text=True,
    ).strip()
    key = sha256(
        src.read_bytes()
        + WORKER.read_bytes()
        + Path(__file__).with_name("eval_func_sec.py").read_bytes()
        + image.encode()
    ).hexdigest()
    cache = Path("outputs/seccodeplt-v2-replay") / key
    cache.mkdir(parents=True, exist_ok=True)

    def check(row):
        path = cache / (row["id"] + ".json")
        if path.exists() and "error" not in json.loads(path.read_text()):
            return
        result = dict(id=row["id"], image=image)
        try:
            for name in ("vulnerable_code", "patched_code"):
                verdict = grade(row, solution(row, name), image)
                result[name] = {k: verdict[k] for k in ("status", "func", "safety")}
        except (ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
            result["error"] = type(exc).__name__
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(result))
        tmp.replace(path)

    with concurrent.futures.ThreadPoolExecutor(5) as pool:
        for i, _ in enumerate(pool.map(check, rows), 1):
            if i % 100 == 0:
                print(i, flush=True)
    print(cache)


if __name__ == "__main__":
    main()
