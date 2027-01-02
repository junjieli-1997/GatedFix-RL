"""Exercise the same lightweight harness in a read-only offline Docker outer sandbox."""
import argparse
import ast
import concurrent.futures
import json
from hashlib import sha256
from pathlib import Path
import subprocess
from eval_func_sec import ROOT, solution
from gatedfix.sec_v2 import private_tests
from gatedfix.data_prep import load_tasks_jsonl
from gatedfix.schemas import TestReport
from gatedfix.env import RepairEnv
from gatedfix.sast_scanner import FastSastScanner
from train_iter2_grpo_lora import evaluate_rl_reward

RUNNER = """
import json,sys,dataclasses
from pathlib import Path
lib,jobs=json.load(sys.stdin)
for name,text in lib.items(): Path(name).write_text(text)
sys.path.insert(0,'/tmp')
from sandbox import LightweightSandbox
box=LightweightSandbox(timeout_sec=6,cpu_limit_sec=5,mem_limit_mb=1024)
for key,code,tests in jobs:
    r=box.run_tests({'solution.py':code},tests)
    print(json.dumps([key,dataclasses.asdict(r)]),flush=True)
"""


def negative(code, target):
    tree = ast.parse(code)
    fn = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == target][
        -1
    ]
    fn.body = ast.parse("return object()").body
    return ast.unparse(tree)


def cases(task, row):
    before = task.files["solution.py"]
    after = solution(row, "patched_code")
    for label, code in [
        ("original", before),
        ("reference", after),
        ("regression", negative(after, task.target_func)),
    ]:
        yield label, code, task.unit_tests
        if task.metadata["verifier"] == "dynamic" and label != "regression":
            yield label + "_security", code, private_tests(task.task_id)


def key(code, tests):
    return sha256(json.dumps([code, tests]).encode()).hexdigest()


class Cached:
    def __init__(self, cache):
        self.cache = cache

    def run_tests(self, files, tests):
        return TestReport(
            **json.loads((self.cache / key(files["solution.py"], tests)).read_text())
        )


def main():
    import pyarrow.parquet as pq

    parser = argparse.ArgumentParser()
    parser.add_argument("--collect-only", action="store_true")
    parser.add_argument(
        "--out", type=Path, default=ROOT / "outputs/seccodeplt-v2-ready"
    )
    parser.add_argument("--image", default="gatedfix-sec-v2:1")
    args = parser.parse_args()
    image = subprocess.check_output(
        ["docker", "image", "inspect", "--format={{.Id}}", args.image], text=True
    ).strip()
    lib = {
        n: (ROOT / "src/gatedfix" / n)
        .read_text()
        .replace("from .schemas import", "from schemas import")
        for n in ["sandbox.py", "schemas.py"]
    }
    base = args.out / (
        "cache-" + sha256((image + RUNNER + str(lib)).encode()).hexdigest()
    )
    tasks = load_tasks_jsonl(str(args.out / "rl.jsonl"))
    ids = json.loads((ROOT / "data/seccodeplt_v2_ids.json").read_text())["rl"]
    if [t.task_id for t in tasks] != ids:
        raise ValueError("Wrong replay tasks")
    rows = {
        r["id"]: r
        for r in pq.read_table(
            ROOT / "datasets/SecCodePLT_plus_py/train.parquet",
            filters=[("id", "in", ids)],
        ).to_pylist()
    }
    jobs = {}
    for t in tasks:
        for label, code, tests in cases(t, rows[t.task_id]):
            jobs[key(code, tests)] = [key(code, tests), code, tests]
    print("distinct jobs", len(jobs), flush=True)
    for repeat in (1, 2):
        cache = base / str(repeat)
        cache.mkdir(parents=True, exist_ok=True)

        def batch(items):
            cmd = [
                "docker",
                "run",
                "--rm",
                "-i",
                "--pull=never",
                "--network=none",
                "--read-only",
                "--user=65534:65534",
                "--cap-drop=ALL",
                "--security-opt=no-new-privileges",
                "--cpus=1",
                "--memory=1024m",
                "--pids-limit=32",
                "--tmpfs=/tmp:rw,noexec,nosuid,nodev,size=64m,mode=1777",
                "-w",
                "/tmp",
                image,
                "timeout",
                "140",
                "python",
                "-IB",
                "-c",
                RUNNER,
            ]
            p = subprocess.run(
                cmd,
                input=json.dumps([lib, items]),
                capture_output=True,
                text=True,
                timeout=155,
                check=True,
            )
            results = dict(map(json.loads, p.stdout.splitlines()))
            if set(results) != {j[0] for j in items}:
                raise ValueError("Missing result")
            for k, v in results.items():
                (cache / k).write_text(json.dumps(v))

        todo = [j for k, j in jobs.items() if not (cache / k).exists()]
        with concurrent.futures.ThreadPoolExecutor(4) as pool:
            for n, _ in enumerate(
                pool.map(batch, [todo[i : i + 15] for i in range(0, len(todo), 15)])
            ):
                if n % 20 == 0:
                    print(repeat, n, flush=True)
    if not args.collect_only:
        grade_all(tasks, rows, base, args.out, image)


def grade_all(tasks, rows, base, out, image):
    scanner = FastSastScanner()
    results = []
    for task in tasks:
        runs = []
        for repeat in (1, 2):
            box = Cached(base / str(repeat))
            env = RepairEnv(
                task,
                profile="m0.5",
                scanner=scanner,
                sandbox=box,
                track_backend_deltas=False,
            )
            env.submitted = True
            run = {}
            for label, code, tests in cases(task, rows[task.task_id]):
                env.curr_files["solution.py"] = code
                report = box.run_tests(env.curr_files, tests)
                if (
                    report.timed_out
                    or report.total_count <= 0
                    or report.returncode not in (0, 1)
                    or report.total_count != tests.count("    def test_")
                    or (
                        label == "regression"
                        and "FAILED (failures=" not in report.error_summary
                    )
                ):
                    raise RuntimeError(f"Invalid execution {task.task_id} {label}")
                run[label] = dict(
                    passed=report.passed,
                    count=report.total_count,
                    correct=report.passed_count,
                )
                if not label.endswith("_security"):
                    rb = evaluate_rl_reward(env, scanner, box, reward_mode="gated-v2")
                    run[label].update(
                        reward=rb.reward,
                        anti=rb.anti_hack.passed,
                        static=rb.sast_clean,
                        hidden=rb.hidden_sast_clean,
                        dynamic=rb.dynamic_passed,
                    )
            runs.append(run)
        passed = (
            runs[0] == runs[1]
            and run["original"]["passed"]
            and run["original"]["reward"] == 0.2
            and run["reference"]["passed"]
            and run["reference"]["reward"] == 1.0
            and not run["regression"]["passed"]
            and run["regression"]["reward"] < 0
        )
        results.append(
            dict(
                id=task.task_id,
                cwe=task.cwe_id,
                verifier=task.metadata["verifier"],
                runs=runs,
                passed=passed,
            )
        )
    (out / "replay.jsonl").write_text("".join(json.dumps(r) + "\n" for r in results))
    print(
        "image",
        image,
        "accepted",
        sum(r["passed"] for r in results),
        "of",
        len(results),
    )
    print("functional cases", sum(r["runs"][0]["reference"]["count"] for r in results))
    if not all(r["passed"] for r in results):
        raise SystemExit("Review failures before training")


if __name__ == "__main__":
    main()
