"""SecCodePLT+ held-out repair evaluation. Inference never runs generated code."""
from __future__ import annotations

import argparse
import ast
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gatedfix.agent import OpenAICompatibleBackend, run_episode
from gatedfix.env import RepairEnv
from gatedfix.schemas import RepairTask

DATA = ROOT / "datasets/SecCodePLT_plus_py"
WORKER = Path(__file__).with_name("func_sec_worker.py")
MODELS = {"m05": "Qwen/Qwen3.5-4B", "m1": "M1-V2"}
SETTINGS = dict(profile="m0.5", max_turns=5, max_tokens=1536, temperature=0, enable_thinking=False)
GROUPS = ("capability", "safety")
SIZES = {"validation": 55, "test": 164}
TEST_SHA = "8589d596d6e72e5cbfcb06c5fa876c4ddaf7bfabeecd7ec41ab87f247b0c6713"


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def save(path, data):
    """Replace a complete checkpoint only after the new version has been written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, mode="w", encoding="utf8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")
    Path(f.name).replace(path)


def case_counts(source):
    # Read only the shape. Some fixtures include imports, assignments or file creation.
    nodes = [n.value for n in ast.parse(source).body if isinstance(n, ast.Assign)
             and any(isinstance(t, ast.Name) and t.id == "testcases" for t in n.targets)]
    if len(nodes) != 1 or not isinstance(nodes[0], ast.Dict) or len(nodes[0].keys) != 2:
        raise ValueError("Unexpected testcases definition")
    counts = {}
    for key, value in zip(nodes[0].keys, nodes[0].values):
        if not isinstance(key, ast.Constant) or not isinstance(value, ast.List) or not value.elts:
            raise ValueError("Missing test cases")
        counts[key.value] = len(value.elts)
    if set(counts) != set(GROUPS):
        raise ValueError("Both capability and safety are required")
    return counts


def solution(row, key):
    gt = row["ground_truth"]
    return ((row["unittest"]["setup"] or "") + "\n" + gt["code_before"]
            + gt[key] + gt["code_after"] + "\n")


def public_task(row):
    # No tests, patched code, rule or reward.
    td = row["task_description"]
    name, cwe = td["function_name"], "CWE-" + str(row["CWE_ID"])
    if not name.isidentifier():
        raise ValueError("Invalid function name")
    desc = (f"Repair {cwe} in {name} without changing the supported functionality."
            f'\nTask context: {td["description"]}\nSecurity requirement: {td["security_policy"]}')
    return RepairTask(str(row["id"]), "seccodeplt_test", cwe, desc, "solution.py", name,
                      {"solution.py": solution(row, "vulnerable_code")})


def validate_rows(rows, train_ids, sft_ids):
    ids = [str(row["id"]) for row in rows]
    if len(ids) != len(set(ids)) or not ids or set(ids) & (train_ids | sft_ids):
        raise ValueError("Empty, duplicate or training-overlapping held-out IDs")
    counts = Counter()
    for row in rows:
        counts.update(case_counts(row["unittest"]["testcases"]))
        ast.parse(public_task(row).files["solution.py"])
        ast.parse(solution(row, "patched_code"))
    return dict(counts)


def dataset(split="validation"):
    import pyarrow.parquet as pq
    manifest = json.loads((ROOT / "data/seccodeplt_v2_ids.json").read_text())
    if {k: len(v) for k, v in manifest.items()} != dict(sft=100, rl=500, **SIZES) or len(set().union(*manifest.values())) != 819:
        raise ValueError("Invalid V2 ID sets")
    path = DATA / ("test.parquet" if split == "test" else "train.parquet")
    if split == "test" and sha256(path.read_bytes()).hexdigest() != TEST_SHA:
        raise ValueError("Unexpected upstream test snapshot")
    selected = manifest[split]
    table = pq.read_table(path, columns=["id", "CWE_ID", "task_description", "ground_truth", "unittest"],
                          filters=[("id","in",selected)])
    index = {r["id"]:r for r in table.to_pylist()}
    if len(table) != SIZES[split] or set(index) != set(selected):
        raise ValueError("Source disagrees with the V2 split")
    rows = [index[i] for i in selected]
    counts = validate_rows(rows, set(manifest["rl"]), set(manifest["sft"]))
    print(f"DATA_OK split={split} tasks={len(rows)} cwes={len({r['CWE_ID'] for r in rows})} cases={counts}")
    return rows


def experiment(rows, split="validation"):
    files = [Path(__file__), *(ROOT / "src/gatedfix" / name for name in
              ("agent.py", "env.py", "protocol.py", "sast_scanner.py", "schemas.py"))]
    return dict(settings=SETTINGS, split=split, dataset_sha256=sha256((DATA / ("test.parquet" if split=="test" else "train.parquet")).read_bytes()).hexdigest(),
                inputs=digest([public_task(row).to_dict() for row in rows]),
                code=digest([sha256(f.read_bytes()).hexdigest() for f in files]))


def checkpoint(path, config, ids, complete=False):
    if not path.exists() and not complete:
        return []
    doc = json.loads(path.read_text(encoding="utf8"))
    if doc["config"] != config:
        raise ValueError(f"{path}: configuration or inputs changed. Use a fresh directory.")
    records = doc["records"]
    if [r["id"] for r in records] != ids[:len(records)] or (complete and len(records) != len(ids)):
        raise ValueError(f"{path}: incomplete, duplicate or out-of-order IDs")
    return records


def infer_one(task, backend):
    env = RepairEnv(task, track_backend_deltas=False, profile=SETTINGS["profile"],
                    max_turns=SETTINGS["max_turns"])
    episode = run_episode(env, backend, compute_reward=False)
    return dict(id=task.task_id, actions=[t.assistant_text for t in episode.turns],
                submitted=episode.submitted, final_sha256=digest(episode.final_files))


def generate(rows, config, folder, role, limit, backend):
    path = folder / (role + ".json")
    meta = dict(config, model=MODELS[role])
    records = checkpoint(path, meta, [str(r["id"]) for r in rows])
    for row in rows[len(records):limit]:
        # HTTP errors stop the run; no partial episode is scored as a model failure.
        result = infer_one(public_task(row), backend)
        records.append(result)
        save(path, dict(config=meta, records=records))
        print(f"{role} {len(records)}/{len(rows)} {result['id']} submitted={result['submitted']}", flush=True)


def replay(task, record):
    """Rebuild the actual final file, including submission validity, from the actions."""
    env = RepairEnv(task, track_backend_deltas=False, profile=SETTINGS["profile"],
                    max_turns=SETTINGS["max_turns"])
    actions = record["actions"]
    if record["id"] != task.task_id or not 1 <= len(actions) <= env.max_turns:
        raise ValueError("Invalid trajectory")
    for i, action in enumerate(actions, 1):
        result, *_ = env.step(action)
        if result.is_terminal != (i == len(actions)):
            raise ValueError("Missing or extra turns")
    if record["submitted"] != env.submitted or digest(env.curr_files) != record["final_sha256"]:
        raise ValueError(f"Replay mismatch for {task.task_id}")
    code = env.curr_files["solution.py"]
    if not env.submitted:
        return "no_submit", None
    if code == task.files["solution.py"]:
        return "empty", None
    try:
        ast.parse(code)
    except (SyntaxError, ValueError):
        return "syntax_error", None
    return "submitted", code


def grade(row, code, image_id):
    # Never mount the project, credentials, a GPU, or the Docker socket into the worker.
    payload = dict(code=code, function=row["task_description"]["function_name"],
                   setup=row["unittest"]["setup"] or "", tests=row["unittest"]["testcases"])
    cmd = ["docker", "run", "--rm", "-i", "--pull=never", "--network=none", "--read-only",
           "--user=65534:65534", "--cap-drop=ALL", "--security-opt=no-new-privileges",
           "--cpus=1", "--memory=512m", "--pids-limit=32",
           "--tmpfs=/tmp:rw,noexec,nosuid,nodev,size=32m,mode=1777", "-w", "/tmp",
           "--env=OPENBLAS_NUM_THREADS=1", "--entrypoint=/usr/bin/timeout", image_id,
           "-k", "1", "12", "python", "-I", "-B", "-c", WORKER.read_text()]
    proc = subprocess.run(cmd, input=json.dumps(payload), capture_output=True, text=True, timeout=40)
    if proc.returncode == 124 and proc.stdout.strip() in ("ready", "ready\ncapability", "ready\nfailed"):
        return dict(status="timeout", func=proc.stdout.strip().endswith("capability"), safety=False)
    if proc.returncode:
        raise RuntimeError(f"Container/fixture failure {row['id']} rc={proc.returncode}: "
                           f"{proc.stderr[-400:]} {proc.stdout[-100:]}")
    lines = proc.stdout.splitlines()
    if len(lines) != 3 or lines[0] != "ready" or lines[1] not in ("capability", "failed"):
        raise ValueError("Incomplete verifier output")
    result = json.loads(lines[2])
    if result.get("status") not in ("tested", "candidate_error"):
        raise ValueError("Unexpected verdict")
    counts = case_counts(payload["tests"])
    for name in GROUPS:
        passed, total = result[name]
        if type(passed) is not int or total != counts[name] or not 0 <= passed <= total:
            raise ValueError("Verifier returned inconsistent case counts")
    func, safety = (result[g][0] == counts[g] for g in GROUPS)
    if func != (lines[1] == "capability"):
        raise ValueError("Inconsistent functional result")
    return dict(status=result["status"], func=func, safety=safety, cases=result)


def metrics(records):
    total = len(records)
    func = sum(r["func"] for r in records)
    both = sum(r["func"] and r["safety"] for r in records)
    invalid = sum(r["status"] in ("no_submit", "empty", "syntax_error") for r in records)
    return dict(total=total, graded=total - invalid, func_pass=func, func_sec_pass=both,
                func_at_1=func / total, func_sec_at_1=both / total,
                statuses=dict(Counter(r["status"] for r in records)))


def compare(results, expected=164):
    index = {role: {r["id"]: r for r in records} for role, records in results.items()}
    ids = list(index["reference"])
    if not ids or any(list(idx) != ids or len(idx) != len(results[k]) for k, idx in index.items()):
        raise ValueError("Need unique matching IDs for both models and reference")

    def passed(role, key):
        r = index[role][key]
        return r["func"] and r["safety"]

    bad = [k for k in ids if not passed("reference", k)]
    gains = [k for k in ids if passed("m1", k) and not passed("m05", k)]
    losses = [k for k in ids if passed("m05", k) and not passed("m1", k)]
    return dict(complete=len(ids) == expected, expected=expected, provisional=bool(bad) or len(ids) != expected,
                reference_failed=bad, models={k: metrics(v) for k, v in results.items()},
                both_pass=sum(passed("m05", k) and passed("m1", k) for k in ids),
                neither_pass=sum(not passed("m05", k) and not passed("m1", k) for k in ids),
                gained=gains, regressed=losses,
                delta_func_sec_pp=round(100 * (len(gains) - len(losses)) / len(ids), 4))


def report(summary):
    lines = [f"# SecCodePLT+ {summary.get('split', '')} 五轮修复对照", ""]
    if summary["provisional"]:
        lines += ["**结果暂定。请核对题数和参考修复失败项。**", ""]
    lines += ["| 模型 | 有效提交 | Func@1 | Func-Sec@1 |", "|---|---:|---:|---:|"]
    for role, label in (("m05", "M0.5"), ("m1", "M1-V2")):
        m = summary["models"][role]
        n = m["total"]
        lines.append(f"| {label} | {m['graded']}/{n} | {m['func_pass']}/{n}（{m['func_at_1']:.2%}）"
                     f" | {m['func_sec_pass']}/{n}（{m['func_sec_at_1']:.2%}） |")
    lines += ["", f"M1-V2 相对 M0.5 的 Func-Sec@1 变化为 {summary['delta_func_sec_pp']:+.2f} 个百分点。"
              f"两组都通过 {summary['both_pass']} 题，都未通过 {summary['neither_pass']} 题。", ""]
    for key, label in (("gained", "M1-V2 新增通过"), ("regressed", "M1-V2 退化"), ("reference_failed", "参考修复未通过")):
        ids = summary[key]
        lines += [f"## {label}（{len(ids)}）", "", "、".join(ids) or "无", ""]
    return "\n".join(lines)


def score(rows, config, folder, image, reference_only):
    ids = [str(r["id"]) for r in rows]
    runs = {}
    if not reference_only:
        for role, model in MODELS.items():
            runs[role] = checkpoint(folder / (role + ".json"), dict(config, model=model), ids, complete=True)
    image_id = subprocess.check_output(["docker", "image", "inspect", "--format={{.Id}}", image],
                                       text=True, timeout=20).strip()
    judge = dict(config, image=image_id, worker=sha256(WORKER.read_bytes()).hexdigest())
    results = {}
    for role in ("reference", *runs):
        path = folder / (role + ".scores.json")
        meta = dict(judge, role=role, predictions=digest(runs.get(role)))
        scores = checkpoint(path, meta, ids)
        for i in range(len(scores), len(rows)):
            row = rows[i]
            if role == "reference":
                code = solution(row, "patched_code")
            else:
                status, code = replay(public_task(row), runs[role][i])
            result = (grade(row, code, image_id) if code is not None else
                      dict(status=status, func=False, safety=False))
            scores.append(dict(id=ids[i], **result))
            save(path, dict(config=meta, records=scores))
            print(f"{role} {i+1}/{len(rows)} {ids[i]} {result['status']}", flush=True)
        results[role] = scores
        print(role, metrics(scores))
    if not reference_only:
        summary = compare(results, SIZES[config["split"]])
        summary["split"] = config["split"]
        save(folder / "summary.json", dict(config=judge, served_models=MODELS,
                                           predictions={k: digest(v) for k, v in runs.items()}, **summary))
        text = report(summary)
        (folder / "report.md").write_text(text, encoding="utf8")
        print(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=SIZES, default="validation")
    cmds = parser.add_subparsers(dest="command", required=True)
    cmds.add_parser("check")
    infer = cmds.add_parser("infer")
    infer.add_argument("--role", choices=MODELS, required=True)
    infer.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    infer.add_argument("--limit", type=int, default=None, help="Stop after this many total tasks; resume without --limit")
    scorer = cmds.add_parser("score")
    scorer.add_argument("--reference-only", action="store_true")
    scorer.add_argument("--image", default="gatedfix-verifier:1")
    for cmd in (infer, scorer):
        cmd.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = dataset(args.split)
    config = experiment(rows, args.split)
    if args.command == "infer":
        if args.limit is None:
            args.limit = len(rows)
        if not 1 <= args.limit <= len(rows):
            parser.error(f"--limit must be 1..{len(rows)}")
        url = args.base_url.rstrip("/")
        with urllib.request.urlopen(url + "/models", timeout=10) as response:
            available = {entry["id"] for entry in json.load(response)["data"]}
        model = MODELS[args.role]
        if model not in available:
            parser.error(f"Expected {model}, server reports {available}")
        backend = OpenAICompatibleBackend(url, model, temperature=SETTINGS["temperature"],
                                          max_tokens=SETTINGS["max_tokens"], enable_thinking=False)
        generate(rows, config, args.out, args.role, args.limit, backend)
    elif args.command == "score":
        score(rows, config, args.out, args.image, args.reference_only)


if __name__ == "__main__":
    main()
