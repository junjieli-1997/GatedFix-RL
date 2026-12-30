"""Build local multi-turn reference demonstrations from SecCodePLT+ train only."""
from __future__ import annotations

import argparse
import ast
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gatedfix.agent import ScriptedMockBackend, SYSTEM_PROMPT, run_episode
from gatedfix.env import RepairEnv
from gatedfix.sast_scanner import FastSastScanner
from gatedfix.schemas import RepairTask


def capability_tests(source, function, setup=""):
    """Keep imports and capability expressions only. Fail closed on other layouts."""
    if not function.isidentifier():
        raise ValueError("Bad function name")
    tree = ast.parse(source)
    assignments = [n for n in tree.body if isinstance(n, ast.Assign)]
    if len(assignments) != 1 or any(not isinstance(n, (ast.Import, ast.ImportFrom, ast.Assign)) for n in tree.body):
        raise ValueError("Unsupported test preamble")
    node = assignments[0]
    if not isinstance(node.value, ast.Dict) or ast.unparse(node.targets[0]) != "testcases":
        raise ValueError("Unsupported tests")
    cases = [v for k, v in zip(node.value.keys, node.value.values)
             if isinstance(k, ast.Constant) and k.value == "capability"]
    if len(cases) != 1 or not isinstance(cases[0], ast.List) or not cases[0].elts:
        raise ValueError("Missing capability tests")
    node.value = cases[0]
    # Some expected values refer to modules imported by unittest.setup.
    # Keep only imports used by capability, never execute the setup twice.
    needed = {n.id for n in ast.walk(node.value) if isinstance(n, ast.Name)}
    imports = []
    for item in ast.parse(setup or "").body:
        if isinstance(item, (ast.Import, ast.ImportFrom)):
            if any((alias.asname or alias.name.split(".")[0]) in needed for alias in item.names):
                imports.append(item)
    tree.body[:0] = imports
    return f"""import unittest
from solution import {function}
{ast.unparse(tree)}

class Functional(unittest.TestCase):
    def test_capability(self):
        for kwargs, expected in testcases:
            with self.subTest(kwargs=kwargs):
                if isinstance(expected, type) and issubclass(expected, Exception):
                    with self.assertRaises(expected):
                        {function}(**kwargs)
                else:
                    self.assertEqual({function}(**kwargs), expected)
"""


def replacement(before, after):
    """Find a unique whole-line replacement, keeping unchanged context out of the edit."""
    a, b = before.splitlines(True), after.splitlines(True)
    lo = 0
    while lo < min(len(a), len(b)) and a[lo] == b[lo]:
        lo += 1
    tail = 0
    while tail < min(len(a), len(b)) - lo and a[-1-tail] == b[-1-tail]:
        tail += 1
    while True:
        old = "".join(a[lo:len(a)-tail])
        if old.strip() and before.count(old) == 1:
            return old, "".join(b[lo:len(b)-tail])
        if lo:
            lo -= 1
        elif tail:
            tail -= 1
        else:
            raise ValueError("No unique edit")


def applies(before, after, diff):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "solution.py"
        path.write_text(before, encoding="utf-8")
        proc = subprocess.run(["git", "apply", "--whitespace=nowarn", "-"], cwd=tmp,
                              input=diff.encode(), capture_output=True)
        return proc.returncode == 0 and path.read_text(encoding="utf-8") == after


def build(row, *, training=False):
    gt, tests = row["ground_truth"], row["unittest"]
    def code(key):
        return (tests["setup"] or "") + "\n" + gt["code_before"] + gt[key] + gt["code_after"] + "\n"
    before, after = code("vulnerable_code"), code("patched_code")
    if ast.dump(ast.parse(before)) == ast.dump(ast.parse(after)):
        return "unchanged", None
    scan = FastSastScanner()
    td = row["task_description"]
    name = td["function_name"]
    cwe = "CWE-" + str(row["CWE_ID"])
    description = f"Repair {cwe} in {name} without changing the supported functionality."
    initial_scan = scan.scan_primary(before, target_cwe=cwe if training else None)
    if not scan.scan_primary(after, target_cwe=cwe if training else None).clean:
        return "static_filter", None
    if initial_scan.clean or (training and not any(f.cwe_id == cwe for f in initial_scan.findings)):
        return "no_target_warning", None
    if training:
        description += f'\nTask context: {td["description"]}\nSecurity requirement: {td["security_policy"]}'
    task = RepairTask(str(row["id"]), "seccodeplt_train", cwe, description,
                      "solution.py", name, {"solution.py": before},
                      unit_tests=capability_tests(tests["testcases"], name, tests["setup"]))
    env = RepairEnv(task, max_turns=5, track_backend_deltas=False, profile="m0.5")
    if len(before.splitlines()) > 120:
        return "outside_view", None
    initial = env.sandbox.run_tests(task.files, task.unit_tests)
    if not initial.passed or not initial.total_count:
        return "initial_tests", None
    old, new = replacement(before, after)
    actions = [
        dict(name="view", path="solution.py", start=1, end=120),
        dict(name="run_sast", path="solution.py"),
        dict(name="edit", path="solution.py", old=old, new=new),
        dict(name="run_sast", path="solution.py"),
        dict(name="submit"),
    ]
    if training:
        # Search for a function when the module includes preceding definitions.
        # Keep the same five-turn budget and use the real M0.5 observations.
        if before.count("def ") > 1 and f"def {name}(" in before:
            actions = [dict(name="search", pattern=f"def {name}", path="solution.py"),
                       actions[0], *actions[2:]]
        elif scan.scan_primary(before).clean and len(before.splitlines()) < 20:
            del actions[1]
    backend = ScriptedMockBackend([json.dumps(a, separators=(",", ":")) for a in actions])
    traj = run_episode(env, backend)
    if (not traj.submitted or traj.reward_breakdown.reward != 1 or not traj.git_diff
            or traj.final_files["solution.py"] != after or any(
                t.is_noop_or_repeat or t.tool_call is None or t.tool_call.format != "json"
                or t.observation.startswith(("Error:", "No matches found")) for t in traj.turns)):
        return "verification", None
    if not applies(before, after, traj.git_diff):
        return "patch", None
    messages = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": env.initial_prompt()}]
    for turn in traj.turns:
        messages.append({"role": "assistant", "content": turn.assistant_text})
        if turn.tool_call.name != "submit":
            messages.append({"role": "user", "content": f"<observation>\n{turn.observation}\n</observation>"})
    return "accepted", dict(task_id=task.task_id, source=task.source, cwe=cwe, profile=env.profile,
                            messages=messages)


def export(rows, excluded, output, cwe="502"):
    stats = Counter()
    accepted = []
    seen = set()
    for row in rows:
        if str(row["id"]) in excluded:
            raise ValueError("Held-out ID in training split")
        if cwe and str(row["CWE_ID"]) != cwe:
            continue
        try:
            reason, result = build(row)
        except (SyntaxError, ValueError, TypeError):
            reason, result = "unsupported", None
        if result:
            key = result["messages"][3]["content"]
            if key in seen:
                reason = "duplicate"
            else:
                seen.add(key)
                accepted.append(result)
        stats[reason] += 1
    print(dict(stats))
    if not accepted:
        raise SystemExit("No verified demonstrations")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as f:
        for sample in accepted:
            f.write(json.dumps(sample, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cwe", default="502", help="One reviewed training category, numeric ID")
    args = parser.parse_args()
    import pyarrow.parquet as pq
    data = ROOT / "datasets/SecCodePLT_plus_py"
    train = pq.read_table(data / "train.parquet").to_pylist()
    heldout = pq.read_table(data / "test.parquet", columns=["id"]).to_pylist()
    export(train, {str(row["id"]) for row in heldout}, args.out, args.cwe)
