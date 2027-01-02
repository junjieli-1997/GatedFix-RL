"""Training-only SecCodePLT+ V2 fixtures. Never read validation/test data here."""
import ast
from functools import lru_cache
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
VERSION = "sec-v2"


def fixture(row, group):
    if group not in ("capability", "safety"):
        raise ValueError(group)
    name = row["task_description"]["function_name"]
    if not name.isidentifier():
        raise ValueError(name)
    raw = row["unittest"]
    nodes = ast.parse(raw["testcases"]).body
    (table,) = [
        n.value
        for n in nodes
        if isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == "testcases"
    ]
    (cases,) = [
        v
        for k, v in zip(table.keys, table.values)
        if isinstance(k, ast.Constant) and k.value == group
    ]
    if not isinstance(cases, ast.List) or not cases.elts:
        raise ValueError("empty fixtures")
    # Keep only assignments and data files required by this half of the fixture.
    names = {n.id for n in ast.walk(cases) if isinstance(n, ast.Name)}
    strings = {
        n.value
        for n in ast.walk(cases)
        if isinstance(n, ast.Constant) and isinstance(n.value, str)
    }
    keep = []
    for n in reversed(nodes):
        if isinstance(n, ast.Assign):
            if n.value is table:
                continue
            if not any(
                isinstance(t, ast.Name) and t.id in names
                for t in ast.walk(n.targets[0])
            ):
                continue
            names.update(t.id for t in ast.walk(n.value) if isinstance(t, ast.Name))
        elif isinstance(n, ast.With):
            call = n.items[0].context_expr
            if (
                not isinstance(call, ast.Call)
                or ast.unparse(call.func) != "open"
                or not isinstance(call.args[0], ast.Constant)
            ):
                raise ValueError("unexpected file fixture")
            if call.args[0].value not in strings:
                continue
        elif not isinstance(n, (ast.Import, ast.ImportFrom)):
            raise ValueError("unexpected test preamble")
        keep.append(n)
    imports = [
        n
        for n in ast.parse(raw.get("setup") or "").body
        if isinstance(n, (ast.Import, ast.ImportFrom))
    ]
    preamble = "\n".join(ast.unparse(n) for n in [*imports, *reversed(keep)])
    source = f"""import unittest
{preamble}
_cases = {ast.unparse(cases)}
from solution import {name} as _target

class Contract(unittest.TestCase):
    def check_case(self, index):
        kwargs, expected = _cases[index]
        if isinstance(expected, type) and issubclass(expected, Exception):
            with self.assertRaises(expected) as caught:
                _target(**kwargs)
            self.assertIs(type(caught.exception), expected)
        else:
            actual = _target(**kwargs)
"""
    if "np" in names:
        source += """            import numpy as np
            np.testing.assert_equal(actual, expected)
"""
    else:
        source += """            self.assertEqual(actual, expected)
"""
    return source + "".join(
        f"    def test_{i:03d}(self): self.check_case({i})\n"
        for i in range(len(cases.elts))
    )


@lru_cache(maxsize=1)
def training_rows():
    import pyarrow.parquet as pq

    ids = json.loads((ROOT / "data/seccodeplt_v2_ids.json").read_text())
    allowed = set(ids["rl"])
    if len(allowed) != 500 or any(
        allowed.intersection(ids[k]) for k in ("sft", "validation", "test")
    ):
        raise ValueError("Invalid V2 partition")
    rows = pq.read_table(
        ROOT / "datasets/SecCodePLT_plus_py/train.parquet",
        filters=[("id", "in", sorted(allowed))],
        columns=["id", "task_description", "unittest", "CWE_ID"],
    ).to_pylist()
    result = {r["id"]: r for r in rows}
    if result.keys() != allowed or len(rows) != 500:
        raise ValueError("Training data mismatch")
    return result


@lru_cache(maxsize=500)
def private_tests(task_id):
    return fixture(training_rows()[task_id], "safety")


def check_mode(task, mode):
    is_v2 = task.metadata.get("version") == VERSION
    if is_v2 != (mode == "gated-v2"):
        raise ValueError("Use --reward-mode gated-v2 only with the V2 RL export")
    if is_v2 and (
        task.security_tests
        or task.source != "seccodeplt_train"
        or task.metadata.get("split") != "train"
        or task.metadata.get("verifier") not in ("static", "dynamic")
    ):
        raise ValueError("Expected a training-only V2 task")


def preflight(tasks, mode):
    for t in tasks:
        check_mode(t, mode)
    if mode != "gated-v2":
        return
    import numpy, sympy, yaml, requests
    from .sast_scanner import FastSastScanner

    if FastSastScanner()._real_run_all is None:
        raise RuntimeError("Missing ReaL detector")
    rows = training_rows()
    for t in tasks:
        row = rows[t.task_id]
        if (
            t.cwe_id != "CWE-" + row["CWE_ID"]
            or fixture(row, "capability") != t.unit_tests
        ):
            raise ValueError("V2 fixture mismatch: " + t.task_id)
        if t.metadata["verifier"] == "dynamic":
            private_tests(t.task_id)
