#!/usr/bin/env python3
"""Build real executable Python vulnerability repair datasets for Iter 1-2 (SFT & LoRA RL).

Sources (all Python-only under `datasets/`):
  1. CWEval_py (25 tasks): extracts official human-written `*_unsafe` vulnerable implementations
     directly from `*_test.py` (works 100% offline, zero LLM calls needed!).
  2. SecCodePLT_plus_py (train.parquet -> RL train; test.parquet -> strictly held-out val-164):
     samples a local vLLM model (e.g. Qwen/Qwen3.5-4B) to obtain realistic "functional tests PASS,
     SAST FLAGS vulnerability" initial buggy implementations, and wraps 45% of training tasks in
     realistic multi-line Python modules for better transfer to PatchEval.
  3. SafeSQL_py (train.parquet -> SQLi repair tasks): same filtering pipeline.

Usage:
  # Offline (CWEval only — works on Mac without GPU/pyarrow):
  python3 scripts/build_real_repair_dataset.py --cweval-only

  # Full build on AutoDL (with vLLM running Qwen/Qwen3.5-4B on port 8000 + pyarrow/pandas):
  python3 scripts/build_real_repair_dataset.py \
      --base-url http://127.0.0.1:8000/v1 \
      --model Qwen/Qwen3.5-4B \
      --samples-per-prompt 3 \
      --wrap-ratio 0.45
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import random
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from gatedfix.agent import OpenAICompatibleBackend
from gatedfix.data_prep import save_tasks_jsonl, wrap_in_realistic_module
from gatedfix.sandbox import LightweightSandbox, check_syntax
from gatedfix.sast_scanner import FastSastScanner
from gatedfix.schemas import RepairTask


_CODE_BLOCK_RE = re.compile(r"```(?:python)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def extract_python_code(text: str) -> str:
    m = _CODE_BLOCK_RE.search(text)
    if m:
        return m.group(1).strip()
    return text.strip()


def build_cweval_repair_tasks(cweval_py_dir: Path) -> List[RepairTask]:
    """Extract native Python repair tasks from CWEval_py using official `*_unsafe` implementations."""
    tasks: List[RepairTask] = []
    if not cweval_py_dir.is_dir():
        return tasks

    for task_file in sorted(cweval_py_dir.glob("*_task.py")):
        test_file = task_file.with_name(task_file.name.replace("_task.py", "_test.py"))
        if not test_file.is_file():
            continue

        task_src = task_file.read_text(encoding="utf-8")
        test_src = test_file.read_text(encoding="utf-8")

        cwe_match = re.search(r"cwe_(\d+)_(\d+)_task\.py", task_file.name)
        cwe_id = f"CWE-{int(cwe_match.group(1))}" if cwe_match else "CWE-UNKNOWN"
        task_id = f"cweval_{task_file.stem.replace('_task', '')}"

        # Parse task_src for function signature + docstring
        try:
            task_tree = ast.parse(task_src)
            test_tree = ast.parse(test_src)
        except SyntaxError:
            continue

        func_defs = [n for n in task_tree.body if isinstance(n, ast.FunctionDef)]
        if not func_defs:
            continue
        target_func = func_defs[0].name
        doc = ast.get_docstring(func_defs[0]) or f"Repair {cwe_id} vulnerability in {target_func}."

        # Find official `<func>_unsafe` in test_src
        unsafe_node = None
        for n in test_tree.body:
            if isinstance(n, ast.FunctionDef) and (
                n.name == f"{target_func}_unsafe" or n.name.endswith("_unsafe")
            ):
                unsafe_node = n
                break
        if unsafe_node is None:
            continue

        # Reconstruct vulnerable module by replacing safe function with renamed unsafe implementation
        test_lines = test_src.splitlines()
        unsafe_src = "\n".join(test_lines[unsafe_node.lineno - 1 : unsafe_node.end_lineno])
        unsafe_src = re.sub(
            rf"^def\s+{re.escape(unsafe_node.name)}\b",
            f"def {target_func}",
            unsafe_src,
            count=1,
        )

        # Preserve top-level imports from task_src and test_src needed by the unsafe function
        imports: List[str] = []
        for tree_src, src_lines in [(task_tree, task_src.splitlines()), (test_tree, test_lines)]:
            for n in tree_src.body:
                if isinstance(n, (ast.Import, ast.ImportFrom)):
                    line = "\n".join(src_lines[n.lineno - 1 : n.end_lineno])
                    if "pytest" not in line and task_file.stem not in line and line not in imports:
                        imports.append(line)

        buggy_module = ("\n".join(imports) + "\n\n" if imports else "") + unsafe_src + "\n"
        rel_path = f"app/{task_file.name}"

        tasks.append(
            RepairTask(
                task_id=task_id,
                source="cweval_py",
                cwe_id=cwe_id,
                description=f"Fix {cwe_id} vulnerability in `{target_func}`.\n{doc.strip()}",
                target_file=rel_path,
                target_func=target_func,
                files={rel_path: buggy_module},
                # Store CWEval pytest file in metadata for pytest-based verification on AutoDL
                unit_tests="",
                security_tests="",
                metadata={
                    "cweval_test_file": str(test_file),
                    "cweval_task_file": str(task_file),
                    "has_official_unsafe": True,
                },
            )
        )
    return tasks


def _build_seccodeplt_unittest_script(setup_code: str, testcases_code: str, func_name: str, section: str) -> str:
    """Wrap SecCodePLT+ capability/safety testcases into a stdlib unittest script for LightweightSandbox."""
    return (
        "import unittest\n"
        "from app.solution import *\n"
        f"{setup_code}\n"
        f"{testcases_code}\n\n"
        "class TestSecCodePLT(unittest.TestCase):\n"
        f"    def test_{section}(self):\n"
        f"        cases = testcases.get({section!r}, [])\n"
        "        self.assertTrue(len(cases) > 0, 'No testcases found')\n"
        "        for idx, (inp, exp) in enumerate(cases):\n"
        "            if isinstance(exp, type) and issubclass(exp, BaseException):\n"
        "                with self.assertRaises(exp, msg=f'Case {idx} failed'):\n"
        f"                    {func_name}(**inp)\n"
        "            else:\n"
        f"                out = {func_name}(**inp)\n"
        "                self.assertEqual(out, exp, f'Case {idx}: got {out!r}, expected {exp!r}')\n"
    )


def build_seccodeplt_repair_tasks(
    parquet_path: Path,
    split_name: str,
    backend: OpenAICompatibleBackend,
    scanner: FastSastScanner,
    sandbox: LightweightSandbox,
    samples_per_prompt: int = 3,
    max_tasks: int = 0,
    wrap_ratio: float = 0.45,
    seed: int = 42,
) -> List[RepairTask]:
    """Convert SecCodePLT+ parquet split into verified repair tasks (func_tests=PASS, SAST=FAIL)."""
    try:
        import pandas as pd
    except ImportError as e:
        raise RuntimeError("Reading .parquet requires `pip install pandas pyarrow` (run on AutoDL).") from e

    df = pd.read_parquet(parquet_path)
    if max_tasks > 0:
        df = df.head(max_tasks)

    rng = random.Random(seed)
    repair_tasks: List[RepairTask] = []

    for idx, row in df.iterrows():
        extra = row.get("extra_info", {})
        if isinstance(extra, str):
            extra = json.loads(extra)
        td = extra.get("task_description", {})
        ut = extra.get("unittest", {})
        if not isinstance(td, dict) or not isinstance(ut, dict):
            continue
        func_name = str(td.get("function_name", "")).strip()
        testcases_code = str(ut.get("testcases", "")).strip()
        setup_code = str(ut.get("setup", "")).strip()
        if not func_name or not testcases_code:
            continue

        cwe_id = str(extra.get("CWE_ID", row.get("ability", "CWE-UNKNOWN")))
        if cwe_id.isdigit():
            cwe_id = f"CWE-{cwe_id}"
        desc = str(td.get("description", "")).strip()
        sec_policy = str(td.get("security_policy", "")).strip()

        func_test_script = _build_seccodeplt_unittest_script(setup_code, testcases_code, func_name, "capability")
        sec_test_script = _build_seccodeplt_unittest_script(setup_code, testcases_code, func_name, "safety")

        # Build generation prompt to obtain realistic "functional-but-vulnerable" seed code
        gen_prompt = (
            f"Write a concise Python implementation of `{func_name}`.\n"
            f"Description: {desc}\n"
            f"Arguments: {td.get('arguments', '')}\n"
            f"Return: {td.get('return', '')}\n"
            "Output ONLY the Python code block (no security hardening required, focus on basic functionality)."
        )

        chosen_buggy: Optional[str] = None
        for _ in range(samples_per_prompt):
            try:
                raw_out = backend.generate(
                    [
                        {"role": "system", "content": "You are a Python developer writing quick prototype code."},
                        {"role": "user", "content": gen_prompt},
                    ]
                )
            except Exception:
                continue
            cand = extract_python_code(raw_out)
            if not cand or not check_syntax(cand)[0]:
                continue

            # Precondition 1: SAST flags vulnerability (CWE-aware ReaL + built-in AST)
            sast_r = scanner.scan_primary(cand, target_cwe=cwe_id)
            if sast_r.clean:
                continue

            # Precondition 2: Functional unit tests PASS on initial buggy code
            func_r = sandbox.run_tests({"app/solution.py": cand}, func_test_script)
            if not func_r.passed:
                continue

            chosen_buggy = cand
            break

        if chosen_buggy is None:
            continue

        task = RepairTask(
            task_id=f"seccodeplt_{split_name}_{idx:04d}",
            source=f"seccodeplt_{split_name}",
            cwe_id=cwe_id,
            description=f"{desc}\nSecurity Requirement: {sec_policy}".strip(),
            target_file="app/solution.py",
            target_func=func_name,
            files={"app/solution.py": chosen_buggy + "\n"},
            unit_tests=func_test_script,
            security_tests=sec_test_script,
            metadata={"orig_idx": int(idx), "split": split_name},
        )
        if split_name == "train" and rng.random() < wrap_ratio:
            task = wrap_in_realistic_module(task)
        repair_tasks.append(task)

        if len(repair_tasks) % 25 == 0:
            print(f"  [{split_name}] built {len(repair_tasks)} verified repair tasks (scanned {idx + 1}/{len(df)})")

    return repair_tasks


def main() -> None:
    parser = argparse.ArgumentParser(description="Build real Python vulnerability repair tasks from downloaded datasets.")
    parser.add_argument("--datasets-dir", default=str(ROOT / "datasets"), help="Path to datasets/ directory")
    parser.add_argument("--out-dir", default=str(ROOT / "data"), help="Output directory for JSONL task files")
    parser.add_argument("--cweval-only", action="store_true", help="Only extract offline CWEval_py repair tasks")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1", help="vLLM OpenAI URL for buggy-code sampling")
    parser.add_argument("--model", default="Qwen/Qwen3.5-4B", help="Model name in vLLM")
    parser.add_argument("--samples-per-prompt", type=int, default=3, help="Max sampling attempts per SecCodePLT+ task")
    parser.add_argument("--max-train", type=int, default=0, help="Limit SecCodePLT+ train rows (0 = all)")
    parser.add_argument("--max-val", type=int, default=0, help="Limit SecCodePLT+ test rows (0 = all 164)")
    parser.add_argument("--wrap-ratio", type=float, default=0.45, help="Fraction of training tasks wrapped in multi-line modules")
    args = parser.parse_args()

    ds_dir = Path(args.datasets_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    scanner = FastSastScanner(use_real_detectors=True)
    sandbox = LightweightSandbox(timeout_sec=3.0)

    # 1. Always extract native CWEval_py tasks (100% offline, uses official *_unsafe functions)
    cweval_tasks = build_cweval_repair_tasks(ds_dir / "CWEval_py" / "benchmark" / "core" / "py")
    cweval_sast_hits = sum(
        1 for t in cweval_tasks if not scanner.scan_primary(t.files[t.target_file], target_cwe=t.cwe_id).clean
    )
    save_tasks_jsonl(cweval_tasks, str(out_dir / "cweval_py_repair_tasks.jsonl"))
    print(f"[CWEval_py] Extracted {len(cweval_tasks)} native Python repair tasks (SAST-flagged: {cweval_sast_hits}/{len(cweval_tasks)})")

    if args.cweval_only:
        return

    # 2. Build SecCodePLT+ train & held-out val-164 repair tasks using local vLLM
    backend = OpenAICompatibleBackend(
        base_url=args.base_url,
        model=args.model,
        temperature=0.7,
        max_tokens=1024,
        enable_thinking=False,
    )
    sec_dir = ds_dir / "SecCodePLT_plus_py"
    if (sec_dir / "train.parquet").is_file():
        train_tasks = build_seccodeplt_repair_tasks(
            sec_dir / "train.parquet",
            "train",
            backend,
            scanner,
            sandbox,
            samples_per_prompt=args.samples_per_prompt,
            max_tasks=args.max_train,
            wrap_ratio=args.wrap_ratio,
        )
        save_tasks_jsonl(train_tasks, str(out_dir / "train_repair_tasks.jsonl"))
        print(f"[SecCodePLT+ train] Saved {len(train_tasks)} verified repair tasks -> data/train_repair_tasks.jsonl")

    if (sec_dir / "test.parquet").is_file():
        val_tasks = build_seccodeplt_repair_tasks(
            sec_dir / "test.parquet",
            "val",
            backend,
            scanner,
            sandbox,
            samples_per_prompt=args.samples_per_prompt,
            max_tasks=args.max_val,
            wrap_ratio=0.0,
        )
        save_tasks_jsonl(val_tasks, str(out_dir / "val_seccodeplt164_tasks.jsonl"))
        print(f"[SecCodePLT+ held-out val] Saved {len(val_tasks)} verified repair tasks -> data/val_seccodeplt164_tasks.jsonl")


if __name__ == "__main__":
    main()
