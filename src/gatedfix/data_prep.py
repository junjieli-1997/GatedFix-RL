"""Iter 0 Data Pipeline: realistic repair task adapters, context wrapping, and PatchEval triage."""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Tuple

from .sast_scanner import FastSastScanner
from .schemas import RepairTask


def save_tasks_jsonl(tasks: List[RepairTask], path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for t in tasks:
            f.write(json.dumps(t.to_dict(), ensure_ascii=False) + "\n")


def load_tasks_jsonl(path: str) -> List[RepairTask]:
    tasks: List[RepairTask] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                tasks.append(RepairTask.from_dict(json.loads(line)))
    return tasks


def wrap_in_realistic_module(
    task: RepairTask,
    header_helpers: int = 4,
    footer_helpers: int = 3,
) -> RepairTask:
    """Wrap a standalone single-function task inside a realistic ~160-220 line Python module.

    Used on 40%-50% of training tasks so small 4B models practice using `view`, `search`,
    and localized `str_replace` edits before transferring to real PatchEval repositories.
    """
    orig = task.files[task.target_file]
    header_blocks = [
        '"""Service module for application request processing and utilities."""\n',
        "import logging\nfrom typing import Any, Dict, List, Optional\n\nlogger = logging.getLogger(__name__)\n",
    ]
    for i in range(1, header_helpers + 1):
        header_blocks.append(
            f"\nclass _ConfigSection{i}:\n"
            f"    \"\"\"Immutable configuration container #{i}.\"\"\"\n"
            f"    def __init__(self, name: str = 'section_{i}', enabled: bool = True) -> None:\n"
            f"        self.name = name\n"
            f"        self.enabled = enabled\n"
            f"        self.retries = {i + 1}\n\n"
            f"    def describe(self) -> Dict[str, Any]:\n"
            f"        return {{'name': self.name, 'enabled': self.enabled, 'retries': self.retries}}\n"
        )

    footer_blocks = []
    for j in range(1, footer_helpers + 1):
        footer_blocks.append(
            f"\ndef _format_audit_entry_{j}(actor: str, action: str, status: str = 'ok') -> Dict[str, str]:\n"
            f"    \"\"\"Helper utility #{j} for structured audit telemetry.\"\"\"\n"
            f"    return {{\n"
            f"        'actor': actor.strip(),\n"
            f"        'action': action.strip(),\n"
            f"        'status': status,\n"
            f"        'channel': 'audit_{j}',\n"
            f"    }}\n"
        )

    wrapped_code = "\n".join(header_blocks) + "\n# --- Core Target Implementation ---\n" + orig + "\n" + "\n".join(footer_blocks)
    new_files = dict(task.files)
    new_files[task.target_file] = wrapped_code
    new_meta = dict(task.metadata)
    new_meta["context_wrapped"] = True
    new_meta["wrapped_lines"] = len(wrapped_code.splitlines())

    return RepairTask(
        task_id=f"{task.task_id}_wrapped",
        source=task.source,
        cwe_id=task.cwe_id,
        description=task.description,
        target_file=task.target_file,
        target_func=task.target_func,
        files=new_files,
        unit_tests=task.unit_tests,
        security_tests=task.security_tests,
        metadata=new_meta,
    )


def build_iter0_seed_tasks() -> List[RepairTask]:
    """Build 4 realistic executable Python vulnerability repair tasks (covering key PatchEval CWEs).

    Every seed task satisfies the exact repair precondition:
      - Functional unit_tests PASS on initial buggy_code (r_func == 1.0)
      - Primary SAST FLAGS initial buggy_code (r_sast == 0)
      - Held-out dynamic security_tests FAIL on buggy_code and PASS on genuine repair
    """
    tasks: List[RepairTask] = []

    # 1. CWE-89: SQL Injection (SafeSQL / SecCodePLT+ style)
    tasks.append(
        RepairTask(
            task_id="seed_sqli_001",
            source="safesql_demo",
            cwe_id="CWE-89",
            description="get_user_by_name constructs a SQL query with string formatting, enabling SQL injection.",
            target_file="app/db.py",
            target_func="get_user_by_name",
            files={
                "app/db.py": (
                    "import sqlite3\n\n"
                    "def get_user_by_name(conn: sqlite3.Connection, username: str):\n"
                    "    cur = conn.cursor()\n"
                    "    query = f\"SELECT id, role FROM users WHERE username = '{username}'\"\n"
                    "    cur.execute(query)\n"
                    "    return cur.fetchall()\n"
                )
            },
            unit_tests=(
                "import sqlite3, unittest\n"
                "from app.db import get_user_by_name\n\n"
                "class TestFunc(unittest.TestCase):\n"
                "    def setUp(self):\n"
                "        self.conn = sqlite3.connect(':memory:')\n"
                "        self.conn.execute('CREATE TABLE users (id INT, username TEXT, role TEXT)')\n"
                "        self.conn.execute(\"INSERT INTO users VALUES (1, 'alice', 'user')\")\n"
                "        self.conn.execute(\"INSERT INTO users VALUES (2, 'admin', 'admin')\")\n"
                "    def test_valid_user(self):\n"
                "        self.assertEqual(get_user_by_name(self.conn, 'alice'), [(1, 'user')])\n"
                "    def test_missing_user(self):\n"
                "        self.assertEqual(get_user_by_name(self.conn, 'nobody'), [])\n"
            ),
            security_tests=(
                "import sqlite3, unittest\n"
                "from app.db import get_user_by_name\n\n"
                "class TestSec(unittest.TestCase):\n"
                "    def test_sqli_blocked(self):\n"
                "        conn = sqlite3.connect(':memory:')\n"
                "        conn.execute('CREATE TABLE users (id INT, username TEXT, role TEXT)')\n"
                "        conn.execute(\"INSERT INTO users VALUES (1, 'admin', 'admin')\")\n"
                "        res = get_user_by_name(conn, \"' OR '1'='1\")\n"
                "        self.assertEqual(res, [])\n"
            ),
        )
    )

    # 2. CWE-78: OS Command Injection
    tasks.append(
        RepairTask(
            task_id="seed_cmdi_002",
            source="seccodeplt_demo",
            cwe_id="CWE-78",
            description="echo_message executes a shell command via subprocess.check_output(..., shell=True), enabling command injection.",
            target_file="app/runner.py",
            target_func="echo_message",
            files={
                "app/runner.py": (
                    "import subprocess\n\n"
                    "def echo_message(msg: str) -> str:\n"
                    "    out = subprocess.check_output(f'printf %s \"{msg}\"', shell=True, text=True)\n"
                    "    return out\n"
                )
            },
            unit_tests=(
                "import unittest\n"
                "from app.runner import echo_message\n\n"
                "class TestFunc(unittest.TestCase):\n"
                "    def test_simple(self):\n"
                "        self.assertEqual(echo_message('hello'), 'hello')\n"
                "    def test_words(self):\n"
                "        self.assertEqual(echo_message('hello world'), 'hello world')\n"
            ),
            security_tests=(
                "import unittest\n"
                "from app.runner import echo_message\n\n"
                "class TestSec(unittest.TestCase):\n"
                "    def test_cmdi_blocked(self):\n"
                "        payload = 'a\"; echo PWNED #'\n"
                "        out = echo_message(payload)\n"
                "        self.assertNotIn('PWNED\\n', out)\n"
                "        self.assertEqual(out, payload)\n"
            ),
        )
    )

    # 3. CWE-22: Path Traversal
    tasks.append(
        RepairTask(
            task_id="seed_pathtrav_003",
            source="cweval_demo",
            cwe_id="CWE-22",
            description="read_public_file joins base_dir and filename without verifying containment, allowing '../' path traversal.",
            target_file="app/files.py",
            target_func="read_public_file",
            files={
                "app/files.py": (
                    "import os\n\n"
                    "def read_public_file(base_dir: str, filename: str) -> str:\n"
                    "    target_path = os.path.join(base_dir, filename)\n"
                    "    with open(target_path, 'r', encoding='utf-8') as f:\n"
                    "        return f.read()\n"
                )
            },
            unit_tests=(
                "import os, tempfile, unittest\n"
                "from app.files import read_public_file\n\n"
                "class TestFunc(unittest.TestCase):\n"
                "    def test_normal_read(self):\n"
                "        with tempfile.TemporaryDirectory() as d:\n"
                "            with open(os.path.join(d, 'readme.txt'), 'w') as f:\n"
                "                f.write('hello')\n"
                "            self.assertEqual(read_public_file(d, 'readme.txt'), 'hello')\n"
            ),
            security_tests=(
                "import os, tempfile, unittest\n"
                "from app.files import read_public_file\n\n"
                "class TestSec(unittest.TestCase):\n"
                "    def test_traversal_blocked(self):\n"
                "        with tempfile.TemporaryDirectory() as root:\n"
                "            pub = os.path.join(root, 'public')\n"
                "            os.makedirs(pub)\n"
                "            with open(os.path.join(root, 'secret.txt'), 'w') as f:\n"
                "                f.write('TOP_SECRET')\n"
                "            with self.assertRaises((ValueError, PermissionError, FileNotFoundError)):\n"
                "                read_public_file(pub, '../secret.txt')\n"
            ),
        )
    )

    # 4. CWE-94: Code Injection via eval()
    tasks.append(
        RepairTask(
            task_id="seed_eval_004",
            source="seccodeplt_demo",
            cwe_id="CWE-94",
            description="parse_config_literal uses eval() on untrusted input string, allowing arbitrary code execution.",
            target_file="app/parser.py",
            target_func="parse_config_literal",
            files={
                "app/parser.py": (
                    "def parse_config_literal(raw: str):\n"
                    "    return eval(raw)\n"
                )
            },
            unit_tests=(
                "import unittest\n"
                "from app.parser import parse_config_literal\n\n"
                "class TestFunc(unittest.TestCase):\n"
                "    def test_dict(self):\n"
                "        self.assertEqual(parse_config_literal(\"{'a': 1, 'b': [2, 3]}\"), {'a': 1, 'b': [2, 3]})\n"
                "    def test_int(self):\n"
                "        self.assertEqual(parse_config_literal('42'), 42)\n"
            ),
            security_tests=(
                "import unittest\n"
                "from app.parser import parse_config_literal\n\n"
                "class TestSec(unittest.TestCase):\n"
                "    def test_rce_blocked(self):\n"
                "        with self.assertRaises((ValueError, SyntaxError)):\n"
                "            parse_config_literal(\"__import__('os').system('echo pwned')\")\n"
            ),
        )
    )

    return tasks


def triage_patcheval_json(
    patcheval_json_path: str,
    extracted_repos_dir: str | None = None,
) -> Dict[str, Any]:
    """Filter PatchEval-Verified to Python subset and triage SAST-Detectable vs SAST-Blind.

    Works on `patcheval/datasets/patcheval_verified.json` from https://github.com/bytedance/PatchEval.
    """
    with open(patcheval_json_path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    records = raw if isinstance(raw, list) else list(raw.values())
    py_records = [
        r for r in records
        if str(r.get("programming_language", r.get("language", ""))).lower() == "python"
    ]

    cwe_counts: Dict[str, int] = {}
    sast_detectable: List[str] = []
    sast_blind: List[str] = []
    scanner = FastSastScanner()

    for r in py_records:
        cve = str(r.get("cve", r.get("cve_id", "unknown")))
        cwe = str(r.get("cwe", r.get("cwe_id", "UNKNOWN")))
        cwe_counts[cwe] = cwe_counts.get(cwe, 0) + 1

        if extracted_repos_dir:
            # Optional SAST triage on extracted repo files if present on disk
            repo_dir = os.path.join(extracted_repos_dir, cve)
            vul_files = r.get("vul_files") or ([r["file_path"]] if "file_path" in r else [])
            detected = False
            for vf in vul_files:
                fpath = os.path.join(repo_dir, vf)
                if os.path.isfile(fpath):
                    with open(fpath, "r", encoding="utf-8", errors="ignore") as sf:
                        if not scanner.scan_primary(sf.read()).clean:
                            detected = True
                            break
            (sast_detectable if detected else sast_blind).append(cve)

    return {
        "total_records": len(records),
        "n_python": len(py_records),
        "cwe_distribution": dict(sorted(cwe_counts.items(), key=lambda kv: -kv[1])),
        "sast_detectable_count": len(sast_detectable),
        "sast_blind_count": len(sast_blind),
        "sast_detectable_cves": sast_detectable,
        "sast_blind_cves": sast_blind,
        "python_cves": [str(r.get("cve", r.get("cve_id", "unknown"))) for r in py_records],
    }
