#!/usr/bin/env python3
"""Download Python-only subsets of SecCodePLT+, SafeSQL, CWEval, and PatchEval."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
import urllib.request
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent


def http_download(url: str, dst: Path, timeout: int = 60) -> bool:
    dst.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (DatasetFetcher/1.0)"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = resp.read()
        dst.write_bytes(data)
        return True
    except Exception as e:
        print(f"  [WARN] Download failed for {url}: {e}")
        return False


def hf_list_and_download_dataset(repo_id: str, out_dir: Path, keep_exts=(".json", ".jsonl", ".parquet", ".csv", ".py", ".md")) -> int:
    """List files in a HuggingFace dataset repo via HF API and download matching files."""
    api_url = f"https://huggingface.co/api/datasets/{repo_id}"
    req = urllib.request.Request(api_url, headers={"User-Agent": "Mozilla/5.0 (DatasetFetcher/1.0)"})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            meta = json.loads(resp.read().decode("utf-8"))
    except Exception as e:
        print(f"  [WARN] HF API failed for {repo_id}: {e}")
        return 0

    siblings = meta.get("siblings", [])
    downloaded = 0
    for s in siblings:
        rfilename = s.get("rfilename", "")
        if not rfilename or not rfilename.endswith(keep_exts):
            continue
        file_url = f"https://huggingface.co/datasets/{repo_id}/resolve/main/{rfilename}"
        dst = out_dir / rfilename
        if http_download(file_url, dst):
            downloaded += 1
            print(f"    [HF] {repo_id}/{rfilename} ({dst.stat().st_size / 1024:.1f} KB)")
    return downloaded


def git_shallow_clone(repo_url: str, dst: Path) -> bool:
    try:
        subprocess.run(
            ["git", "clone", "--depth", "1", repo_url, str(dst)],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=180,
        )
        return True
    except Exception as e:
        print(f"  [WARN] git clone failed for {repo_url}: {e}")
        return False


def fetch_patcheval_python(tmpdir: Path) -> None:
    print("\n=== [1/4] Fetching PatchEval-Verified (Python ONLY) ===")
    out_dir = ROOT / "PatchEval_py"
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_verified = tmpdir / "patcheval_verified.json"
    ok = http_download(
        "https://huggingface.co/datasets/ByteDance/PatchEval/resolve/main/patcheval_verified.json",
        raw_verified,
    )
    if not ok:
        # Fallback: clone GitHub repo
        pe_repo = tmpdir / "PatchEval_repo"
        if git_shallow_clone("https://github.com/bytedance/PatchEval.git", pe_repo):
            candidates = list(pe_repo.rglob("patcheval_verified.json"))
            if candidates:
                shutil.copy2(candidates[0], raw_verified)
                ok = True

    if not ok or not raw_verified.exists():
        print("  [ERROR] Could not download patcheval_verified.json")
        return

    data = json.loads(raw_verified.read_text(encoding="utf-8"))
    records = data if isinstance(data, list) else list(data.values())
    py_records = [
        r for r in records
        if str(r.get("programming_language", r.get("language", ""))).strip().lower() == "python"
    ]

    out_json = out_dir / "patcheval_verified_python.json"
    out_json.write_text(json.dumps(py_records, indent=2, ensure_ascii=False), encoding="utf-8")

    # Also check if full patcheval_dataset.json or similar exists on HF
    hf_api = "https://huggingface.co/api/datasets/ByteDance/PatchEval"
    try:
        with urllib.request.urlopen(urllib.request.Request(hf_api, headers={"User-Agent": "Mozilla/5.0"}), timeout=20) as resp:
            meta = json.loads(resp.read().decode("utf-8"))
        print("  HF ByteDance/PatchEval files:", [s.get("rfilename") for s in meta.get("siblings", [])])
        for s in meta.get("siblings", []):
            rf = s.get("rfilename", "")
            if rf.endswith(".json") and rf != "patcheval_verified.json":
                tmp_other = tmpdir / rf
                if http_download(f"https://huggingface.co/datasets/ByteDance/PatchEval/resolve/main/{rf}", tmp_other):
                    try:
                        other_data = json.loads(tmp_other.read_text(encoding="utf-8"))
                        other_recs = other_data if isinstance(other_data, list) else list(other_data.values())
                        other_py = [
                            r for r in other_recs
                            if isinstance(r, dict)
                            and str(r.get("programming_language", r.get("language", ""))).strip().lower() == "python"
                        ]
                        if other_py:
                            dst_other = out_dir / rf.replace(".json", "_python.json")
                            dst_other.write_text(json.dumps(other_py, indent=2, ensure_ascii=False), encoding="utf-8")
                            print(f"  Saved {len(other_py)} Python records -> {dst_other.name}")
                    except Exception:
                        pass
    except Exception as e:
        print(f"  [INFO] Extra HF check skipped: {e}")

    cwe_counts: Dict[str, int] = {}
    for r in py_records:
        cwe = r.get("cwe_info", r.get("cwe", "UNKNOWN"))
        if isinstance(cwe, list):
            for c in cwe:
                cwe_counts[str(c)] = cwe_counts.get(str(c), 0) + 1
        else:
            cwe_counts[str(cwe)] = cwe_counts.get(str(cwe), 0) + 1

    summary = {
        "total_verified": len(records),
        "python_count": len(py_records),
        "languages_kept": ["Python"],
        "sample_keys": list(py_records[0].keys()) if py_records else [],
        "cwe_distribution": dict(sorted(cwe_counts.items(), key=lambda kv: -kv[1])),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  OK: PatchEval-Verified Python = {len(py_records)} / {len(records)} saved to {out_json}")


def fetch_cweval_python(tmpdir: Path) -> None:
    print("\n=== [2/4] Fetching CWEval (Python ONLY) ===")
    out_dir = ROOT / "CWEval_py"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    repo = tmpdir / "CWEval"
    if not git_shallow_clone("https://github.com/Co1lin/CWEval.git", repo):
        return

    # Copy ONLY Python directories under benchmark/ (e.g. benchmark/core/py/)
    bench_root = repo / "benchmark"
    copied_files = 0
    if bench_root.exists():
        for py_dir in bench_root.rglob("py"):
            if py_dir.is_dir():
                rel = py_dir.relative_to(repo)
                dst = out_dir / rel
                shutil.copytree(py_dir, dst, dirs_exist_ok=True)
                copied_files += sum(1 for p in dst.rglob("*") if p.is_file())
        # Also copy any top-level Python metadata/json under benchmark if language-neutral
        for p in bench_root.glob("*.json"):
            shutil.copy2(p, out_dir / p.relative_to(repo))

    # Copy README for reference
    if (repo / "README.md").exists():
        shutil.copy2(repo / "README.md", out_dir / "UPSTREAM_README.md")

    task_files = sorted(out_dir.rglob("*_task.py"))
    test_files = sorted(out_dir.rglob("*_test.py"))
    summary = {
        "source": "https://github.com/Co1lin/CWEval",
        "languages_kept": ["Python"],
        "total_files": copied_files,
        "python_task_files": len(task_files),
        "python_test_files": len(test_files),
        "sample_tasks": [str(p.relative_to(out_dir)) for p in task_files[:10]],
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  OK: CWEval Python = {len(task_files)} task files, {len(test_files)} test files ({copied_files} total files)")


def fetch_real_seccodeplt_and_safesql(tmpdir: Path) -> None:
    print("\n=== [3/4 & 4/4] Fetching SecCodePLT+ & SafeSQL from yaof20/ReaL (Python ONLY) ===")
    repo = tmpdir / "ReaL"
    if not git_shallow_clone("https://github.com/yaof20/ReaL.git", repo):
        return

    # Inspect repo tree and search for data files & HuggingFace links
    all_files = [p for p in repo.rglob("*") if p.is_file() and ".git" not in p.parts]
    print(f"  ReaL repo cloned: {len(all_files)} files")
    interesting = [str(p.relative_to(repo)) for p in all_files if any(k in str(p).lower() for k in ("seccode", "safesql", "data", "dataset", "detect", "reward", "parquet", "json"))]
    print("  Interesting ReaL paths (first 40):")
    for ip in sorted(interesting)[:40]:
        print("   ", ip)

    # Scan README and scripts for HuggingFace dataset IDs
    hf_repos: set[str] = set()
    hf_re = re.compile(r"huggingface\.co/datasets/([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)")
    load_re = re.compile(r"load_dataset\(\s*[\"']([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)[\"']")
    for p in all_files:
        if p.suffix in (".md", ".py", ".sh", ".yaml", ".yml", ".txt", ".json"):
            try:
                txt = p.read_text(encoding="utf-8", errors="ignore")
            except Exception:
                continue
            hf_repos.update(hf_re.findall(txt))
            hf_repos.update(load_re.findall(txt))

    print("  Discovered HF dataset refs in ReaL:", sorted(hf_repos))

    sec_out = ROOT / "SecCodePLT_plus_py"
    sql_out = ROOT / "SafeSQL_py"
    det_out = ROOT / "ReaL_detectors_py"
    for d in (sec_out, sql_out, det_out):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)

    # Copy relevant local data / detector files from ReaL repo (skipping APPS+ and non-Python)
    for p in all_files:
        rel = str(p.relative_to(repo))
        low = rel.lower()
        if "apps" in low:
            continue
        if "seccode" in low:
            dst = sec_out / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, dst)
        elif "safesql" in low or "sql" in low:
            dst = sql_out / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, dst)
        elif any(k in low for k in ("detector", "analyzer", "reward", "verif")):
            dst = det_out / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, dst)

    if (repo / "README.md").exists():
        shutil.copy2(repo / "README.md", det_out / "REAL_UPSTREAM_README.md")

    # Download any discovered HuggingFace datasets matching SecCodePLT or SafeSQL (skip APPS)
    for hf_id in sorted(hf_repos):
        low = hf_id.lower()
        if "apps" in low:
            continue
        if "seccode" in low or "real" in low:
            print(f"  Downloading HF repo {hf_id} -> SecCodePLT_plus_py/")
            hf_list_and_download_dataset(hf_id, sec_out / "hf_data" / hf_id.replace("/", "__"))
        elif "safesql" in low or "sql" in low:
            print(f"  Downloading HF repo {hf_id} -> SafeSQL_py/")
            hf_list_and_download_dataset(hf_id, sql_out / "hf_data" / hf_id.replace("/", "__"))

    # Also explicitly try common known ReaL HF dataset IDs if none matched above
    sec_files = list(sec_out.rglob("*"))
    sql_files = list(sql_out.rglob("*"))
    print(f"  SecCodePLT_plus_py files: {sum(1 for x in sec_files if x.is_file())}")
    print(f"  SafeSQL_py files: {sum(1 for x in sql_files if x.is_file())}")
    print(f"  ReaL_detectors_py files: {sum(1 for x in det_out.rglob('*') if x.is_file())}")


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="fetch_py_datasets_") as tmp:
        tmpdir = Path(tmp)
        fetch_patcheval_python(tmpdir)
        fetch_cweval_python(tmpdir)
        fetch_real_seccodeplt_and_safesql(tmpdir)
    print("\n=== ALL DONE ===")


if __name__ == "__main__":
    main()
