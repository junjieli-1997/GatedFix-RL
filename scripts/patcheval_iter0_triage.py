#!/usr/bin/env python3
"""Iter 0 CLI tool: PatchEval-Verified Python filtering, SAST triage, and Docker extraction plan.

Usage (on CPU Docker machine after cloning https://github.com/bytedance/PatchEval):
  python3 scripts/patcheval_iter0_triage.py \
      --dataset /path/to/PatchEval/patcheval/datasets/patcheval_verified.json \
      --out data/patcheval_py_triage.json \
      --emit-extract-sh scripts/extract_patcheval_py.sh
"""

from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from gatedfix.data_prep import triage_patcheval_json


EXTRACT_SCRIPT_HEADER = """\
#!/usr/bin/env bash
# Auto-generated Iter 0 helper: pull PatchEval Python images and extract clean source repos
# (stripping .git, fix-run.sh, fix.patch, and PoC artifacts to prevent leakage).
set -euo pipefail

OUT_DIR="${1:-./patcheval_py_repos}"
mkdir -p "$OUT_DIR"

"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Triage PatchEval-Verified Python subset for Iter 0.")
    parser.add_argument("--dataset", required=True, help="Path to patcheval_verified.json")
    parser.add_argument("--extracted-dir", default=None, help="Optional dir of extracted repos for SAST triage")
    parser.add_argument("--out", default="data/patcheval_py_triage.json", help="Output summary JSON path")
    parser.add_argument("--emit-extract-sh", default=None, help="Optional path to write Docker extract bash script")
    args = parser.parse_args()

    summary = triage_patcheval_json(args.dataset, extracted_repos_dir=args.extracted_dir)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"Total PatchEval-Verified records : {summary['total_records']}")
    print(f"Python subset (N_py)             : {summary['n_python']}")
    print(f"Top CWEs                         : {list(summary['cwe_distribution'].items())[:10]}")
    if args.extracted_dir:
        print(f"SAST-Detectable                  : {summary['sast_detectable_count']}")
        print(f"SAST-Blind                       : {summary['sast_blind_count']}")
    print(f"Saved triage report to           : {args.out}")

    if args.emit_extract_sh:
        lines = [EXTRACT_SCRIPT_HEADER]
        for cve in summary["python_cves"]:
            img_tag = cve.lower()
            lines.append(
                f'echo "Pulling & extracting {cve}..."\n'
                f'docker pull ghcr.io/patcheval-cve/patcheval-cve:{img_tag}\n'
                f'CID=$(docker create ghcr.io/patcheval-cve/patcheval-cve:{img_tag})\n'
                f'mkdir -p "$OUT_DIR/{cve}"\n'
                f'docker cp "$CID:/workspace/." "$OUT_DIR/{cve}/"\n'
                f'docker rm -f "$CID" >/dev/null\n'
                f'rm -rf "$OUT_DIR/{cve}/.git" "$OUT_DIR/{cve}/fix-run.sh" "$OUT_DIR/{cve}/fix.patch" "$OUT_DIR/{cve}"/*poc* "$OUT_DIR/{cve}"/*exploit* 2>/dev/null || true\n'
            )
        lines.append('tar -cf "${OUT_DIR}.tar" "$OUT_DIR" && echo "Archived clean repos to ${OUT_DIR}.tar"\n')
        with open(args.emit_extract_sh, "w", encoding="utf-8") as sf:
            sf.write("\n".join(lines))
        os.chmod(args.emit_extract_sh, 0o755)
        print(f"Generated Docker extraction script: {args.emit_extract_sh}")


if __name__ == "__main__":
    main()
