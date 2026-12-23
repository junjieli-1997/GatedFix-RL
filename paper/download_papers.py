#!/usr/bin/env python3
"""Download related Agentic RL / RL for Vulnerability Repair & Code Security papers from arXiv."""

import os
import time
import urllib.request
import urllib.error

PAPERS = [
    ("ReaL_2505.22704.pdf", "2505.22704"),
    ("SecureCodeRL_2601.01184.pdf", "2601.01184"),
    ("PurpCode_2507.19060.pdf", "2507.19060"),
    ("SecCoderX_2602.07422.pdf", "2602.07422"),
    ("SRCode_Vul2Safe_2602.23407.pdf", "2602.23407"),
    ("FALCON_2610.25916.pdf", "2610.25916"),
    ("Vul-R2_2510.05480.pdf", "2510.05480"),
    ("SeCuRepair_2510.01002.pdf", "2510.01002"),
    ("SignalReshaping_GRPO_2605.07276.pdf", "2605.07276"),
    ("VulAgentRL_2607.26656.pdf", "2607.26656"),
    ("Repair-R1_2507.22853.pdf", "2507.22853"),
    ("SecRepair_2401.07031.pdf", "2401.07031"),
    ("R2Vul_2504.04699.pdf", "2504.04699"),
    ("VULPO_2511.11896.pdf", "2511.11896"),
]

OUT_DIR = os.path.dirname(os.path.abspath(__file__))


def download_one(filename: str, arxiv_id: str) -> tuple[str, str]:
    out_path = os.path.join(OUT_DIR, filename)
    if os.path.exists(out_path) and os.path.getsize(out_path) > 10000:
        with open(out_path, "rb") as f:
            if f.read(4) == b"%PDF":
                return filename, f"SKIP (already exists, {os.path.getsize(out_path)} bytes)"

    url = f"https://arxiv.org/pdf/{arxiv_id}.pdf"
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "Mozilla/5.0 (compatible; AcademicPaperCollector/1.0)"},
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = resp.read()
        if not data.startswith(b"%PDF"):
            return filename, f"FAIL (not a PDF, got {len(data)} bytes)"
        with open(out_path, "wb") as f:
            f.write(data)
        return filename, f"OK ({len(data) / 1024:.1f} KB)"
    except Exception as e:
        return filename, f"ERROR ({e})"


def main() -> None:
    ok = 0
    for filename, arxiv_id in PAPERS:
        name, status = download_one(filename, arxiv_id)
        print(f"{arxiv_id:12s} | {name:38s} | {status}")
        if status.startswith(("OK", "SKIP")):
            ok += 1
        time.sleep(1.0)
    print(f"\nDone: {ok}/{len(PAPERS)} PDFs downloaded to {OUT_DIR}")


if __name__ == "__main__":
    main()
