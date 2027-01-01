#!/usr/bin/env bash
# Run one stage per invocation. Use the same ROOT for both sampling variants.
set -euo pipefail
cd "$(dirname "$0")/.."
stage=${1:?usage: bash scripts/run_m3_pools.sh init|pool|pool-cwe|compare}
root=${RUN_ROOT:-/root/autodl-tmp/m3-pools}
export USE_HUB_KERNELS=0 HF_HUB_OFFLINE=1
common=(--model "${M1:-/root/autodl-fs/models/M1-akvaQe}"
        --tasks "${TASKS:-data/rl_train_tasks.jsonl}"
        --reward-mode gated --step-delta-weighting --group-size 4
        --temperature 0.7 --rollout-batch-size "${BATCH:-4}" --seed 42)
case "$stage" in
  init)
    python -u scripts/train_iter2_grpo_lora.py "${common[@]}" --out-dir "$root/init" --init-pools-only
    ;;
  pool|pool-cwe)
    test -s "$root/init/m1_pools.json" || { echo "Run init first" >&2; exit 1; }
    python -u scripts/train_iter2_grpo_lora.py "${common[@]}" --sampler "$stage" \
      --pool-seed "$root/init/m1_pools.json" --out-dir "$root/$stage" \
      --target-updates "${UPDATES:-10}" --steps "${ATTEMPTS:-30}" --save-every 5 \
      --target-groups 2 --candidate-cap 16 --max-groups "${GROUPS_CAP:-160}"
    ;;
  compare)
    python - "$root" <<'PY'
from pathlib import Path
import json, sys
root = Path(sys.argv[1])
for name in ("pool", "pool-cwe"):
    run = root / name
    s = json.loads((run / "run_summary.json").read_text())
    rows = list(map(json.loads, (run / "groups.jsonl").read_text().splitlines()))
    print(name, s["stop_reason"], "updates", s["updates"], "groups", len(rows),
          "trainable", f"{s['valid_groups']/len(rows):.1%}", "updates/h", round(s["updates_per_hour"], 2),
          "tokens", s["active_tokens"], "tasks", len({r["task_id"] for r in rows}),
          "CWEs", len({r["cwe"] for r in rows}), "peak GiB", s["global_peak_reserved_gib"])
PY
    ;;
  *) echo "Choose init, pool, pool-cwe or compare" >&2; exit 1 ;;
esac
