#!/usr/bin/env bash
# Run on AutoDL in the gatedfix environment. Never overwrite an earlier run.
set -euo pipefail
cd "$(dirname "$0")/.."
stage=${1:-check}
[[ "$stage" == check || "$stage" == train ]] || { echo 'usage: bash scripts/run_sft_v2.sh check|train' >&2; exit 2; }
export USE_HUB_KERNELS=0 HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
base=/root/autodl-fs/models/Qwen3.5-4B
data=data/sft_v2_100.jsonl
test "$(findmnt -n -o FSTYPE -T /root/autodl-fs)" = fuse.autofs
test -s "$base/config.json"
git rev-parse HEAD
df -h /root/autodl-fs /root/autodl-tmp
nvidia-smi
python -c 'import torch, transformers, peft, pyarrow; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(); print(torch.__version__, transformers.__version__, peft.__version__, pyarrow.__version__)'
python scripts/split_sec_v2.py
python scripts/train_sft.py --check-data --data "$data"
python scripts/train_sft.py --check-tokenizer --model "$base" --data "$data" --max-length 6144
if [[ "$stage" == check ]]; then exit 0; fi
run=$(mktemp -d /root/autodl-tmp/sft-v2-XXXXXX)
merged="/root/autodl-fs/models/M1-V2-${run##*-}"
backup="/root/autodl-fs/runs/$(basename "$run")"
test ! -e "$merged" && test ! -e "$backup" || exit 1
printf 'RUN=%s\nM1_V2=%s\n' "$run" "$merged" | tee "$run/paths.txt"
git rev-parse HEAD > "$run/commit.txt"
python -m pip freeze > "$run/packages.txt"
sha256sum data/seccodeplt_v2_ids.json "$data" data/rl_v2_500.jsonl > "$run/checksums.txt"
python -u scripts/train_sft.py --train --model "$base" --data "$data" --out "$run/train" \
  --epochs 1 --rank 64 --lr 3e-5 --accum 16 --seed 42 --max-length 6144 2>&1 | tee "$run/train.log"
test "$(grep -c '^epoch=' "$run/train.log")" -eq 28
test -s "$run/train/adapter/adapter_model.safetensors"
mkdir -p /root/autodl-fs/runs
cp -R "$run" "$backup"
cmp "$run/train/adapter/adapter_model.safetensors" "$backup/train/adapter/adapter_model.safetensors"
python scripts/train_sft.py --model "$base" --merge-adapter "$run/train/adapter" --out "$merged"
test -s "$merged/config.json"
python scripts/train_sft.py --check-tokenizer --model "$merged" --data "$data" --max-length 6144
printf 'SFT_V2_DONE model=%s backup=%s\n' "$merged" "$backup"
