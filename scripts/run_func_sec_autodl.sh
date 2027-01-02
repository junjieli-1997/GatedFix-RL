#!/usr/bin/env bash
# Single GPU, two sequential local vLLM servers. Does not stop unrelated processes.
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=0 USE_HUB_KERNELS=0 HF_HUB_OFFLINE=1
ROOT=/root/autodl-fs
SPLIT=${SPLIT:-validation}
: "${M1_V2:?Set M1_V2 to the merged model directory}"
OUT="$ROOT/runs/$(basename "$M1_V2")-$SPLIT"
export no_proxy="127.0.0.1,localhost${no_proxy:+,$no_proxy}"
command -v curl >/dev/null
command -v vllm >/dev/null
test "$(findmnt -n -o FSTYPE -T "$ROOT")" = fuse.autofs || { echo "Check shared disk"; exit 1; }
mkdir -p "$OUT"
python scripts/eval_func_sec.py --split "$SPLIT" check
nvidia-smi
python -c 'import torch; free,total=torch.cuda.mem_get_info(); assert free >= total*0.85, "Free the GPU before starting vLLM"'
for path in "$M1_V2" "$ROOT/models/Qwen3.5-4B"; do
  for name in config.json tokenizer.json preprocessor_config.json video_preprocessor_config.json; do
    test -s "$path/$name" || { echo "Missing $path/$name"; exit 1; }
  done
done

server=
stop_server() {
  if [[ -n "$server" ]]; then
    kill -TERM "$server" 2>/dev/null || true
    wait "$server" || true
    server=
  fi
}
trap stop_server EXIT
trap 'exit 130' INT TERM
run_model() {
  local role=$1 path=$2 model=$3 log="$OUT/$1.vllm.log"
  # Ask the OS for a free loopback port for each service. A failed HTTP
  # probe on an old vLLM server does not mean its socket has been released.
  local port url
  port=$(python -c 'import socket
with socket.socket() as s:
    s.bind(("127.0.0.1", 0))
    print(s.getsockname()[1])')
  url="http://127.0.0.1:$port/v1"
  echo "Loading $model from $path at $url. See $log"
  vllm serve "$path" --served-model-name "$model" --host 127.0.0.1 --port "$port" \
    --dtype bfloat16 --max-model-len 24576 --gpu-memory-utilization 0.85 \
    --reasoning-parser qwen3 >>"$log" 2>&1 &
  server=$!
  local deadline=$((SECONDS + 900))
  while true; do
    if ! kill -0 "$server" 2>/dev/null || (( SECONDS >= deadline )); then
      tail -n 30 "$log"
      exit 1
    fi
    if curl -fsS --max-time 3 "$url/models" >/dev/null 2>&1; then
      break
    fi
    sleep 5
  done
  python -u scripts/eval_func_sec.py --split "$SPLIT" infer --role "$role" --base-url "$url" --out "$OUT"
  stop_server
}

run_model m1 "$M1_V2" M1-V2
run_model m05 "$ROOT/models/Qwen3.5-4B" Qwen/Qwen3.5-4B
echo "PAIR_READY $OUT"
