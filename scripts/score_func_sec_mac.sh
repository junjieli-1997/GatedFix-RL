#!/usr/bin/env bash
# Optionally fetch predictions, then grade on the Mac. Never send tests to the model.
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$PATH:/Applications/Docker.app/Contents/Resources/bin"
OUT=outputs/func_sec_164_akvaQe
VENV=.venv/func-sec
IMAGE=gatedfix-verifier:1
if [[ ${1:-} == --fetch ]]; then
  shift
  mkdir -p "$OUT"
  IN=$(mktemp -d)
  echo "本次下载到 $IN"
  for name in m1 m05; do
    scp -o ForwardAgent=no "autodl:/root/autodl-fs/runs/func-sec-164-akvaQe/$name.json" "$IN/"
    if test -e "$OUT/$name.json"; then
      cmp "$IN/$name.json" "$OUT/$name.json"
    else
      cp "$IN/$name.json" "$OUT/"
    fi
  done
fi
docker info >/dev/null || { echo 'Start Docker Desktop first'; exit 1; }
if [[ ! -x "$VENV/bin/python" ]]; then
  python3.13 -m venv "$VENV"
fi
if ! "$VENV/bin/python" -c 'import pyarrow.parquet' 2>/dev/null; then
  "$VENV/bin/python" -m pip install pyarrow
fi
if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
  docker build -t "$IMAGE" - < docker/func-sec.Dockerfile
fi
"$VENV/bin/python" scripts/eval_func_sec.py score --out "$OUT" --image "$IMAGE" "$@"
