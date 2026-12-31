#!/usr/bin/env bash
# Optionally fetch predictions, then grade on the Mac. Never send tests to the model.
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$PATH:/Applications/Docker.app/Contents/Resources/bin"
OUT=outputs/func_sec_164_akvaQe
VENV=.venv/func-sec
IMAGE=gatedfix-verifier:1
ensure_docker() {
  if ! command -v docker >/dev/null; then
    echo "未找到 docker，请确认 Docker Desktop 已安装到 /Applications。" >&2
    return 1
  fi
  if docker info >/dev/null 2>&1; then return 0; fi
  if [[ -n "${DOCKER_HOST:-}${DOCKER_CONTEXT:-}" || ! -d /Applications/Docker.app ]]; then
    docker context ls >&2
    echo "Docker 连接失败，请检查当前 Docker 配置和引擎状态。" >&2
    return 1
  fi
  echo "正在启动 Docker Desktop。首次启动时，请在 Mac 上完成初始化。"
  if ! open /Applications/Docker.app; then
    echo "请从访达的「应用程序」中打开 Docker，等引擎启动后再运行本脚本。" >&2
    return 1
  fi
  local deadline=$((SECONDS + 120))
  while (( SECONDS < deadline )); do
    if docker info >/dev/null 2>&1; then return 0; fi
    if [[ -S "$HOME/.docker/run/docker.sock" ]] &&
       docker --context desktop-linux info >/dev/null 2>&1; then
      export DOCKER_CONTEXT=desktop-linux
      return 0
    fi
    sleep 3
  done
  docker context ls >&2
  echo "等待 Docker 引擎超时，请检查 Docker Desktop 窗口，确认引擎启动后重试。" >&2
  return 1
}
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
ensure_docker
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
