#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
mkdir -p results
export DS1214_ROOT="$(dirname "$PWD")"
export PYTHONPATH="$DS1214_ROOT:$PWD/hf-deps"
export HF_XET_HIGH_PERFORMANCE=1 HF_XET_CHUNK_CACHE_SIZE_BYTES=0 HF_HUB_DISABLE_PROGRESS_BARS=1
unset PYTHONOPTIMIZE
if [[ ! -e hf-deps/.installed ]]; then
  echo '正在安装下载工具…'
  python3 -m pip install --disable-pip-version-check --no-cache-dir --upgrade --target "$PWD/hf-deps" \
    'huggingface_hub==1.15.0' 'hf-xet==1.5.0' 'psutil==7.2.2' >results/install.log 2>&1 || {
      tail -n 20 results/install.log >&2
      exit 1
    }
  touch hf-deps/.installed
fi

# Keep the one-time model conversion independent of the notebook connection.
log=results/bootstrap.log
touch "$log"
start=$(( $(stat -c %s "$log") + 1 ))
nohup setsid flock -n -o results/bootstrap.lock python3 -Bu -m runtime.deploy >>"$log" 2>&1 </dev/null &
job=$!
tail --pid="$job" -c "+$start" -f "$log" | awk '/^\[ *[0-9.]+ s\]|^已校验|^服务已在运行/ {print; fflush()}'
if ! wait "$job"; then
  tail -n 20 "$log" >&2
  echo "启动失败或部署仍在进行。查看 $PWD/$log 及 results/ 下的启动日志。" >&2
  exit 1
fi
