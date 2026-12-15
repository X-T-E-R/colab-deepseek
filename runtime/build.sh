#!/usr/bin/env bash
set -euo pipefail
rev=${1:?Basalt commit}
if [[ ! -e src ]]; then
  git init -q src
  git -C src remote add origin https://github.com/jesdga95/basalt.git
fi
cd src
[[ -d .git && $(git remote get-url origin) == https://github.com/jesdga95/basalt.git ]]
if ! git rev-parse --verify -q HEAD >/dev/null; then
  git fetch -q --no-tags --depth=380 origin "$rev"
  git switch --detach FETCH_HEAD
fi
[[ $(git rev-parse HEAD) == "$rev" ]]
git merge-base --is-ancestor 3aa548fcd HEAD
patches=(../ops/convert.patch ../ops/engine.patch)
if git diff --quiet HEAD; then
  git apply --whitespace=error "${patches[@]}"
fi
git apply --reverse --check "${patches[@]}"
git diff --check HEAD
for cuda in /usr/local/cuda-13.0 /usr/local/cuda; do
  if [[ -x "$cuda/bin/nvcc" ]]; then export PATH="$cuda/bin:$PATH"; break; fi
done
if command -v g++-13 >/dev/null; then export CC=gcc-13 CXX=g++-13 CUDAHOSTCXX="$(command -v g++-13)"; fi
if ! cmake --version 2>/dev/null | awk 'NR==1 {split($3,a,"."); ok=a[1]>3 || (a[1]==3 && a[2]>=24)} END {exit !ok}'; then
  python3 -m pip install --no-cache-dir --upgrade --target ../build-tools 'cmake==3.31.6'
  export PYTHONPATH="$PWD/../build-tools:$PYTHONPATH" PATH="$PWD/../build-tools/bin:$PATH"
fi
# Basalt's python_env target runs uv sync --locked --inexact, using the upstream uv.lock.
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBASALT_MODELS=deepseek41 -DBUILD_TESTING=OFF
cmake --build build --target python_env basalt basalt-vision -j 6
