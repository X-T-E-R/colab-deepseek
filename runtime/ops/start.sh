#!/usr/bin/env bash
set -euo pipefail
umask 077
tag=${1:?run name}
[[ $tag =~ ^[a-z0-9-]+$ ]]
out="$PWD/results/$tag"
mkdir "$out"
pack="$PWD/1214.basalt"
export BASALT_ENGRAM_FILE=$PWD/table.ssd BASALT_ENGRAM_LAYOUT=$PWD/layout.txt BASALT_ENGRAM_LAZY_OPEN=1
export BASALT_DS1214_SHARDS=$PWD/shards/DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00001-of-00006.gguf
export PYTHONDONTWRITEBYTECODE=1
# The downloader's PyYAML must not shadow the version pinned by Basalt's uv.lock.
unset PYTHONPATH
PYTHONPATH=src/tools src/.venv/bin/python -B - "$out" <<'PY'
from pathlib import Path
import os, sys, json, psutil
from model_file import ModelFile
from gguf_reader import GGUFFile
from ops.hybrid import SHA, SIZE, active_layout
p = Path('1214.basalt')
marker = json.loads(Path('1214.basalt.rank2.json').read_text())
assert marker['status']=='applied' and marker['projections']==80
m = ModelFile(str(p),one_file=True)
assert marker['gguf']==m.sections['gguf'][2].hex()
assert not any(c.laddr.port == 18366 and c.status=='LISTEN' for c in psutil.net_connections())
first = Path(os.environ['BASALT_DS1214_SHARDS'])
first.parent.mkdir(exist_ok=True)
paths = sorted(Path('../gguf').absolute().glob('*.gguf'))
assert len(paths)==6 and paths[0].name == first.name
info = GGUFFile(paths[0])
assert len(info.tensors) == 0
# Tensor-free metadata shard ends three bytes before Basalt's aligned data_start.
first.write_bytes(paths[0].read_bytes().ljust(info.data_start, b'\0'))
for path in paths[1:]:
    target = first.with_name(path.name)
    if not target.is_symlink():
        target.symlink_to(path)
    assert path.samefile(target)
inputs = []
for path in paths[:5]:
    path = path.resolve()
    source = json.loads(Path(str(path)+'.lfs-verified.json').read_text())
    st = path.stat()
    assert (st.st_ino,st.st_size,st.st_mtime_ns)==(source['ino'],source['size'],source['mtime_ns']) and source['mode']=='sha256'
    inputs.append(source)
receipt = json.loads(Path('hybrid.json').read_text())
assert receipt['sha256'] == SHA and Path('table.ssd').stat().st_size == SIZE
active_layout(receipt)
out=Path(sys.argv[1]);(out/'sources.json').write_text(json.dumps(inputs,indent=2))
PY
common=(--gpu 0 --max-context 524288 --kv fp8 --ple-io direct --spec 6 --draft-experts 64 --max-running 3 --vram-reserve-mib 450)
cd src
bin/basalt --model "$pack" --serve "${common[@]}" --gpu-plan >"$out/plan.json"
.venv/bin/python -B - "$out/plan.json" <<'PY'
import json, sys
p=json.load(open(sys.argv[1]))
if p.get('lossy') or p['error'] or not p['memory'] or p['memory']['verdict'] != 'ram':
    raise ValueError(p)
PY
sha256sum bin/basalt > "$out/bin.sha256"
cp "$BASALT_ENGRAM_LAYOUT" "$out/layout.txt"
cmd=(bin/basalt serve "$pack" --alias ds1214 --host 127.0.0.1 --port 18366 --health-loading 503 --vision dynamic --temperature 1 --top-p 1 --top-k 20 --totals-file "$out/totals.json" "${common[@]}")
printf '%q ' "${cmd[@]}" > "$out/cmd.txt"
echo $$ > "$out/pid"
exec "${cmd[@]}" >"$out/server.log" 2>&1
