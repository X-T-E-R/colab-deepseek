#!/usr/bin/env bash
set -euo pipefail
umask 077
base=${DS1214_ROOT:?}
cd "$base/runtime/src"
model="$base/runtime/1214.basalt"
cmd=(.venv/bin/python -Bu tools/convert/convert.py --g4-shards --gguf "$base"/gguf/*00001-of-00006.gguf
     --mmproj "$base/models/mmproj-BF16.gguf" --dspark "$base/models/dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf"
     --name DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS --out "$model")
"${cmd[@]}" --dry-run
"${cmd[@]}"
PYTHONPATH=tools .venv/bin/python -B - "$model" <<'PY'
import collections, json, sys
from pathlib import Path
from model_file import ModelFile, verify_all
m = ModelFile(sys.argv[1], one_file=True)
errors = verify_all(sys.argv[1])
if errors:
    raise ValueError(errors)
meta = json.loads(m.read('meta'))
projections = collections.Counter(x['type'] for n,x in meta['tensors'].items() if n.endswith(('attn_output_b.weight','ffn_down_shexp.weight')))
assert sum(projections.values()) == 80
assert meta['engram']['rows'] == 768022850 and meta['engram']['type'] == 'IQ4_NL'
assert meta['geometry']['expert_count'] == 384 and meta['geometry']['block_count'] == 40
assert meta['g4_shards']['expert_bytes'] == 408545280 * 384
assert meta['sources'][0]['path'].startswith('DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-')
for name, path in [('dspark/gguf', 'dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf'),('vision/mmproj','mmproj-BF16.gguf')]:
    expected = json.loads((Path('../../models') / (path + '.lfs-verified.json')).read_text())
    assert expected['mode'] == 'sha256' and m.sections[name][2].hex() == expected['hash']
report = dict(version=m.version, sources=meta['sources'], dense_projections=projections, experts=meta['g4_shards'],
              sections={n: dict(offset=o, bytes=b, sha256=d.hex()) for n,(o,b,d) in m.sections.items()},
              engram=meta['engram'], layout=m.read('experts.layout').decode().splitlines())
Path('../results/pack.json').write_text(json.dumps(report,indent=2))
print('verified',len(m.sections),'sections, targets',projections)
PY
