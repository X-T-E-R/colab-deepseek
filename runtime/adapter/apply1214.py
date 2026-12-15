"""Apply the published 1214 rank-2 edit once to a fresh standalone Basalt IQ2 pack."""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from hyacinthlo import abliterate_basalt as donor

ROOT = Path(__file__).resolve().parent
EDIT = ROOT / 'abliteration-edit.npz'
EDIT_SHA = 'a9260cd27c35e3a363bac0b279e8f56557155ae85b5ed17de37d3bd33b8e76f4'
FIRST = 'DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00001-of-00006.gguf'
# 1214 adapter .lora_a widths; ggml block geometry from hyacinthlo/abliterate.c:57-64.
WIDTHS = {'attn_output_b': 8192, 'ffn_down_shexp': 2304}
TARGETS = {f'blk.{i}.{k}.weight': n for i in range(40) for k, n in WIDTHS.items()}
BLOCKS = {8: ('Q8_0', 32, 34), 13: ('Q5_K', 256, 176), 14: ('Q6_K', 256, 210)}


def check_ranges(regions, start, end):
    for offset, size, name in sorted(regions):
        if offset < start or size < 0 or offset + size > end:
            raise ValueError(f'overlap or out of bounds: {name}')
        start = offset + size


def preflight(pack: Path):
    if not __debug__:
        raise RuntimeError('Run without -O: the upstream planner requires assertions')
    if sha256(EDIT.read_bytes()).hexdigest() != EDIT_SHA:
        raise ValueError('1214 NPZ digest mismatch')
    if pack.is_symlink() or not pack.is_file() or pack.stat().st_nlink != 1 or pack.suffix != '.basalt':
        raise ValueError('expected an independent .basalt file, not a link or a GGUF')
    if any(c in str(pack.resolve()) for c in '\t\r\n'):
        raise ValueError('invalid path for the tab-separated projection plan')
    with pack.open('rb') as f:
        header = f.read(donor.HEADER_BYTES)
        size, sections = donor.parse_basalt_header(header)
        if size != pack.stat().st_size:
            raise ValueError('pack length mismatch')
        check_ranges(((o, n, k) for k, (o, n, _) in sections.items()), len(header), size)
        moff, msize, entry = sections['meta']
        f.seek(moff)
        raw = f.read(msize)
        if sha256(raw).digest() != header[entry + 80:entry + 112]:
            raise ValueError('meta digest mismatch')
        meta = json.loads(raw)

    g = meta['geometry']
    if (meta['arch'] != 'deepseek41' or Path(meta['sources'][0]['path']).name != FIRST or
            (g['block_count'], g['embedding_length'], g['expert_count']) != (40, 5120, 384)):
        raise ValueError('expected DeepSeek-V4.1-Flash-1214 UD-IQ2_XXS with all 384 experts')
    tensors = meta['tensors']
    start, length, entry = sections['gguf']
    check_ranges(((t['offset'], t['bytes'], name) for name, t in tensors.items()
                  if t.get('section', 'gguf') == 'gguf'), 0, length)
    for name, width in TARGETS.items():
        t = tensors[name]
        if t['type_id'] not in BLOCKS:
            raise ValueError(f"{name}: unsupported ggml type {t['type_id']}")
        kind, values, nb = BLOCKS[t['type_id']]
        if (t.get('section', 'gguf') != 'gguf' or t['shape'] != [width, 5120] or
                t['type'] != kind or t['bytes'] != width * 5120 // values * nb):
            raise ValueError(f'{name}: invalid section, shape, type or byte count')
    _, _, _, plan = donor.build_plan_from_meta(pack, sections, meta, EDIT)
    if [row[1] for row in plan] != sorted(TARGETS):
        raise ValueError('plan must cover both main projections of layers 0..39 exactly once')
    return header, (start, length, entry), plan


def fingerprints(pack, section, plan):
    """One sequential gguf pass: whole section, complement including padding, and each projection."""
    start, size, _ = section
    whole, rest = sha256(), sha256()
    projections = {}
    with pack.open('rb') as f:
        def until(end, digest):
            while f.tell() < end:
                chunk = f.read(min(8 << 20, end - f.tell()))
                if not chunk:
                    raise EOFError('short gguf read')
                whole.update(chunk)
                digest.update(chunk)

        f.seek(start)
        for _, name, _, _, _, offset, count, _ in sorted(plan, key=lambda row: row[5]):
            until(offset, rest)
            digest = sha256()
            until(offset + count, digest)
            projections[name] = digest.hexdigest()
        until(start + size, rest)
    return whole.digest(), rest.hexdigest(), projections


def apply(pack: Path, dry_run: bool):
    header, section, plan = preflight(pack)
    report = {'npz_sha256': EDIT_SHA, 'projections': len(plan), 'bytes': sum(p[6] for p in plan),
              'types': Counter(BLOCKS[p[2]][0] for p in plan), 'scale': plan[0][7]}
    marker = pack.with_name(pack.name + '.rank2.json')
    if marker.exists():
        raise FileExistsError(f'{marker} already exists: use a fresh pack, never apply twice')
    if dry_run:
        print(json.dumps(dict(report, status='plan-only')))
        return

    slot = section[2] + 80
    original, unchanged, before = fingerprints(pack, section, plan)
    if header[slot:slot + 32] not in (original, bytes(32)):
        raise ValueError('source gguf digest mismatch')
    with tempfile.TemporaryDirectory(prefix='rank2-') as td:
        exe = Path(td) / ('abliterate.exe' if os.name == 'nt' else 'abliterate')
        subprocess.run(['gcc', '-O3', '-fopenmp', '-DABLITERATE_STANDALONE',
                        ROOT / 'hyacinthlo/abliterate.c', '-lm', '-o', exe], check=True)
        with marker.open('x', encoding='utf8') as f:
            json.dump(dict(report, status='incomplete', original=original.hex()), f)
        run = subprocess.run([sys.executable, '-I', donor.__file__, pack, EDIT, exe],
                             stdout=subprocess.PIPE, text=True, check=True)
    print(run.stdout, end='')
    ratios = {s.split()[1]: float(s.split('actual=')[1]) for s in run.stdout.splitlines()
              if s.startswith('abliterated ')}
    if ratios.keys() != TARGETS.keys() or not all(math.isfinite(v) and v > 0 for v in ratios.values()):
        raise ValueError('missing or degenerate projection; discard pack')
    updated, other, after = fingerprints(pack, section, plan)
    if other != unchanged or any(before[name] == after[name] for name in TARGETS):
        raise ValueError('non-target changed or missing target delta; discard pack')
    # Same single-file digest slot as donor.refresh_section_sha256; use the completed readback.
    with pack.open('r+b') as f:
        if f.read(len(header)) != header:
            raise ValueError('pack header changed during edit; discard pack')
        f.seek(slot)
        f.write(updated)
        f.flush()
        os.fsync(f.fileno())
        f.seek(0)
        if f.read(len(header)) != header[:slot] + updated + header[slot + 32:]:
            raise ValueError('gguf digest update failed; discard pack')
    report.update(status='applied', original=original.hex(), gguf=updated.hex(),
                  unchanged_gguf=unchanged, min_ratio=min(ratios.values()), max_ratio=max(ratios.values()))
    marker.write_text(json.dumps(dict(report, ratios=ratios, before=before, after=after), indent=2), encoding='utf8')
    print(json.dumps(report))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pack', type=Path)
    parser.add_argument('--dry-run', action='store_true', help='validate the plan without reading weight payloads')
    args = parser.parse_args()
    apply(args.pack, args.dry_run)
