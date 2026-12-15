"""Split the exact IQ4_NL GGUF into a sparse backing file and verified RAM windows."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

import psutil

ROOT = Path.cwd()
sys.path[:0] = [str(ROOT / "ops"), str(ROOT / "src/tools")]
import basalt_jobs as jobs  # HyacinthLo/basalt-colab @ 6b8197c5, MIT
from gguf_reader import GGUFFile

GIB = 1 << 30
SHA = '64315411878314acf0910127e2c8693ad854d37517953218bf9570ac8bff5371'
ROWS, ROW_BYTES, HEADER = 768022850, 144, 192
SIZE = ROWS * ROW_BYTES
RAM = Path('/dev/shm/ds1214-basalt')
SSD = ROOT / 'table.ssd'
LAYOUT = ROOT / 'layout.txt'
RECEIPT = ROOT / 'hybrid.json'
SEALS = fcntl.F_SEAL_SEAL | fcntl.F_SEAL_GROW | fcntl.F_SEAL_SHRINK | fcntl.F_SEAL_WRITE


def stream(src, offset, count, dest=None, digest=None):
    with src.open('rb', buffering=0) as f:
        f.seek(offset)
        while count:
            b = f.read(min(count, 8 << 20))
            if not b:
                raise EOFError(src)
            if digest is not None:
                digest.update(b)
            if dest is not None:
                dest.write(b)
            count -= len(b)


def require_ram(n):
    free = psutil.virtual_memory().available
    if n + 6 * GIB > free:
        raise MemoryError(f'need {n / GIB:.2f} GiB + 6 GiB reserve; available {free / GIB:.2f}')


def verify(doc):
    header = (ROOT / 'original.head').read_bytes()
    h = hashlib.sha256(header)
    cursor = 0
    for path, start, end in doc['windows']:
        stream(SSD, cursor, start - cursor, digest=h)
        if Path(path).stat().st_size != end - start:
            raise ValueError(f'wrong window length: {path}')
        stream(Path(path), 0, end - start, digest=h)
        cursor = end
    stream(SSD, cursor, SIZE - cursor, digest=h)
    if h.hexdigest() != SHA:
        raise ValueError('reassembled Engram differs from Unsloth LFS digest')
    print('reconstructed', HEADER + SIZE, SHA, flush=True)


def split(source, shard1):
    with source.open('rb') as f:
        if fcntl.fcntl(f, fcntl.F_GET_SEALS) != SEALS or os.fstat(f.fileno()).st_size != HEADER + SIZE:
            raise ValueError('expected sealed IQ4_NL memfd')
    t, = GGUFFile(source).tensors
    if t.name != 'per_layer_token_embd.weight' or t.type_id != 20 or tuple(t.shape) != (256, ROWS):
        raise ValueError('wrong Engram tensor')
    kv = GGUFFile(shard1).metadata
    eng = {k.removeprefix('deepseek41.'): v for k, v in kv.items() if k.startswith('deepseek41.ple.')}
    info = jobs.extract_engram_subtables({'engram': dict(eng, row_bytes=ROW_BYTES, rows=ROWS)}, SIZE)
    if not info or [s['layer'] for s in info['subtables']] != [1, 1, 1, 14, 14, 14]:
        raise ValueError('bad Engram head layout')
    # Layer 1 has no runway for I/O. Keep it intact and consume the rest of the RAM budget from the high orders down.
    head = jobs.plan_engram_windows(SIZE, 52, info, reserve_gib=0)['ram_windows']
    (start, lo), = head
    if start or lo < info['subtables'][2]['byte_hi']:
        raise ValueError(head)
    hi = SIZE - (61 * GIB - lo)
    windows = [(0, lo), (hi, SIZE)]
    ram, ssd, paths = jobs.build_engram_window_jobs('', HEADER, SIZE, windows, jobs._ssd_complement(SIZE, windows),
                                                   ram_dir=str(RAM), ssd_file=str(SSD))
    RAM.mkdir(mode=0o700, exist_ok=True)
    ram_size = sum(x['size'] for x in ram)
    disk_size = sum(x['size'] for x in ssd)
    require_ram(ram_size)
    if ram_size > shutil.disk_usage(RAM).free or disk_size + 2 * GIB > shutil.disk_usage(ROOT).free:
        raise OSError('not enough space for verified hybrid table')
    print('staging', paths, 'disk', disk_size, 'bytes', flush=True)
    with (ROOT / 'original.head').open('xb') as out:
        stream(source, 0, HEADER, out)
    for part in ssd + ram:
        dest = Path(part['dest'])
        with dest.open('xb') as out:
            out.truncate(part['dest_size'])
            out.seek(part['dest_off'])
            stream(source, part['src_off'], part['size'], out)
            out.flush()
            os.fsync(out.fileno())
            if dest == SSD:
                os.posix_fadvise(out.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        dest.chmod(0o400)
        print('wrote', dest, part['size'], flush=True)
    doc = dict(windows=paths, ssd_ranges=jobs._ssd_complement(SIZE, windows), info=info,
               bytes=SIZE + HEADER, sha256=SHA, source=str(source), created=time.time())
    verify(doc)
    with RECEIPT.open('x') as f:
        json.dump(doc, f, indent=2)
    write_layout(doc)


def layout_text(doc, paths):
    skips = [(s['row_lo'], s['row_hi']) for s in doc['info']['subtables'] if s['ngram'] == 4]
    return jobs.format_layout_text(paths, str(SSD), skips)


def write_layout(doc, boost=0):
    first, last = doc['windows']
    paths = [first, last]
    if boost:
        lo, hi = first[2], last[1]
        n = min(int(boost * GIB), hi - lo)
        file = RAM / 'extra.bin'
        require_ram(n)
        with file.open('xb') as out:
            stream(SSD, hi - n, n, out)
        file.chmod(0o400)
        paths.insert(1, [str(file), hi - n, hi])
    text = layout_text(doc, paths)
    temp = LAYOUT.with_suffix('.tmp')
    temp.write_text(text)
    temp.replace(LAYOUT)
    print(text, flush=True)


def active_layout(doc):
    first, last = doc['windows']
    extra = RAM / 'extra.bin'
    mid = [str(extra), last[1] - extra.stat().st_size, last[1]]
    windows = [first, mid, last]
    if mid[1] < first[2] or LAYOUT.read_text() != layout_text(doc, windows):
        raise ValueError('unexpected active Engram range map')
    for path, start, end in windows:
        if Path(path).stat().st_size != end - start:
            raise ValueError(f'wrong window length: {path}')
    return windows


def verify_layout(doc):
    """Verify both the mapped byte stream and rows that straddle two RAM windows (served from disk)."""
    windows = active_layout(doc)
    verify({'windows': windows})
    boundaries = {b for _, a, z in windows for b in (a, z) if b % ROW_BYTES}
    with SSD.open('rb') as disk:
        for b in sorted(boundaries):
            left = b - b % ROW_BYTES
            right = left + ROW_BYTES
            disk.seek(left)
            row = disk.read(ROW_BYTES)
            for path, a, z in windows:
                lo, hi = max(left, a), min(right, z)
                if hi <= lo:
                    continue
                with Path(path).open('rb') as part:
                    part.seek(lo - a)
                    if part.read(hi - lo) != row[lo - left:hi - left]:
                        raise ValueError(f'bad Engram disk overlap at {b}')
    print('verified straddling row offsets', sorted(boundaries), flush=True)


if __name__ == '__main__':
    os.umask(0o077)
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest='action', required=True)
    ps = sub.add_parser('split')
    ps.add_argument('source', type=Path)
    ps.add_argument('shard1', type=Path)
    pl = sub.add_parser('layout')
    pl.add_argument('--boost-gib', type=float, default=0)
    sub.add_parser('verify-layout')
    args = ap.parse_args()
    if args.action == 'split':
        split(args.source, args.shard1)
    else:
        receipt = json.loads(RECEIPT.read_text())
        if args.action == 'layout':
            write_layout(receipt, args.boost_gib)
        else:
            verify_layout(receipt)
