"""Stage the seven disk inputs and an ephemeral sealed Engram, without a disk-sized copy."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import json
from pathlib import Path
import shutil
import subprocess as sp
import sys
import time

import psutil

from . import BASE_RAM, BOOST_GIB, GIB, SHM_BYTES
from .download import Artifact, DEFAULT_DOWNLOAD_WORKERS, download_artifact

RAM = Path('/dev/shm/ds1214-basalt')
PACK = Path('1214.basalt')
MARKER = Path('1214.basalt.rank2.json')
TABLE = Path('hybrid.json')
PY = 'src/.venv/bin/python'


def inputs():
    return json.loads(Path(__file__).with_name('pins.json').read_text())


def link(source: Path, target: Path):
    if not target.exists() and not target.is_symlink():
        target.symlink_to(source.absolute())
    if not target.samefile(source):
        raise ValueError(f'conflicting deployment path: {target}')


def prepare(data):
    if not shutil.which('nvidia-smi'):
        raise RuntimeError('未找到 NVIDIA GPU。请先将运行时类型改为 G4。')
    gpu = sp.check_output(['nvidia-smi', '-i', '0', '--query-gpu=name', '--format=csv,noheader'], text=True).strip()
    if 'RTX PRO 6000 Blackwell' not in gpu:
        raise RuntimeError(f'需要 Colab G4，当前 GPU 为 {gpu}。请更改运行时类型。')
    if not TABLE.exists():
        needed = data['table']['size'] + BASE_RAM + 6 * GIB
        if psutil.virtual_memory().available < needed:
            raise MemoryError('首次准备模型需要约 170 GiB 可用内存，请使用空闲的 G4。')
    Path('../gguf').mkdir(exist_ok=True)
    required = sum(item['size'] for item in data['disk'] if not (Path('../models') / item['rfilename']).is_file())
    if not TABLE.exists():
        required += data['ssd_bytes']
    if not PACK.exists():
        required += data['pack_bytes']
    if required + 3 * GIB > shutil.disk_usage('.').free:
        raise OSError(f'need {required} bytes + 3 GiB for build and logs on /content')
    tmpfs = 0 if TABLE.exists() else BASE_RAM
    if not (RAM / 'extra.bin').exists():
        tmpfs += SHM_BYTES - BASE_RAM
    if tmpfs > shutil.disk_usage(RAM.parent).free:
        raise OSError(f'need {tmpfs} more bytes for /dev/shm windows')
    if PACK.exists() != MARKER.exists():
        raise ValueError('unpaired Basalt pack and rank2 receipt; isolate the interrupted conversion first')


def download(data):
    def get(item):
        art = Artifact(**item)
        directory = Path('adapter' if item == data['edit'] else '../models')
        dest = download_artifact(data, art, directory)
        if art.rfilename.startswith('UD-IQ2_XXS/'):
            link(dest, Path('../gguf') / dest.name)
        print(f'已校验 {dest.name}  {art.size / GIB:.3f} GiB', flush=True)

    with ThreadPoolExecutor(DEFAULT_DOWNLOAD_WORKERS) as pool:
        list(pool.map(get, sorted([*data['disk'], data['edit']], key=lambda x: -x['size'])))


@contextmanager
def source_table(data):
    if TABLE.exists():
        yield None
        return
    table = data['table']
    link_path = Path('results/table.gguf').absolute()
    receipt = Path('results/holder.json').absolute()
    receipt.unlink(missing_ok=True)
    child = sp.Popen([sys.executable, '-Bu', '-m', 'runtime.memfd_holder', link_path, receipt])
    try:
        deadline = time.monotonic() + 2400
        while not receipt.exists():
            if child.poll() is not None or time.monotonic() >= deadline:
                raise RuntimeError('sealed Engram holder failed or timed out')
            time.sleep(2)
        live = json.loads(receipt.read_text())
        if (live['pid'] != child.pid or live['sha256'] != table['sha256']
                or link_path.readlink() != Path(f"/proc/{child.pid}/fd/{live['fd']}")):
            raise ValueError('sealed Engram holder identity changed')
        yield link_path
    finally:
        child.terminate()
        child.wait(timeout=30)


def assemble(data, source):
    directory = Path('../gguf')
    if source is not None:
        first = directory / Path(data['disk'][0]['rfilename']).name
        sp.run([PY, '-Bu', 'ops/hybrid.py', 'split', source, first], check=True)
    doc = json.loads(TABLE.read_text())
    if doc['sha256'] != data['table']['sha256'] or doc['bytes'] != data['table']['size']:
        raise ValueError('wrong hybrid table')
    descriptor = data['descriptor']
    header = Path('results/shard6.head')
    header.write_bytes(Path('original.head').read_bytes())
    sp.run([sys.executable, 'ops/set_split.py', header, '6', '6'], check=True)
    target = directory / descriptor['path']
    if not target.exists() and not target.is_symlink():
        header.replace(target)
    elif target.stat().st_size != descriptor['size'] or target.read_bytes() != header.read_bytes():
        raise ValueError('existing sixth shard differs from verified IQ4_NL descriptor')
    if len(list(directory.glob('*.gguf'))) != 6 or target.stat().st_size != 192:
        raise ValueError('expected five IQ2_XXS shards and a 192 B descriptor')


def finalize_layout():
    extra = RAM / 'extra.bin'
    if not extra.exists():
        # A closed descriptor can precede reclamation of the 103 GiB memfd.
        required = int(BOOST_GIB * GIB) + 6 * GIB
        deadline = time.monotonic() + 900
        while psutil.virtual_memory().available < required:
            if time.monotonic() >= deadline:
                raise TimeoutError('waiting for free RAM for the third Engram window')
            time.sleep(3)
        sp.run([PY, '-Bu', 'ops/hybrid.py', 'layout', '--boost-gib', str(BOOST_GIB)], check=True)
    if extra.stat().st_size != SHM_BYTES - BASE_RAM:
        raise ValueError('unexpected extra.bin size')
    with Path('results/verified-layout.log').open('w') as log:
        sp.run([PY, '-Bu', 'ops/hybrid.py', 'verify-layout'], stdout=log, check=True)


if __name__ == '__main__':
    download(inputs())
