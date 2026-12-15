"""Build and launch once, or validate the service already on this port."""
from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess as sp
import sys
import time

from . import COMMIT, PORT, ready, stage


def check_pack(data):
    sys.path.insert(0, str(Path('src/tools').absolute()))
    from model_file import ModelFile, verify_all

    pack = stage.PACK
    marker = ready.edit_receipt(pack)
    if (marker['npz_sha256'] != data['edit']['sha256'] or marker['original'] != data['sections']['gguf']
            or marker['unchanged_gguf'] != data['unchanged_gguf']):
        raise ValueError('missing or mismatched rank-2 edit; regenerate from the verified GGUFs, never re-edit')
    if pack.is_symlink() or pack.stat().st_nlink != 1 or pack.stat().st_size != data['pack_bytes']:
        raise ValueError('not a standalone 1214 pack')
    model = ModelFile(str(pack), versions=(3,), one_file=True)
    sections = {k: digest.hex() for k, (_, _, digest) in model.sections.items()}
    if sections != dict(data['sections'], gguf=marker['gguf']) or verify_all(str(pack)):
        raise ValueError('pack failed Basalt section verification')
    print('verified', len(sections), 'pack sections, edited gguf', marker['gguf'])


def ensure_pack(data):
    if not stage.PACK.exists():
        sp.run(['bash', 'ops/convert.sh'], check=True)
        before = json.loads(Path('results/pack.json').read_text())
        if ({k: s['sha256'] for k, s in before['sections'].items()} != data['sections']
                or before['sources'][5] != data['descriptor']):
            raise ValueError('input pack differs from the validated 1214 conversion; refusing edit')
        edit = [stage.PY, '-Bu', 'adapter/apply1214.py', stage.PACK]
        sp.run([*edit, '--dry-run'], check=True)
        sp.run(edit, check=True)
    check_pack(data)


def deploy():
    started = time.monotonic()
    data = stage.inputs()

    def mark(event):
        print(f'[{time.monotonic() - started:>8.2f} s] {event}', flush=True)

    if ready.listener(PORT):
        ready.verify(PORT, Path.cwd())
        print('服务已在运行。')
        return
    stage.prepare(data)
    if stage.PACK.exists():
        ready.edit_receipt(stage.PACK)
    mark('正在编译 Basalt 并校验权重，缺失文件将从 Hugging Face 下载')
    with ThreadPoolExecutor(2) as pool:
        build = pool.submit(sp.run, ['bash', 'build.sh', COMMIT], check=True)
        disk = pool.submit(sp.run, [sys.executable, '-Bu', '-m', 'runtime.stage'], check=True)
        with stage.source_table(data) as source:
            if source is not None:
                mark('IQ4_NL 全表已下载并封存')
            build.result()
            mark('Basalt 编译完成')
            profile = Path('src/data/profiles/deepseek41-dspark-3x128.prof')
            if hashlib.sha256(profile.read_bytes()).hexdigest() != data['profile_sha256']:
                raise ValueError('wrong DSpark ranking profile')
            disk.result()
            mark('权重已校验，正在准备 Engram 映射')
            stage.assemble(data, source)
    mark('正在校验三段内存映射')
    stage.finalize_layout()
    mark('正在准备并校验 1214 模型包')
    ensure_pack(data)
    mark('模型包校验通过，正在加载模型')
    tag = f'ds1214-{time.time_ns()}'
    home = Path(f'results/{tag}-home').absolute()
    home.mkdir()
    launch_log = Path(f'results/{tag}-start.log')
    with launch_log.open('xb') as log:
        service = sp.Popen(['bash', 'ops/start.sh', tag], stdin=sp.DEVNULL,
                           stdout=log, stderr=sp.STDOUT, start_new_session=True, env=dict(os.environ, HOME=str(home)))
    try:
        # The patched engine waits 1800 s for READY; allow time for the GPU plan and server startup too.
        ready.verify(PORT, Path.cwd(), process=service, wait=2000)
    except RuntimeError:
        for path in (launch_log, Path('results') / tag / 'server.log'):
            if path.is_file():
                with path.open(errors='replace') as lines:
                    print(path.absolute(), *deque(lines, maxlen=4), sep='\n', flush=True)
        raise
    mark('Basalt 加载完成')


if __name__ == '__main__':
    os.umask(0o077)
    deploy()
