"""Check the native server, its child engine and the active 64-expert profile."""
from __future__ import annotations

from http.client import HTTPConnection
import json
from pathlib import Path
import re
import sys
import time

import psutil


def listener(port):
    sockets = [c for c in psutil.net_connections(kind='tcp') if c.status == 'LISTEN' and c.laddr.port == port]
    if not sockets:
        return None
    if len(sockets) != 1 or sockets[0].laddr.ip != '127.0.0.1' or not sockets[0].pid:
        raise ValueError('unexpected listener on Basalt port')
    return psutil.Process(sockets[0].pid)


def get(port, path):
    conn = HTTPConnection('127.0.0.1', port, timeout=10)
    try:
        conn.request('GET', path)
        response = conn.getresponse()
        if response.status == 503 and path == '/health':
            return None
        if response.status != 200:
            raise RuntimeError(f'{path}: HTTP {response.status}')
        return json.load(response)
    finally:
        conn.close()


def check_loaded(health, models, engine):
    if (health['service'] != 'basalt' or health['model'] != 'ds1214' or health['status'] != 'ok'
            or health['loaded'] is not True or health['images'] is not True or health['max_context'] != 524288
            or [m['id'] for m in models] != ['ds1214'] or 'image' not in models[0]['architecture']['input_modalities']):
        raise ValueError('expected loaded ds1214 Basalt with 524288 context and vision')
    expected = dict(quant='IQ2_XXS', spec=6, batch_slots_granted=3, expert_total=15360, kv='fp8+fp4')
    for key, value in expected.items():
        if engine.get(key) != value:
            raise ValueError(f'expected {key}={value}')


def check_loader(lines):
    draft = resident = False
    for line in lines:
        if 'basalt load: planning' in line:
            draft = resident = False
        if 'basalt deepseek41: drafter on GPU' in line:
            draft = ', 64 of 128 experts per stage, windows of at most 6 tokens' in line
        if 'basalt deepseek41: expert homes of 384 per layer:' in line:
            resident = ', file 0;' in line
    if not (draft and resident):
        raise ValueError('Basalt failed the actual 64/128 drafter or resident expert check')


def edit_receipt(pack):
    marker = json.loads(pack.with_suffix('.basalt.rank2.json').read_text())
    if (marker['status'] != 'applied' or marker['projections'] != 80 or marker['original'] == marker['gguf']
            or len(marker['before']) != 80 or marker['before'].keys() != marker['after'].keys()
            or any(digest == marker['after'][name] for name, digest in marker['before'].items())):
        raise ValueError('rank-2 marker incomplete; regenerate from the verified GGUFs, never re-edit')
    return marker


def verify(port, root, *, process=None, wait=0):
    deadline = time.monotonic() + wait
    while True:
        live = listener(port)
        if live:
            if process and live.pid != process.pid:
                raise ValueError('port belongs to another process')
            health = get(port, '/health')
            if health and health.get('loaded') is True:
                break
        if process and process.poll() is not None:
            raise RuntimeError(f'Basalt 启动进程已退出，退出码 {process.returncode}。')
        if time.monotonic() >= deadline:
            raise RuntimeError(f'等待 {wait} 秒后，Basalt 尚未就绪。')
        time.sleep(4)
    check_loaded(health, get(port, '/v1/models')['data'], get(port, '/metrics')['engine'])
    argv = live.cmdline()
    run = Path(argv[argv.index('--totals-file') + 1]).parent
    pack = root / '1214.basalt'
    if (argv[1:3] != ['-m', 'serve.server'] or argv[argv.index('--model') + 1] != str(pack)
            or run.parent != root / 'results' or int((run / 'pid').read_text()) != live.pid):
        raise ValueError('unexpected Basalt service identity')
    child, = [p for p in live.children() if p.name() == 'basalt']
    if not (root / 'src/bin/basalt').samefile(child.exe()):
        raise ValueError('unexpected Basalt engine')
    sys.path.insert(0, str(root / 'src/tools'))
    from model_file import ModelFile
    if ModelFile(str(pack), versions=(3,), one_file=True).sections['gguf'][2].hex() != edit_receipt(pack)['gguf']:
        raise ValueError('rank-2 receipt differs from serving pack')
    with (run / 'server.log').open(errors='replace') as server:
        log = next(Path(line.partition('engine log: ')[2].strip()) for line in server if '[server] engine log: ' in line)
    with (root / 'src' / log).open(errors='replace') as native:
        check_loader(native)
    if not re.fullmatch('[a-z0-9-]+', run.name):
        raise ValueError('invalid run tag')
