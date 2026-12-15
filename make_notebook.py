"""Build one portable notebook for Colab and `colab exec -f`."""
from pathlib import Path

import nbformat as nb

ROOT = Path(__file__).resolve().parent
FILES = (
    'LICENSE', 'NOTICES.md', 'licenses/Basalt.txt', 'licenses/HyacinthLo.txt',
    'runtime/__init__.py', 'runtime/bootstrap.sh', 'runtime/build.sh', 'runtime/pins.json',
    'runtime/deploy.py', 'runtime/stage.py', 'runtime/download.py', 'runtime/memfd_holder.py', 'runtime/ready.py',
    'runtime/ops/convert.patch', 'runtime/ops/engine.patch', 'runtime/ops/convert.sh', 'runtime/ops/start.sh',
    'runtime/ops/basalt_jobs.py', 'runtime/ops/hybrid.py', 'runtime/ops/set_split.py',
    'runtime/adapter/apply1214.py', 'runtime/adapter/hyacinthlo/abliterate.c',
    'runtime/adapter/hyacinthlo/abliterate_basalt.py',
)

INTRO = """# Colab DeepSeek

在一张 Colab G4 上运行 DeepSeek V4.1 Flash。

先在 **运行时 → 更改运行时类型** 选择 **G4**，再点 **全部运行**。新运行时从 Hugging Face 下载约 285 GB，在临时磁盘和内存中准备模型。无需挂载 Google Drive。

版本：1214 IQ2_XXS 主干、完整 IQ4_NL 表，合并了社区 rank-2 拒答方向编辑。DSpark 每阶段启用 64 个草稿专家。首次启动需要编译和校验；等最后一格显示 `ds1214 已就绪` 再接入。"""

LAUNCH = """# @title 2. 检查 G4 并启动 Basalt
import subprocess

runtime = unpack_sources(Path('/content/colab-deepseek'))
print('启动日志：', runtime / 'results/bootstrap.log', flush=True)
with subprocess.Popen(['bash', runtime / 'bootstrap.sh'], stdout=subprocess.PIPE,
                      stderr=subprocess.STDOUT, text=True) as process:
    for line in process.stdout:
        print(line, end='', flush=True)
    if process.wait() != 0:
        raise RuntimeError('启动未完成。查看上方的错误与日志；已有部署在进行时，等待完成后再检查状态。')"""

STATUS = """# @title 3. 检查接口（不生成内容）
import json
from urllib.request import urlopen

base_url = 'http://127.0.0.1:18366'
with urlopen(base_url + '/health', timeout=10) as response:
    health = json.load(response)
if health.get('model') != 'ds1214' or not health.get('loaded'):
    raise RuntimeError('模型尚未加载，请查看上方启动日志。')
print('ds1214 已就绪 · 上下文', health['max_context'], 'tokens')
print('OpenAI Chat / Responses:', base_url + '/v1')
print('Anthropic Messages:', base_url)"""

USAGE = """### 发送第一条消息

在同一运行时新建代码格，粘贴下面的示例。若缺少 OpenAI SDK，先执行 `%pip install openai`。`127.0.0.1` 指这台 Colab 运行时。模型名是 `ds1214`，不需要真实 API 密钥。

```python
from openai import OpenAI

client = OpenAI(base_url='http://127.0.0.1:18366/v1', api_key='local', timeout=600)
reply = client.chat.completions.create(
    model='ds1214', messages=[{'role': 'user', 'content': '用一句话解释为什么天空是蓝色的。'}],
)
print(reply.choices[0].message.content)
```

原生接口：`POST /v1/chat/completions`、`POST /v1/responses`、`POST /v1/messages`。查询模型列表用 `GET /v1/models`。

如果页面断开，先重新连接同一运行时，再运行第 3 格。出现加载中的 503 时稍后重试。用完选择 **运行时 → 断开连接并删除运行时**；命令行启动的会话用 `colab stop -s 会话名` 释放。"""


def embed_sources() -> str:
    lines = [
        '# @title 1. 准备部署源码（展开可查看完整源码与许可）',
        'from pathlib import Path',
        '',
        'def unpack_sources(root):',
        '    sources = {',
    ]
    for name in FILES:
        text = (ROOT / name).read_text(encoding='utf-8')
        if name.endswith('.py'):
            compile(text, name, 'exec')
        lines.append(f'        {name!r}: (')
        lines.extend(f'            {line!r}' for line in text.splitlines(keepends=True))
        lines.append('        ),')
    lines.extend([
        '    }',
        '    for name, text in sources.items():',
        '        path = root / name',
        '        path.parent.mkdir(parents=True, exist_ok=True)',
        '        if path.exists():',
        '            if path.read_bytes() != text.encode():',
        '                raise FileExistsError(f"已有不同版本的 {path}，请使用空白 G4 运行时。")',
        '        else:',
        '            path.write_bytes(text.encode())',
        '    return root / "runtime"',
    ])
    return '\n'.join(lines)


def notebook():
    n = nb.v4.new_notebook(metadata={
        'accelerator': 'GPU', 'colab': {'name': 'Colab DeepSeek.ipynb'},
        'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'},
    })
    for name, source in [('intro', INTRO), ('sources', embed_sources()), ('launch', LAUNCH),
                         ('status', STATUS), ('usage', USAGE)]:
        if name in ('intro', 'usage'):
            cell = nb.v4.new_markdown_cell(source, metadata={'id': name}, id=name)
        else:
            compile(source, name, 'exec')
            cell = nb.v4.new_code_cell(source, metadata={'id': name, 'cellView': 'form'}, id=name)
        n.cells.append(cell)
    nb.validate(n)
    return n


if __name__ == '__main__':
    (ROOT / 'Colab DeepSeek.ipynb').write_text(nb.writes(notebook()) + '\n', encoding='utf-8', newline='\n')
