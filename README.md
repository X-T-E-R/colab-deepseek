# Colab DeepSeek

在一张 Colab G4 上运行 **DeepSeek V4.1 Flash 1214**，保留每层全部 384 个专家，开启 DSpark 投机解码。通过 OpenAI Chat、Responses 或 Anthropic Messages 接口接入自己的客户端。

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/X-T-E-R/colab-deepseek/blob/main/Colab%20DeepSeek.ipynb) · [下载笔记本](https://github.com/X-T-E-R/colab-deepseek/raw/refs/heads/main/Colab%20DeepSeek.ipynb) · [用 Colab CLI 启动](#用-colab-cli-启动)

需要能分配 **G4（RTX PRO 6000 Blackwell，96 GB 显存）** 的 Colab 账号。首次启动由运行时从 Hugging Face 下载约 **285 GB**，不用挂载 Google Drive，也不用在自己的电脑上保存权重。建议用空闲的 G4：首次准备需要约 170 GiB 可用内存、225 GiB 可用磁盘和 85.875 GiB 可用 `/dev/shm`。

## 用浏览器启动

1. 点上方 **Open in Colab**。也可以在 [Google Colab](https://colab.research.google.com/) 选择「文件 → 上传笔记本」，上传下载好的 `.ipynb`。
2. 在「运行时 → 更改运行时类型」选择 **G4**，保存后点「全部运行」。
3. 等最后一格显示 **`ds1214 已就绪`**。在同一笔记本里新建代码格，使用下面的接口。用完选择「断开连接并删除运行时」停止计费；临时磁盘也会清空。

## 用 Colab CLI 启动

在 Linux 或 macOS 上打开笔记本所在目录。第一行用 [uv](https://docs.astral.sh/uv/getting-started/installation/) 安装 [Google Colab CLI](https://github.com/googlecolab/google-colab-cli) 0.8.1，已安装可跳过。首次连接时按提示登录 Google。

```bash
uv tool install --python 3.12 google-colab-cli==0.8.1
colab new -s deepseek --gpu G4
colab exec -s deepseek --timeout 0 -f 'Colab DeepSeek.ipynb'
```

如果已有名为 `deepseek` 的 G4 会话，只运行最后一行。`--timeout 0` 允许编译、校验和加载时长时间没有输出。就绪后可用 `colab repl -s deepseek` 直接在运行时里调用 API。

**在自己电脑上接客户端**：如已配好 OpenSSH 的 `~/.ssh/id_ed25519` 密钥对，可用官方 [SSH 桥接](https://github.com/googlecolab/google-colab-cli/blob/v0.8.1/docs/06_ssh_access.md) 把端口转到本机。保持这个终端打开：

```bash
colab status -s deepseek && ssh -NT -F /dev/null -i ~/.ssh/id_ed25519 \
  -o "ProxyCommand=\"$(command -v colab)\" ssh --proxy-mode -s deepseek -i ~/.ssh/id_ed25519.pub" \
  -o ExitOnForwardFailure=yes -o StrictHostKeyChecking=accept-new -o UserKnownHostsFile=/dev/null \
  -L 127.0.0.1:18366:127.0.0.1:18366 root@colab-deepseek
```

按 `Ctrl+C` 只关闭转发。用完运行 **`colab stop -s deepseek`** 释放 G4。

## 调用 API

模型名 `ds1214`。`127.0.0.1` 指 Colab 运行时；建立上述转发后，本机也用同一地址。服务仅监听回环地址，不要求密钥。SDK 若必填，可填 `local`。

| 客户端 | Base URL | POST 路径 |
| --- | --- | --- |
| OpenAI Chat Completions | `http://127.0.0.1:18366/v1` | `/v1/chat/completions` |
| OpenAI Responses | `http://127.0.0.1:18366/v1` | `/v1/responses` |
| Anthropic Messages | `http://127.0.0.1:18366` | `/v1/messages` |

在笔记本或 `colab repl` 中试一次对话。若缺少 OpenAI SDK，先在笔记本执行 `%pip install openai`，或在本地终端运行 `colab install -s deepseek openai`。

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:18366/v1", api_key="local", timeout=600)
response = client.chat.completions.create(
    model="ds1214",
    messages=[{"role": "user", "content": "用一句话解释为什么天空是蓝色的。"}],
)
print(response.choices[0].message.content)
```

只想检查状态，访问 `GET /health` 或 `GET /v1/models` 即可。下载中断后可在同一运行时重新全部运行，已校验的磁盘文件会复用。慢盘加载专家分片可能超过 15 分钟，启动器给引擎留出 30 分钟。若提示部署仍在进行，查看 `/content/colab-deepseek/runtime/results/bootstrap.log`。若空间不足或模型包转换中断，换空白运行时重新启动，避免重复合并。

## 运行的版本

[Basalt](https://github.com/jesdga95/basalt) 运行 1214 版 `UD-IQ2_XXS` 主干和完整的 `IQ4_NL` Engram，使用动态视觉、`--kv fp8`、524,288 token 上下文和 3 个并发槽。DSpark 每阶段取 128 个草稿专家中的 64 个，单窗最多 6 token。主模型仍是 40 层、每层 384 个专家。模型包合并了社区 rank-2 拒答方向编辑，改动 80 个投影，与原始模型的回答行为有差异。

在已有权重、模型包和编译缓存的 G4 上，按顺序执行笔记本的三个代码格，实测 **16 分 3 秒**后服务就绪。这个时间不含首次下载和模型转换。空白 G4 上的完整冷启动和 CLI 的 SSH 转发尚未实测。

同配置 G4 单路长文实测：输入 217,631 token，前缀命中 0；117.08 秒收到首个有效输出，211.87 秒看到首段正文。共输出 20,259 token，含正文 7,533 token。客户端观测的流式生成速度为 131.16 token/s；算上等待共 271.62 秒，端到端 74.59 token/s，只计正文为 27.73 token/s。

[MIT 许可](LICENSE) · [依赖与模型来源](NOTICES.md)。修改 `runtime/` 后，用装有 `nbformat` 的 Python 执行 `python make_notebook.py` 重建独立笔记本。
