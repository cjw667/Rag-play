# Rag-play

按 Hugging Face Cookbook 的这篇案例做了一个可直接运行的脚本版实践：
- 教程：`https://huggingface.co/learn/cookbook/zh-CN/rag_zephyr_langchain`
- 脚本：`rag_zephyr_langchain.py`

## 功能

该脚本会完整复现教程核心流程：
1. 从 GitHub 拉取项目 Issues（默认 `huggingface/peft`，包含 open/closed，不含 PR）
2. 切块（`RecursiveCharacterTextSplitter`）
3. 向量化（`BAAI/bge-base-en-v1.5`）+ FAISS 建库
4. 自动加载 `TinyLlama/TinyLlama-1.1B-Chat-v1.0`
5. 输出两组回答：
   - 不带检索上下文（baseline）
   - 带检索上下文（RAG）

## 快速开始

### 1) 安装依赖

优先确认你接下来要用的解释器版本不是 Python 3.13：

```bash
python3 --version
python --version
```

如果看到的是 `3.13.x`，请不要直接执行 `pip install -r requirements.txt`。

方式 A：本机已安装 `python3.12`

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
```

如果你是 Intel Mac（`x86_64`），请尽量使用 Python 3.12 或 3.11 创建虚拟环境。
原因是 PyTorch 官方当前在 macOS 上推荐 Python 3.9-3.12，而 Intel Mac 的预编译 wheel 也只保留到 `torch 2.2.x`，Python 3.13 通常会直接报 `No matching distribution found for torch`。

方式 B：没有 `python3.12`，但已安装 Conda/Miniconda

```bash
source ~/miniconda3/etc/profile.d/conda.sh
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r
conda create -n rag-play-py312 python=3.12
conda activate rag-play-py312
python --version
pip install -U pip
pip install -r requirements.txt
```

方式 C：没有 `python3.12`，也不想先折腾 Conda

```bash
/usr/bin/python3 -m venv .venv
source .venv/bin/activate
python --version
pip install -U pip
pip install -r requirements.txt
```

在这一步里，最关键的检查点是：

```bash
python --version
```

只有当它输出 `3.9.x`、`3.11.x` 或 `3.12.x` 时，再继续安装依赖。

如果你是在 Linux/Windows + CUDA 环境，想启用 4-bit 量化，可额外安装：

```bash
pip install bitsandbytes
```

### 2) 配置 GitHub Token

需要一个可访问 GitHub API 的 token：

```bash
export GITHUB_PERSONAL_TOKEN=ghp_xxx
```

当前脚本也兼容 `GITHUB_PERSONAL_ACCESS_TOKEN`，或者可直接在命令行上传入：

```bash
python rag_zephyr_langchain.py --github-token ghp_xxx
```

### 3) 运行

```bash
python rag_zephyr_langchain.py
```

## 常用参数

```bash
python rag_zephyr_langchain.py \
  --repo huggingface/peft \
  --issue-state all \
  --question "How do you combine multiple adapters?" \
  --retrieval-k 4 \
  --llm-model TinyLlama/TinyLlama-1.1B-Chat-v1.0
```

如需强制启用 4-bit 量化：

```bash
python rag_zephyr_langchain.py --force-4bit
```

## 注意事项

- 默认已切到更小的 `TinyLlama/TinyLlama-1.1B-Chat-v1.0`，更适合先验证流程是否跑通。
- `bitsandbytes` 已改为可选依赖；只有在支持的 CUDA 环境中才建议安装并使用 4-bit 量化。
- Intel Mac 上通常拿不到兼容的 `bitsandbytes` wheel，因此默认会自动回退到非量化加载。
- Intel Mac 上如果安装 `torch` 失败，优先检查是否误用了 Python 3.13+；通常改用 Python 3.12 后即可安装到 `torch 2.2.2`。
- Intel Mac + Python 3.9/3.12 下，`faiss-cpu` 新版有时会退回源码编译并要求本机安装 `swig`；这里已固定到带预编译 wheel 的 `faiss-cpu==1.8.0.post1`，通常不需要再手工编译。
- 如果你想恢复教程原始模型，可显式传入 `--llm-model HuggingFaceH4/zephyr-7b-beta`。
- 如果你在 CPU 环境运行，速度会很慢，且可能无法完成量化加载。
