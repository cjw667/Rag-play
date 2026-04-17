# Rag-play

按 Hugging Face Cookbook 的这篇案例做了一个可直接运行的脚本版实践：
- 教程：`https://huggingface.co/learn/cookbook/zh-CN/rag_zephyr_langchain`
- 脚本：`rag_zephyr_langchain.py`

## 功能

该脚本会完整复现教程核心流程：
1. 从 GitHub 拉取项目 Issues（默认 `huggingface/peft`，包含 open/closed，不含 PR）
2. 切块（`RecursiveCharacterTextSplitter`）
3. 向量化（`BAAI/bge-base-en-v1.5`）+ FAISS 建库
4. 加载 4-bit 量化 `HuggingFaceH4/zephyr-7b-beta`
5. 输出两组回答：
   - 不带检索上下文（baseline）
   - 带检索上下文（RAG）

## 快速开始

### 1) 安装依赖

```bash
python -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
```

### 2) 配置 GitHub Token

需要一个可访问 GitHub API 的 token：

```bash
export GITHUB_PERSONAL_TOKEN=ghp_xxx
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
  --retrieval-k 4
```

## 注意事项

- `HuggingFaceH4/zephyr-7b-beta` 体积较大，建议有 GPU 环境运行。
- 若本地显存不足，可换更小模型（`--llm-model`）先跑通流程。
- 如果你在 CPU 环境运行，速度会很慢，且可能无法完成量化加载。
