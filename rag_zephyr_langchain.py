"""Simple RAG demo for GitHub issues using Zephyr + LangChain.

This script follows the Hugging Face cookbook recipe:
https://huggingface.co/learn/cookbook/zh-CN/rag_zephyr_langchain
"""

from __future__ import annotations

import argparse
import importlib.util
import os
from typing import List, Tuple

import torch
from langchain_community.document_loaders.github import GitHubIssuesLoader
from langchain_community.vectorstores import FAISS
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_huggingface import HuggingFaceEmbeddings, HuggingFacePipeline
from langchain_text_splitters import RecursiveCharacterTextSplitter
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, pipeline


PROMPT_TEMPLATE = """<|system|>
Answer the following question based only on the provided context.

<context>
{context}
</context>
</s>
<|user|>
{question}
</s>
<|assistant|>
"""


def load_issues(repo: str, access_token: str, issue_state: str) -> List:
    loader = GitHubIssuesLoader(
        repo=repo,
        access_token=access_token,
        include_prs=False,
        state=issue_state,
    )
    return loader.load()


def get_github_token(cli_token: str | None) -> str:
    return (
        cli_token
        or os.getenv("GITHUB_PERSONAL_TOKEN")
        or os.getenv("GITHUB_PERSONAL_ACCESS_TOKEN")
        or ""
    )


def build_retriever(docs: List, embedding_model: str, k: int):
    splitter = RecursiveCharacterTextSplitter(chunk_size=512, chunk_overlap=30)
    chunked_docs = splitter.split_documents(docs)

    embeddings = HuggingFaceEmbeddings(model_name=embedding_model)
    db = FAISS.from_documents(chunked_docs, embeddings)

    return db.as_retriever(search_type="similarity", search_kwargs={"k": k})


def resolve_quantization_mode(force_4bit: bool) -> Tuple[bool, str]:
    has_cuda = torch.cuda.is_available()
    has_bitsandbytes = importlib.util.find_spec("bitsandbytes") is not None

    if force_4bit and not has_cuda:
        raise RuntimeError("--force-4bit requires a CUDA-enabled GPU.")

    if force_4bit and not has_bitsandbytes:
        raise RuntimeError("--force-4bit requires bitsandbytes to be installed.")

    if has_cuda and has_bitsandbytes:
        return True, "Loading 4-bit quantized LLM with bitsandbytes."

    if has_cuda and not has_bitsandbytes:
        return False, "CUDA is available, but bitsandbytes is not installed. Loading full-precision LLM."

    return False, "CUDA is unavailable. Loading full-precision LLM."


def build_llm(model_name: str, use_4bit: bool):
    model_kwargs = {"device_map": "auto"}

    if use_4bit:
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
    elif torch.cuda.is_available():
        model_kwargs["torch_dtype"] = torch.float16

    model = AutoModelForCausalLM.from_pretrained(model_name, **model_kwargs)
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    generation_pipeline = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=256,
        do_sample=False,
        repetition_penalty=1.1,
        return_full_text=False,
    )

    return HuggingFacePipeline(pipeline=generation_pipeline)


def format_docs(docs: List) -> str:
    return "\n\n".join(doc.page_content for doc in docs)


def main() -> None:
    parser = argparse.ArgumentParser(description="Simple RAG with Zephyr + LangChain")
    parser.add_argument(
        "--repo",
        default="huggingface/peft",
        help="GitHub repo in owner/name format",
    )
    parser.add_argument(
        "--issue-state",
        default="open",
        choices=["open", "closed", "all"],
        help="Which issues to load",
    )
    parser.add_argument(
        "--question",
        default="How do you combine multiple adapters?",
        help="Question to ask",
    )
    parser.add_argument(
        "--retrieval-k",
        type=int,
        default=4,
        help="Number of retrieved chunks",
    )
    parser.add_argument(
        "--embedding-model",
        default="BAAI/bge-base-en-v1.5",
        help="Embedding model on Hugging Face Hub",
    )
    parser.add_argument(
        "--llm-model",
        default="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        help="Causal LM model on Hugging Face Hub",
    )
    parser.add_argument(
        "--force-4bit",
        action="store_true",
        help="Require 4-bit quantization with bitsandbytes and fail if unsupported.",
    )
    parser.add_argument(
        "--github-token",
        help="GitHub personal access token. Falls back to GITHUB_PERSONAL_TOKEN or GITHUB_PERSONAL_ACCESS_TOKEN.",
    )
    args = parser.parse_args()

    github_token = get_github_token(args.github_token)
    if not github_token:
        raise ValueError(
            "Please provide a GitHub token with --github-token, "
            "GITHUB_PERSONAL_TOKEN, or GITHUB_PERSONAL_ACCESS_TOKEN before running this script."
        )

    print(f"[1/5] Loading issues from {args.repo} (state={args.issue_state})...")
    docs = load_issues(args.repo, github_token, args.issue_state)
    print(f"Loaded {len(docs)} issues.")

    print("[2/5] Building retriever...")
    retriever = build_retriever(docs, args.embedding_model, args.retrieval_k)

    use_4bit, llm_load_message = resolve_quantization_mode(args.force_4bit)
    print(f"[3/5] {llm_load_message} ({args.llm_model})")
    llm = build_llm(args.llm_model, use_4bit)

    print("[4/5] Creating chains...")
    prompt = PromptTemplate(
        input_variables=["context", "question"],
        template=PROMPT_TEMPLATE,
    )
    llm_chain = prompt | llm | StrOutputParser()

    rag_chain = (
        {
            "context": retriever | format_docs,
            "question": RunnablePassthrough(),
        }
        | llm_chain
    )

    print("[5/5] Running inference...\n")
    print(f"Question: {args.question}\n")

    no_rag_answer = llm_chain.invoke({"context": "", "question": args.question})
    rag_answer = rag_chain.invoke(args.question)

    print("=== Baseline (without retrieval) ===")
    print(no_rag_answer)
    print("\n=== RAG answer (with GitHub issues context) ===")
    print(rag_answer)


if __name__ == "__main__":
    main()
