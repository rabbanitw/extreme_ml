"""
Extract frozen-Qwen features for LF-AmazonTitles-131K train + test.

Task-aligned prompt template (Setup A — classification head, NO label list in prompt):

    Instruct: Predict commonly co-purchased Amazon products given this item.
    Title: {title}
    Description: {content}

Pool the last non-pad token of Qwen3.5-9B's hidden state via vLLM embedding mode.
Saves everything a trained head needs in one file:

    qwen_features.pt = {
        'train_feats': torch.Tensor (294805, D) fp16,
        'train_labels': list[list[int]]  — one list per row, preserves multi-label sparse-binary,
        'test_feats':  torch.Tensor (134835, D) fp16,
        'test_labels': list[list[int]],
        'model': 'Qwen/Qwen3.5-9B',
        'prompt_template': ..., 'pooling': 'last_token', 'dim': 4096,
    }

Run:
    /home/trabbani/.venv-vllm/bin/python3 qwen_extract_features.py
"""

import argparse
import gzip
import json
import time
from pathlib import Path

import numpy as np
import torch

DATA = Path("data/LF-AmazonTitles-131K")
TRN_FILE = DATA / "raw" / "trn.json.gz"
TST_FILE = DATA / "raw" / "tst.json.gz"
DEFAULT_MODEL = "Qwen/Qwen3.5-9B"

PROMPT_TEMPLATE = (
    "Instruct: Predict commonly co-purchased Amazon products given this item.\n"
    "Title: {title}\n"
    "Description: {content}"
)


def build_prompt(title: str, content: str, char_limit: int) -> str:
    c = (content or "").strip()
    if len(c) > char_limit:
        c = c[:char_limit]
    return PROMPT_TEMPLATE.format(title=(title or "").strip(), content=c)


def load_split(path, char_limit):
    prompts, labels = [], []
    with gzip.open(path, "rt") as f:
        for line in f:
            r = json.loads(line)
            prompts.append(build_prompt(r.get("title", ""), r.get("content", ""), char_limit))
            labels.append(list(r["target_ind"]))
    return prompts, labels


def embed_split(llm, prompts, split_name):
    t0 = time.time()
    outputs = llm.embed(prompts)
    embs = np.stack([np.asarray(o.outputs.embedding, dtype=np.float32) for o in outputs])
    print(f"  {split_name}: {embs.shape}  in {time.time()-t0:.0f}s  "
          f"({embs.shape[0] / max(time.time()-t0, 1e-6):.0f} texts/s)")
    return embs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--out", default="qwen_features.pt")
    ap.add_argument("--max-model-len", type=int, default=2048)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    ap.add_argument("--char-limit", type=int, default=1500,
                    help="Hard char cap on content before tokenization.")
    args = ap.parse_args()

    print("Loading train + test products...")
    t0 = time.time()
    train_prompts, train_labels = load_split(TRN_FILE, args.char_limit)
    test_prompts, test_labels   = load_split(TST_FILE, args.char_limit)
    print(f"  train={len(train_prompts)}  test={len(test_prompts)}  ({time.time()-t0:.0f}s)")
    print(f"Prompt template:\n{PROMPT_TEMPLATE}\n")
    print(f"Sample train prompt:\n---\n{train_prompts[0][:400]}...\n---\n")

    print(f"Loading {args.model} via vLLM (task=embed)...")
    t0 = time.time()
    from vllm import LLM
    llm = LLM(
        model=args.model,
        runner="pooling",
        convert="embed",
        dtype="bfloat16",
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        trust_remote_code=True,
    )
    print(f"vLLM ready ({time.time()-t0:.0f}s)")

    print("\nEmbedding train split...")
    train_feats = embed_split(llm, train_prompts, "train")
    print("Embedding test split...")
    test_feats  = embed_split(llm, test_prompts, "test")

    dim = int(train_feats.shape[1])
    print(f"\nSaving to {args.out} ...")
    torch.save({
        "train_feats":   torch.from_numpy(train_feats.astype(np.float16)),
        "train_labels":  train_labels,
        "test_feats":    torch.from_numpy(test_feats.astype(np.float16)),
        "test_labels":   test_labels,
        "model":         args.model,
        "prompt_template": PROMPT_TEMPLATE,
        "pooling":       "last_token",
        "dim":           dim,
    }, args.out)
    import os
    print(f"  wrote {args.out}  ({os.path.getsize(args.out)/1e9:.2f} GB)")

    print("\nDone.")


if __name__ == "__main__":
    main()
