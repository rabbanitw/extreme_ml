"""
Zero-training retrieval baseline via Qwen embeddings.

Idea: since both inputs and labels in LF-AmazonTitles-131K are Amazon products,
we can embed both and do nearest-neighbor retrieval in Qwen's latent space.
No classifier, no training — just "does the LLM already know which products
are co-purchased?"

Embeds:
  - all 131,073 label titles from raw/lbl.json.gz
  - all test products (title + content) from raw/tst.json.gz
via vLLM's embedding task. Then ranks labels per test product by cosine
similarity and reports pass@1 / pass@5 — the same metrics train_nn.py uses.

Runs as a single foreground script (~30 min on A100):
  /home/trabbani/.venv-vllm/bin/python3 qwen_embed_retrieve.py
"""

import argparse
import gzip
import json
import time
from pathlib import Path

import numpy as np
import torch

DATA = Path("data/LF-AmazonTitles-131K")
LBL_FILE = DATA / "raw" / "lbl.json.gz"
TST_FILE = DATA / "raw" / "tst.json.gz"
DEFAULT_MODEL = "Qwen/Qwen3.5-9B"


def load_label_titles():
    titles = []
    with gzip.open(LBL_FILE, "rt") as f:
        for line in f:
            titles.append(json.loads(line)["title"])
    return titles


def load_test(char_limit):
    """Load test products: join title + content, trim to char_limit."""
    texts, gts = [], []
    with gzip.open(TST_FILE, "rt") as f:
        for line in f:
            r = json.loads(line)
            t = r["title"]
            if r.get("content"):
                t = t + " " + r["content"]
            texts.append(t[:char_limit])
            gts.append(set(r["target_ind"]))
    return texts, gts


def embed_all(llm, texts, label_for_log):
    """Embed a list of strings via vLLM embedding task, return (N, D) float32 np."""
    t0 = time.time()
    outputs = llm.embed(texts)
    # outputs is a list of PoolingRequestOutput; embedding is on .outputs.embedding
    embs = np.array([o.outputs.embedding for o in outputs], dtype=np.float32)
    print(f"  {label_for_log}: embedded {len(texts)} texts → {embs.shape} in {time.time()-t0:.0f}s")
    return embs


def l2_normalize(x):
    n = np.linalg.norm(x, axis=1, keepdims=True).clip(1e-8)
    return x / n


def retrieve(test_embs_np, label_embs_np, gts, topk=5, batch=256):
    """For each test row, score against all labels and compute pass@1 / pass@5.

    Uses CUDA matmul in batches to keep memory bounded (labels = ~131K × D stays on GPU).
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    labels_t = torch.from_numpy(label_embs_np).to(device).T  # (D, N_LABELS)
    n = len(test_embs_np)
    p1 = p5 = 0
    per_label_hit = np.zeros(label_embs_np.shape[0], dtype=np.int32)

    t0 = time.time()
    for i in range(0, n, batch):
        tb = torch.from_numpy(test_embs_np[i : i + batch]).to(device)  # (B, D)
        scores = tb @ labels_t  # (B, N_LABELS)
        top = torch.topk(scores, topk, dim=1).indices.cpu().numpy()
        for j in range(top.shape[0]):
            gt = gts[i + j]
            if top[j, 0] in gt:
                p1 += 1
            if any(int(l) in gt for l in top[j]):
                p5 += 1
            for l in top[j]:
                if int(l) in gt:
                    per_label_hit[int(l)] += 1

    p1_pct = 100 * p1 / n
    p5_pct = 100 * p5 / n
    print(f"Scored {n} test rows in {time.time()-t0:.0f}s")
    return p1_pct, p5_pct, per_label_hit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--max-model-len", type=int, default=2048)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    ap.add_argument("--embed-char-limit", type=int, default=1500,
                    help="Hard char cap on test text before tokenization; keeps long content from blowing past max-model-len.")
    ap.add_argument("--out", default="retrieval_results.json")
    ap.add_argument("--save-embeddings", action="store_true",
                    help="Also save label_embs.npy + test_embs.npy (can be reused if we iterate on scoring).")
    args = ap.parse_args()

    print("Loading label titles...")
    labels = load_label_titles()
    print(f"  {len(labels)} labels")

    print("Loading test products...")
    tests, gts = load_test(args.embed_char_limit)
    print(f"  {len(tests)} test products, char-limit {args.embed_char_limit}")

    print(f"\nLoading {args.model} via vLLM (task=embed)...")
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

    print("\nEmbedding labels...")
    label_embs = embed_all(llm, labels, "labels")
    print("Embedding test products...")
    test_embs = embed_all(llm, tests, "test")

    if args.save_embeddings:
        np.save("label_embs.npy", label_embs.astype(np.float16))
        np.save("test_embs.npy", test_embs.astype(np.float16))
        print("Saved label_embs.npy + test_embs.npy (float16)")

    print("\nNormalizing + scoring (cosine similarity via matmul)...")
    label_embs = l2_normalize(label_embs)
    test_embs = l2_normalize(test_embs)
    p1, p5, per_label_hit = retrieve(test_embs, label_embs, gts, topk=5)

    print("\n" + "=" * 60 + f"\nRETRIEVAL RESULTS ({len(tests)} test products, {len(labels)} labels)\n" + "=" * 60)
    print(f"pass@1 = {p1:.2f}%")
    print(f"pass@5 = {p5:.2f}%")

    # Compare to BoW+FC at peak (~26% p@1 / 41% p@5 at round 20 of the baseline we just ran).
    print("\nBoW+FC peak was ~26% p@1 / 41% p@5 (baseline, hidden=128, round 20).")
    if p1 > 26:
        print("→ Retrieval alone beats BoW+FC. Qwen's embedding space carries this task.")
    else:
        print("→ Retrieval below BoW+FC peak. Worth trying a trained head on these embeddings next.")

    summary = {
        "model": args.model,
        "n_labels": len(labels),
        "n_test": len(tests),
        "pass_at_1": p1,
        "pass_at_5": p5,
        "embed_char_limit": args.embed_char_limit,
        "max_model_len": args.max_model_len,
    }
    with open(args.out, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
