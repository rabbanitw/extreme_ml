"""Retrieve-then-rerank zero-shot classifier for EURLex-4.3K.

Two-stage pipeline:
  1. RETRIEVE — embed doc + all 4,271 label titles with BGE-small, keep top-K
                candidates by cosine similarity.
  2. RERANK   — send the K candidates (compact prompt, ~1K tokens instead of
                20K) to Qwen3.5-9B via vLLM, ask for top-5.

Parses output with the same fuzzy-match logic as llm_classify.py; reports
P@1, P@5, and timing separately for retrieve and rerank.
"""

import argparse
import gzip
import json
import re
import time

import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from vllm import LLM, SamplingParams
from transformers import AutoTokenizer

import dataset_config


def _norm(s):
    return re.sub(r'\s+', ' ', s.strip().lower().strip('.,;:()[]"\''))


def parse_ids(text, title_to_id, k=5):
    out = []
    for m in re.finditer(r'^\s*\d+\s*[:\-.\)]\s*(.+?)\s*$', text, re.MULTILINE):
        title = m.group(1).strip().strip('"\'')
        lid = title_to_id.get(title)
        if lid is None:
            lid = title_to_id.get(_norm(title))
        if lid is not None and lid not in out:
            out.append(lid)
            if len(out) == k:
                break
    return out


def build_prompt(candidate_titles, doc_text, doc_max_chars):
    doc = (doc_text or '').replace('\t', ' ').replace('\n', ' ')
    if len(doc) > doc_max_chars:
        doc = doc[:doc_max_chars] + " [truncated]"
    cand_block = "\n".join(f"- {t}" for t in candidate_titles)
    return f"""You are classifying an EU legal document by EUROVOC concepts.

CANDIDATE CONCEPTS (pick the 5 most relevant from this list, verbatim):
{cand_block}

DOCUMENT:
{doc}

Output EXACTLY 5 lines, one "N: <concept name>" per line, most relevant first, and nothing else. Use the concept wording verbatim from the list above:
1: <concept name>
2: <concept name>
3: <concept name>
4: <concept name>
5: <concept name>
"""


def main():
    ap = argparse.ArgumentParser()
    dataset_config.add_argument(ap)
    ap.add_argument("--n-docs", type=int, default=10)
    ap.add_argument("--embed-model", type=str, default="BAAI/bge-small-en-v1.5")
    ap.add_argument("--llm-model", type=str, default="Qwen/Qwen3.5-9B")
    ap.add_argument("--top-k", type=int, default=50,
                    help="Retrieval candidates sent to the LM. Default 50.")
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--doc-max-chars", type=int, default=4000)
    args = ap.parse_args()

    cfg = dataset_config.get(args.dataset)
    data_dir = cfg['data_dir']

    # Labels
    label_titles = []
    with gzip.open(data_dir / 'raw' / 'lbl.json.gz', 'rt') as f:
        for line in f:
            label_titles.append(json.loads(line)['title'])
    N_LABELS = len(label_titles)
    title_to_id = {}
    for i, t in enumerate(label_titles):
        title_to_id.setdefault(t, i)
        title_to_id.setdefault(_norm(t), i)
    print(f"Labels: {N_LABELS}")

    # Test docs
    docs = []
    with gzip.open(data_dir / 'raw' / 'tst.json.gz', 'rt') as f:
        for i, line in enumerate(f):
            if i >= args.n_docs:
                break
            docs.append(json.loads(line))
    golds = [set(d['target_ind']) for d in docs]
    print(f"Test docs: {len(docs)}")

    # ─── Stage 1: embed + retrieve ───
    print(f"\nLoading embedder {args.embed_model!r}...")
    t0 = time.time()
    embedder = SentenceTransformer(args.embed_model, device='cuda')
    print(f"  loaded ({time.time()-t0:.1f}s)")

    t0 = time.time()
    label_embs = embedder.encode(label_titles, batch_size=256, normalize_embeddings=True,
                                 show_progress_bar=False, convert_to_numpy=True)
    print(f"Embedded {N_LABELS} labels ({time.time()-t0:.1f}s)  shape={label_embs.shape}")

    t0 = time.time()
    doc_texts = [(d.get('title', '') + ' ' + (d.get('content', '') or ''))[:args.doc_max_chars]
                 for d in docs]
    doc_embs = embedder.encode(doc_texts, batch_size=32, normalize_embeddings=True,
                               show_progress_bar=False, convert_to_numpy=True)
    embed_s = time.time() - t0
    print(f"Embedded {len(docs)} docs ({embed_s:.2f}s)")

    # cosine (normalized) = dot product
    t0 = time.time()
    sims = doc_embs @ label_embs.T                        # (N_docs, N_labels)
    topk = np.argpartition(-sims, args.top_k, axis=1)[:, :args.top_k]
    # sort each row's top-k by similarity descending
    topk_sorted = np.take_along_axis(
        topk,
        np.argsort(-np.take_along_axis(sims, topk, axis=1), axis=1),
        axis=1,
    )
    retrieve_s = time.time() - t0
    print(f"Retrieval ({retrieve_s*1000:.0f}ms)  top-{args.top_k} per doc")

    # Retrieval recall sanity
    hits1_ret = 0
    hits5_ret = 0
    gold_in_topk = 0
    for i, gold in enumerate(golds):
        cand = set(topk_sorted[i].tolist())
        if any(g in cand for g in list(gold)[:1]):
            hits1_ret += 1
        if any(g in cand for g in gold):
            hits5_ret += 1
        gold_in_topk += len(cand & gold)
    n = len(docs)
    print(f"  retrieval stats: gold-in-topk/doc avg={gold_in_topk/n:.2f}  "
          f"any-gold-in-topk={hits5_ret}/{n}")

    # ─── Stage 2: rerank via LLM ───
    candidate_titles_per_doc = [[label_titles[i] for i in topk_sorted[j]] for j in range(n)]
    prompts = [build_prompt(cands, d['content'], args.doc_max_chars)
               for cands, d in zip(candidate_titles_per_doc, docs)]

    print(f"\nLoading {args.llm_model} via vLLM...")
    t0 = time.time()
    # Free the embedder GPU memory before loading LLM
    del embedder
    torch.cuda.empty_cache()
    llm = LLM(
        model=args.llm_model, dtype="bfloat16",
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        enable_prefix_caching=True,
        trust_remote_code=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.llm_model)
    print(f"vLLM ready ({time.time()-t0:.1f}s)")

    rendered = []
    for p in prompts:
        msgs = [{"role": "user", "content": p}]
        rendered.append(tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False,
        ))
    approx_tok = len(tokenizer.encode(rendered[0]))
    print(f"Rendered prompt: ~{approx_tok} tokens (first doc)")

    sp = SamplingParams(temperature=0.0, max_tokens=200)
    t0 = time.time()
    outs = llm.generate(rendered, sp)
    gen_s = time.time() - t0
    print(f"LLM rerank: {gen_s:.2f}s  ({gen_s/n*1000:.0f}ms/doc)")

    # Eval
    hits1 = 0
    hits5 = 0
    parse_fail = 0
    for i, (o, gold) in enumerate(zip(outs, golds)):
        text = o.outputs[0].text
        pred = parse_ids(text, title_to_id)
        if len(pred) == 0:
            parse_fail += 1
        p1 = (pred[0] in gold) if pred else False
        p5 = any(pid in gold for pid in pred)
        hits1 += int(p1)
        hits5 += int(p5)
        gold_titles = [label_titles[g] for g in sorted(gold)[:5]]
        pred_titles = [label_titles[p] for p in pred]
        print(f'\n--- Doc {i}  celex={docs[i]["celex_id"]}  gold_size={len(gold)} ---')
        print(f'gold[:5]  : {gold_titles}')
        print(f'pred      : {pred_titles}')
        print(f'raw out   : {text[:200]!r}')
        print(f'p@1={p1}  p@5={p5}')

    print("\n" + "="*70)
    print(f"RESULTS  ({n} docs)")
    print(f"  P@1 (LLM rerank) = {hits1/n*100:.1f}%  ({hits1}/{n})")
    print(f"  P@5 (LLM rerank) = {hits5/n*100:.1f}%  ({hits5}/{n})")
    print(f"  parse fail        = {parse_fail}/{n}")
    print(f"  P@5 (retrieval-only upper bound) = {hits5_ret/n*100:.1f}%  ({hits5_ret}/{n})")
    print("="*70)
    print(f"Timing per doc (cache warm):")
    print(f"  embed         ~{embed_s/n*1000:.0f}ms")
    print(f"  retrieve      ~{retrieve_s/n*1000:.0f}ms")
    print(f"  LLM rerank    ~{gen_s/n*1000:.0f}ms")
    print(f"  total         ~{(embed_s+retrieve_s+gen_s)/n*1000:.0f}ms")


if __name__ == "__main__":
    main()
