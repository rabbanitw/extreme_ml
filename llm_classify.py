"""LLM-as-classifier for EURLex-4.3K test docs.

Prompt: shared 4,271-label EUROVOC list prefix + per-doc text tail.
Structured output: "1: <id>\n2: <id>\n..." parsed deterministically into
5 int label IDs for apples-to-apples P@1 / P@5 scoring with train_nn.py.

vLLM with prefix caching so the ~18K-token label block is prefill-cached once.
Label block goes BEFORE the doc text so every prompt shares that prefix.

Usage:
    /home/trabbani/.venv-vllm/bin/python3 llm_classify.py \\
        --dataset eurlex-4.3k --n-docs 10 --model Qwen/Qwen3.5-4B
"""

import argparse
import gzip
import json
import re
import time
from collections import Counter

from vllm import LLM, SamplingParams
from transformers import AutoTokenizer

import dataset_config


def build_label_block(label_titles):
    # No [id] prefix — saves ~5-15K tokens on Qwen tokenizer. We ask the LM to
    # output label titles verbatim; Python-side fuzzy match maps back to IDs.
    return "\n".join(f"- {t}" for t in label_titles)


def build_prompt(label_block, doc_text, doc_max_chars):
    doc = (doc_text or '').replace('\t', ' ').replace('\n', ' ')
    if len(doc) > doc_max_chars:
        doc = doc[:doc_max_chars] + " [truncated]"
    return f"""You are classifying EU legal documents by EUROVOC concepts.

EUROVOC CONCEPTS (pick the 5 most relevant for the document below, from this list only):
{label_block}

DOCUMENT:
{doc}

Output EXACTLY 5 lines, one "N: <concept name>" per line, most relevant first, and nothing else. Use the concept wording verbatim from the list above:
1: <concept name>
2: <concept name>
3: <concept name>
4: <concept name>
5: <concept name>
"""


def _norm(s):
    return re.sub(r'\s+', ' ', s.strip().lower().strip('.,;:()[]"\''))


def parse_ids(text, title_to_id, k=5):
    """Extract up to k unique label IDs from 'N: title' lines via exact then
    case-insensitive match against title_to_id."""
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


def main():
    ap = argparse.ArgumentParser()
    dataset_config.add_argument(ap)
    ap.add_argument("--n-docs", type=int, default=10)
    ap.add_argument("--model", type=str, default="Qwen/Qwen3.5-4B")
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    ap.add_argument("--max-model-len", type=int, default=32768)
    ap.add_argument("--doc-max-chars", type=int, default=6000,
                    help="Truncate doc text to this many chars (~1500 tokens).")
    args = ap.parse_args()

    cfg = dataset_config.get(args.dataset)
    data_dir = cfg['data_dir']

    # Labels
    label_titles = []
    with gzip.open(data_dir / 'raw' / 'lbl.json.gz', 'rt') as f:
        for line in f:
            label_titles.append(json.loads(line)['title'])
    N_LABELS = len(label_titles)
    # Both exact and normalized key -> id (exact preferred; norm catches case/punct drift)
    title_to_id = {}
    for i, t in enumerate(label_titles):
        title_to_id.setdefault(t, i)
        title_to_id.setdefault(_norm(t), i)
    label_block = build_label_block(label_titles)
    print(f"Labels: {N_LABELS}  label-block: {len(label_block)} chars")

    # Test docs
    docs = []
    with gzip.open(data_dir / 'raw' / 'tst.json.gz', 'rt') as f:
        for i, line in enumerate(f):
            if i >= args.n_docs:
                break
            docs.append(json.loads(line))
    print(f"Test docs: {len(docs)}")

    prompts = [build_prompt(label_block, d['content'], args.doc_max_chars) for d in docs]
    golds = [set(d['target_ind']) for d in docs]

    # vLLM
    print(f"\nLoading {args.model} via vLLM...")
    t0 = time.time()
    llm = LLM(
        model=args.model,
        dtype="bfloat16",
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        enable_prefix_caching=True,
        trust_remote_code=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    print(f"vLLM ready ({time.time()-t0:.1f}s)")

    # Chat-template render. Disable Qwen3.5 thinking mode — otherwise the model
    # emits a long chain-of-thought that eats the token budget before any
    # structured answer appears.
    rendered = []
    for p in prompts:
        msgs = [{"role": "user", "content": p}]
        rendered.append(tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False,
        ))
    approx_tok = len(tokenizer.encode(rendered[0]))
    print(f"Rendered prompt: ~{approx_tok} tokens (first doc)")

    sp = SamplingParams(temperature=0.0, max_tokens=200)

    # Warm the prefix cache with a single request first (so the 18K-token
    # label block is prefilled and cached), then time the remaining batch.
    print("\nPriming prefix cache with 1 doc...")
    t_prime = time.time()
    _ = llm.generate([rendered[0]], sp)
    prime_s = time.time() - t_prime
    print(f"  prime run (includes first prefill): {prime_s:.1f}s")

    print(f"\nBatch-generating {len(rendered)} docs (prefix cache warm)...")
    t_gen = time.time()
    outs = llm.generate(rendered, sp)
    gen_s = time.time() - t_gen
    print(f"  all-docs batch: {gen_s:.1f}s  ({gen_s/len(outs):.2f}s/doc)")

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
        print(f'gold[:5]: {gold_titles}')
        print(f'pred    : {pred_titles}')
        print(f'raw out : {text[:200]!r}')
        print(f'p@1={p1}  p@5={p5}')

    n = len(outs)
    print("\n" + "="*70)
    print(f"RESULTS  ({n} docs)")
    print(f"  P@1        = {hits1/n*100:.1f}%  ({hits1}/{n})")
    print(f"  P@5        = {hits5/n*100:.1f}%  ({hits5}/{n})")
    print(f"  parse fail = {parse_fail}/{n}")
    print("="*70)
    print(f"Timing (after vLLM warmup):")
    print(f"  prime (first prefill + gen):   {prime_s:.2f}s")
    print(f"  batch of {n} (cache warm):          {gen_s:.2f}s  ({gen_s/n*1000:.0f}ms/doc)")


if __name__ == "__main__":
    main()
