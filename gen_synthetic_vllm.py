"""
vLLM variant of gen_synthetic.py.

Drop-in replacement for the HuggingFace `model.generate()` loop: same CLI,
same output format (synthetic_samples.jsonl with identical keys), same
resumability semantics — but batches many labels into each vLLM call so
the GPU stays saturated instead of idling between per-label requests.

Throughput (rough, from vLLM-vs-HF benchmarks for 9B-class bf16 on A100-40GB):
  current HF path      ~230 labels/h  (measured)
  this script, bf16    ~700-1000 labels/h   (3-5× expected)
  + H100 bf16          ~1500-1700 labels/h
  + H100 FP8           ~2500+ labels/h

Install (requires matching torch/CUDA):
  pip install --user vllm

Usage (same flags as gen_synthetic.py plus a few vLLM-specific knobs):
  python3 gen_synthetic_vllm.py --fill-below 5 --n-categories 1 --target-count 6 \\
                                --batch-size 32 --flush-every 32

  # On H100, add FP8 quantization for another ~1.5-2× (no effect on A100):
  python3 gen_synthetic_vllm.py --fill-below 5 --n-categories 1 --target-count 6 \\
                                --quantization fp8

Notes:
- Shares all prompt builders / parsers / validators with gen_synthetic.py via
  import; if prompt structure changes there, behaviour stays in sync.
- `--batch-size` sets how many labels are pipelined into one vLLM `generate()`
  call; vLLM schedules concurrency internally. Defaults to 32. Bigger batches
  help more when KV-cache pressure is low (short prompts / short outputs).
"""

import argparse
import json
import os
import time

import dataset_config

# Import everything stable from the reference variant.
import gen_synthetic
from gen_synthetic import (
    NEIGHBORHOOD_CAP,
    load_resources, pick_rare_label, collect_neighborhood,
    build_plan_prompt, parse_plan,
    build_gen_prompt, build_direct_gen_prompt, parse_samples,
    validate,
)

DEFAULT_MODEL_ID = "Qwen/Qwen3.5-9B"


def _apply_chat_template(tokenizer, prompts):
    """Wrap each raw prompt as a 1-turn user message and render via chat template."""
    out = []
    for p in prompts:
        msgs = [{"role": "user", "content": p}]
        out.append(
            tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        )
    return out


def batch_chat(llm, tokenizer, prompts, max_tokens_per_prompt):
    """Run a batched vLLM generation.

    max_tokens_per_prompt: either a single int (applied to all) or a list with
    one int per prompt (enables heterogeneous token budgets so k=1 items
    finish quickly even when batched with k=4 items).
    """
    from vllm import SamplingParams
    formatted = _apply_chat_template(tokenizer, prompts)
    if isinstance(max_tokens_per_prompt, int):
        sp = SamplingParams(temperature=0.7, top_p=0.9, max_tokens=max_tokens_per_prompt)
    else:
        sp = [
            SamplingParams(temperature=0.7, top_p=0.9, max_tokens=mt)
            for mt in max_tokens_per_prompt
        ]
    outs = llm.generate(formatted, sp)
    # vLLM preserves input order in RequestOutput list
    return [o.outputs[0].text for o in outs]


def build_args():
    ap = argparse.ArgumentParser()
    dataset_config.add_argument(ap)
    # --- CLI matches gen_synthetic.py so invocations are interchangeable ---
    ap.add_argument("--label-id", type=int, default=None)
    ap.add_argument("--label-ids", type=str, default=None)
    ap.add_argument("--target-freq", type=int, default=3)
    ap.add_argument("--n-categories", type=int, default=None)
    ap.add_argument("--target-count", type=int, default=5)
    ap.add_argument("--skip-plan-below", type=int, default=2)
    ap.add_argument("--fill-below", type=int, default=None)
    ap.add_argument("--max-labels", type=int, default=None)
    ap.add_argument("--flush-every", type=int, default=32,
                    help="fsync + progress log every N labels. Default 32 (typical batch size).")
    ap.add_argument("--model", type=str, default=DEFAULT_MODEL_ID)
    ap.add_argument("--out-jsonl", type=str, default="synthetic_samples.jsonl")
    # --- vLLM-specific ---
    ap.add_argument("--batch-size", type=int, default=32,
                    help="Labels per vLLM call. vLLM handles actual concurrency "
                         "via continuous batching; this caps the queue depth.")
    ap.add_argument("--quantization", type=str, default=None,
                    help="vLLM quantization (e.g. 'fp8' on H100). Unset on A100.")
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    ap.add_argument("--max-model-len", type=int, default=8192,
                    help="Max sequence length. 8192 is plenty for our prompts + outputs.")
    return ap.parse_args()


def scan_existing(out_jsonl):
    """Count successful synthetic rows per label_id from an existing JSONL."""
    existing = {}
    if not os.path.exists(out_jsonl):
        return existing
    with open(out_jsonl) as rf:
        for line in rf:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get('parse_ok') and r.get('label_id') is not None:
                existing[r['label_id']] = existing.get(r['label_id'], 0) + 1
    return existing


def resolve_candidates(args, freq, label_titles):
    if args.fill_below is not None:
        return sorted(
            (lid for lid, c in freq.items() if c <= args.fill_below),
            key=lambda lid: (freq[lid], lid),
        )
    if args.label_ids:
        return [int(x) for x in args.label_ids.split(',') if x.strip()]
    if args.label_id is not None:
        return [args.label_id]
    first = pick_rare_label(freq, label_titles, args.target_freq)
    if first is None:
        raise SystemExit(f"No label found with freq={args.target_freq}")
    return [first]


def prepare_batch_items(batch_lids, args, freq, label_titles, label_to_samples):
    """For each label, resolve k and stash per-label context.

    Returns two lists:
      direct_items: labels taking the skip-plan path (k < skip_plan_below)
      plan_items:   labels needing a PLAN call first
    Each item is a tuple:
      (lid, title, samples, neighborhood, cur_freq, k)
    """
    direct_items, plan_items = [], []
    for lid in batch_lids:
        title = label_titles[lid]
        samples = label_to_samples[lid]
        neigh = collect_neighborhood(samples, label_to_samples, label_titles)
        cur_freq = freq[lid]
        k = args.n_categories if args.n_categories is not None \
            else max(0, args.target_count - cur_freq)
        if k == 0:
            continue
        entry = (lid, title, samples, neigh, cur_freq, k)
        if k < args.skip_plan_below:
            direct_items.append(entry)
        else:
            plan_items.append(entry)
    return direct_items, plan_items


def write_row(out_f, lid, pinned_cat, parsed, vocab, totals):
    if parsed is None:
        out_f.write(json.dumps({
            'label_id': lid, 'pinned_category': pinned_cat,
            'parse_ok': False, 'error': 'block_missing_title_or_content'
        }) + "\n")
        totals['failed'] += 1
        return
    drift = bool(pinned_cat) and bool(parsed['category']) and \
            parsed['category'].lower().strip() != pinned_cat.lower().strip()
    n_tokens, oov, coverage = validate(parsed['title'] + " " + parsed['content'], vocab)
    out_f.write(json.dumps({
        'label_id': lid,
        'pinned_category': pinned_cat,
        'category_drift': drift,
        'title': parsed['title'], 'content': parsed['content'],
        'n_tokens_wholeword': n_tokens,
        'whole_word_coverage': round(coverage, 4),
        'n_oov': len(oov),
        'parse_ok': True,
    }) + "\n")
    totals['wrote'] += 1


def main():
    # Fail fast with a clean error if vLLM isn't installed.
    try:
        from vllm import LLM  # noqa: F401
    except ImportError:
        raise SystemExit(
            "vLLM is required for gen_synthetic_vllm.py. Install with:\n"
            "    pip install --user vllm\n"
            "Or use gen_synthetic.py (HuggingFace transformers) as a fallback."
        )

    args = build_args()

    if args.dataset:
        cfg = gen_synthetic._apply_dataset(args.dataset)
        print(f"Dataset: {cfg['display_name']}")

    print("Loading resources...")
    t0 = time.time()
    vocab, label_titles, freq, label_to_samples = load_resources()
    print(f"  vocab={len(vocab)}  labels={len(label_titles)}  ({time.time()-t0:.1f}s)")

    existing = scan_existing(args.out_jsonl)
    if existing:
        print(f"Resume: {sum(existing.values())} rows across {len(existing)} labels in {args.out_jsonl}")

    cands = resolve_candidates(args, freq, label_titles)
    lids = [lid for lid in cands
            if args.target_count - (freq[lid] + existing.get(lid, 0)) > 0]
    skipped = len(cands) - len(lids)
    if skipped:
        print(f"Skipping {skipped} labels already at >= target_count={args.target_count}")
    if args.max_labels is not None:
        lids = lids[:args.max_labels]
        print(f"--max-labels cap: processing first {len(lids)}")
    if not lids:
        print("Nothing to do.")
        return
    print(f"Labels to process: {len(lids)}  (batch_size={args.batch_size})")

    print(f"\nLoading {args.model} via vLLM...")
    t0 = time.time()
    from vllm import LLM
    from transformers import AutoTokenizer
    llm_kwargs = dict(
        model=args.model, dtype="bfloat16",
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        trust_remote_code=True,
    )
    if args.quantization:
        llm_kwargs['quantization'] = args.quantization
    llm = LLM(**llm_kwargs)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    print(f"vLLM ready ({time.time()-t0:.1f}s)")

    totals = {'wrote': 0, 'failed': 0}
    t_steady_0 = time.time()
    processed = 0
    last_checkpoint = 0

    with open(args.out_jsonl, 'a') as out_f:
        for bstart in range(0, len(lids), args.batch_size):
            batch_lids = lids[bstart:bstart + args.batch_size]
            direct_items, plan_items = prepare_batch_items(
                batch_lids, args, freq, label_titles, label_to_samples
            )

            # --- PLAN phase (batched) ---
            plan_categories = {}  # lid -> list[dict] | None
            if plan_items:
                plan_prompts = [
                    build_plan_prompt(t, s, n, label_titles, k)
                    for (_, t, s, n, _, k) in plan_items
                ]
                try:
                    plan_replies = batch_chat(llm, tokenizer, plan_prompts, max_tokens_per_prompt=400)
                    for (lid, _, _, _, _, k), reply in zip(plan_items, plan_replies):
                        cats = parse_plan(reply, k)
                        plan_categories[lid] = cats if cats else None
                except Exception as e:
                    print(f"[!] PLAN batch failed ({type(e).__name__}: {str(e)[:200]}); "
                          f"skipping {len(plan_items)} labels in this batch's plan path",
                          flush=True)
                    for (lid, _, _, _, _, _) in plan_items:
                        out_f.write(json.dumps({
                            'label_id': lid, 'parse_ok': False,
                            'error': f"plan_batch_failed: {type(e).__name__}"
                        }) + "\n")
                        totals['failed'] += 1
                        plan_categories[lid] = None  # forces gen-phase to skip

            # --- Build GEN phase inputs ---
            gen_meta = []     # per-request: (lid, categories_list, k)
            gen_prompts = []
            gen_max_tokens = []
            for (lid, title, samples, neigh, cur_freq, k) in direct_items:
                cats = [{'category': None, 'rationale': None}] * k
                gen_prompts.append(build_direct_gen_prompt(title, samples, neigh, label_titles, k))
                gen_meta.append((lid, cats, k))
                gen_max_tokens.append(400 * k)
            for (lid, title, samples, neigh, cur_freq, k) in plan_items:
                cats = plan_categories.get(lid)
                if cats is None:
                    out_f.write(json.dumps({
                        'label_id': lid, 'parse_ok': False, 'error': 'plan_no_parseable_categories'
                    }) + "\n")
                    totals['failed'] += 1
                    continue
                gen_prompts.append(build_gen_prompt(title, samples, label_titles, cats))
                gen_meta.append((lid, cats, k))
                gen_max_tokens.append(400 * k)

            # --- GENERATE phase (batched) ---
            if gen_prompts:
                try:
                    gen_replies = batch_chat(llm, tokenizer, gen_prompts, max_tokens_per_prompt=gen_max_tokens)
                    for (lid, cats, k), reply in zip(gen_meta, gen_replies):
                        parsed = parse_samples(reply, k)
                        for cat, p in zip(cats, parsed):
                            write_row(out_f, lid, cat['category'], p, vocab, totals)
                except Exception as e:
                    print(f"[!] GENERATE batch failed ({type(e).__name__}: {str(e)[:200]}); "
                          f"logging {len(gen_meta)} labels as failed and continuing",
                          flush=True)
                    for (lid, cats, k) in gen_meta:
                        out_f.write(json.dumps({
                            'label_id': lid, 'parse_ok': False,
                            'error': f"gen_batch_failed: {type(e).__name__}"
                        }) + "\n")
                        totals['failed'] += k

            processed = bstart + len(batch_lids)
            if processed - last_checkpoint >= args.flush_every or processed >= len(lids):
                out_f.flush()
                os.fsync(out_f.fileno())
                elapsed = time.time() - t_steady_0
                rate = processed / max(elapsed, 1e-6)
                eta_s = (len(lids) - processed) / max(rate, 1e-6)
                print(f"[checkpoint] {processed}/{len(lids)} labels  elapsed={elapsed/60:.1f}min  "
                      f"rate={rate*3600:.0f} lbl/h  ETA={eta_s/3600:.1f}h  "
                      f"wrote={totals['wrote']} failed={totals['failed']}", flush=True)
                last_checkpoint = processed

    total = time.time() - t_steady_0
    print("\n" + "="*72 + "\nSUMMARY\n" + "="*72)
    print(f"Steady-state: {total/60:.1f} min over {len(lids)} labels  "
          f"({total/max(len(lids),1):.2f}s/label avg)")
    print(f"Wrote={totals['wrote']}  Failed={totals['failed']}  → {args.out_jsonl}")


if __name__ == "__main__":
    main()
