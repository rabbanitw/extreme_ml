"""
Generate synthetic training samples for a rare label using Qwen3.5.

Two-step flow:
  1. PLAN  — given the target label, its existing samples, and the *reverse
             neighborhood* (other products that share co-labels with our samples),
             the model proposes N distinct product categories to augment with.
  2. GENERATE — for each proposed category, the model writes a full synthetic
             sample (title + content) with that category pinned into the prompt.

Requires: pip install --user transformers accelerate huggingface_hub jinja2
First run downloads ~18 GB for Qwen3.5-9B. Run from the repo root.
"""

import argparse
import gzip
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import dataset_config

# Dataset-dependent paths — initialized from the default dataset at import time.
# main() (or gen_synthetic_vllm.main) overrides via _apply_dataset().
_default_cfg = dataset_config.get()
DATA = _default_cfg['data_dir']
VOCAB_FILE = DATA / "bow" / "Xf.txt"
TRN_FILE = DATA / "raw" / "trn.json.gz"
LBL_FILE = DATA / "raw" / "lbl.json.gz"

DEFAULT_MODEL_ID = "Qwen/Qwen3.5-9B"
NEIGHBORHOOD_CAP = 15


def _apply_dataset(name):
    """Switch module-level paths to a named dataset. Called from main() or from
    gen_synthetic_vllm.main() before load_resources() runs."""
    global DATA, VOCAB_FILE, TRN_FILE, LBL_FILE
    cfg = dataset_config.get(name)
    DATA = cfg['data_dir']
    VOCAB_FILE = DATA / "bow" / "Xf.txt"
    TRN_FILE = DATA / "raw" / "trn.json.gz"
    LBL_FILE = DATA / "raw" / "lbl.json.gz"
    return cfg


def load_resources():
    with open(VOCAB_FILE) as f:
        vocab = {line.strip() for line in f}

    label_titles = []
    with gzip.open(LBL_FILE, 'rt') as f:
        for line in f:
            label_titles.append(json.loads(line)['title'])

    freq = Counter()
    label_to_samples = defaultdict(list)
    with gzip.open(TRN_FILE, 'rt') as f:
        for i, line in enumerate(f):
            obj = json.loads(line)
            for lid in obj['target_ind']:
                freq[lid] += 1
            for lid in obj['target_ind']:
                label_to_samples[lid].append({
                    'idx': i,
                    'title': obj['title'],
                    'content': obj['content'],
                    'other_labels': [l for l in obj['target_ind'] if l != lid],
                })
    return vocab, label_titles, freq, label_to_samples


def pick_rare_label(freq, label_titles, target_freq):
    for lid, c in freq.items():
        if c == target_freq and label_titles[lid].strip():
            return lid
    return None


def collect_neighborhood(target_samples, label_to_samples, label_titles, cap=NEIGHBORHOOD_CAP):
    """Reverse neighbors: titles of other training samples that share a co-label with our target's samples."""
    exclude = {s['idx'] for s in target_samples}
    co_labels = set()
    for s in target_samples:
        co_labels.update(s['other_labels'])

    seen = set()
    out = []
    for co_lid in co_labels:
        for s in label_to_samples.get(co_lid, []):
            if s['idx'] in exclude or s['idx'] in seen:
                continue
            seen.add(s['idx'])
            out.append({'title': s['title'], 'via_co_label': label_titles[co_lid]})
            if len(out) >= cap:
                return out
    return out


def build_plan_prompt(label_title, existing, neighborhood, label_titles, n_categories):
    exist_lines = []
    for i, s in enumerate(existing, 1):
        others = [label_titles[l] for l in s['other_labels']][:3]
        exist_lines.append(
            f"{i}. {s['title']}"
            + (f"\n   Co-labels: {others}" if others else "")
        )
    existing_str = "\n".join(exist_lines)

    if neighborhood:
        nb_str = "\n".join(
            f"- {n['title']}  (via co-label: {n['via_co_label']!r})"
            for n in neighborhood
        )
    else:
        nb_str = "(none — existing samples have no other co-labels)"

    return f"""You are planning data augmentation for an Amazon product-recommendation model. Each training sample is an Amazon product; its labels are OTHER Amazon products that customers co-purchase with it.

TARGET LABEL:
"{label_title}"

EXISTING TRAINING SAMPLES (already map to this label):
{existing_str}

NEIGHBORHOOD — titles of other training samples that share a co-label with our existing samples. These are products customers also buy in this corner of the catalog, and they hint at the space of realistic co-purchases:
{nb_str}

Your task: propose {n_categories} distinct Amazon product CATEGORIES for synthetic samples that would plausibly be co-purchased with the target label, BUT whose categories are different from every existing sample above. Use the neighborhood to ground your intuition about what's actually bought here.

Rules:
- Each category must be a real Amazon product type (e.g. "vinyl LP album", "poetry book", "memoir", "concert film DVD", "band t-shirt", "cookbook", "action figure").
- No two categories should be the same.
- Do NOT propose a category that matches any existing sample above.

Output EXACTLY {n_categories} lines, in this format, nothing else:
1. <category name> — <one-sentence rationale>
2. <category name> — <one-sentence rationale>
...
"""


def parse_plan(text, n_expected):
    """Parse numbered 'N. category — rationale' lines.

    Prefer splitting on em/en dashes; fall back to the LAST ' - ' (padded hyphen)
    so hyphenated category words like 't-shirt' survive.
    """
    out = []
    for line in text.splitlines():
        line = line.strip()
        m_num = re.match(r"^\d+\.\s*(.+)$", line)
        if not m_num:
            continue
        body = m_num.group(1)
        cat, rat = body, ""
        # Prefer em/en dash
        for dash in ("—", "–"):
            if dash in body:
                cat, _, rat = body.partition(dash)
                break
        else:
            # Fall back to padded hyphen; use rpartition so 't-shirt - reason' parses as 't-shirt' + 'reason'
            if " - " in body:
                cat, _, rat = body.rpartition(" - ")
        out.append({'category': cat.strip().strip('"'), 'rationale': rat.strip()})
    return out[:n_expected]


def build_gen_prompt(label_title, existing, label_titles, categories):
    """Build a single prompt that asks for one sample per category in one output."""
    blocks = []
    for i, s in enumerate(existing, 1):
        content = s['content'].replace('\t', ' ')
        if len(content) > 900:
            content = content[:900] + " [truncated]"
        others = [label_titles[l] for l in s['other_labels']][:3]
        other_str = f"\nOther labels on this sample: {others}" if others else ""
        blocks.append(f"--- Existing sample {i} ---\nTitle: {s['title']}\nContent: {content}{other_str}")
    existing_str = "\n\n".join(blocks)

    cat_lines = "\n".join(
        f"  {i}. Category: {c['category']}\n     Rationale: {c['rationale']}"
        for i, c in enumerate(categories, 1)
    )
    n = len(categories)
    format_block = "\n\n".join(
        f"### SAMPLE {i}\nCATEGORY: {c['category']}\nTITLE: <product title, one line>\nCONTENT: <100-200 word product description>"
        for i, c in enumerate(categories, 1)
    )

    return f"""You are writing {n} synthetic training samples for an Amazon product-recommendation model, one per category.

TARGET LABEL (every synthetic sample must plausibly be co-purchased with this product):
"{label_title}"

EXISTING SAMPLES already mapping to this label (do NOT paraphrase any of them):
{existing_str}

THE {n} PINNED CATEGORIES (one sample each — each sample MUST be a product of its pinned category):
{cat_lines}

For EACH category, write a plausible Amazon product listing in that category. Use natural, conventional English in the voice of a real Amazon product description.

Output EXACTLY this format ({n} blocks, nothing else before, between, or after):

{format_block}
"""


def build_direct_gen_prompt(label_title, existing, neighborhood, label_titles, n):
    """Single-call, no-plan: ask the model to pick its own categories and write n samples.

    Used when n is small enough that the plan step is not worth its cost.
    Output format matches build_gen_prompt so parse_samples works unchanged.
    """
    blocks = []
    for i, s in enumerate(existing, 1):
        content = s['content'].replace('\t', ' ')
        if len(content) > 900:
            content = content[:900] + " [truncated]"
        others = [label_titles[l] for l in s['other_labels']][:3]
        other_str = f"\nOther labels on this sample: {others}" if others else ""
        blocks.append(f"--- Existing sample {i} ---\nTitle: {s['title']}\nContent: {content}{other_str}")
    existing_str = "\n\n".join(blocks)

    if neighborhood:
        nb_str = "\n".join(
            f"- {x['title']}  (via co-label: {x['via_co_label']!r})"
            for x in neighborhood
        )
    else:
        nb_str = "(none — existing samples have no other co-labels)"

    plural = "s" if n > 1 else ""
    distinct_clause = f"{n} DISTINCT product categories (no two alike)" if n > 1 else "1 product category"
    format_block = "\n\n".join(
        f"### SAMPLE {i}\nCATEGORY: <your chosen product category>\nTITLE: <product title, one line>\nCONTENT: <100-200 word product description>"
        for i in range(1, n + 1)
    )

    return f"""You are writing {n} synthetic training sample{plural} for an Amazon product-recommendation model. Each sample is a product that would plausibly be co-purchased with the TARGET LABEL but belongs to a DIFFERENT product category than any existing sample.

TARGET LABEL:
"{label_title}"

EXISTING SAMPLES already mapping to this label (do NOT paraphrase any of them; your samples must be in categories different from these):
{existing_str}

NEIGHBORHOOD — titles of other products that share a co-label with the existing samples. Use these to ground your intuition about what is realistically co-purchased here:
{nb_str}

Pick {distinct_clause} that would plausibly be co-purchased with the target. For each, write a plausible Amazon product listing in that category using natural, conventional English.

Output EXACTLY this format ({n} block{plural}, nothing else before, between, or after):

{format_block}
"""


def parse_samples(text, n_expected):
    """Extract one (category, title, content) per '### SAMPLE N' block.

    Robust to trailing junk and to the model echoing CATEGORY lines.
    """
    out = []
    blocks = re.split(r"###\s*SAMPLE\s*\d+", text)[1:]  # skip content before the first ###
    for b in blocks[:n_expected]:
        cat_m = re.search(r"CATEGORY:\s*(.+)", b)
        title_m = re.search(r"TITLE:\s*(.+)", b)
        content_m = re.search(r"CONTENT:\s*(.+?)(?=\n\s*###|\Z)", b, re.DOTALL)
        if not (title_m and content_m):
            out.append(None)
            continue
        out.append({
            'category': cat_m.group(1).strip() if cat_m else "",
            'title':   title_m.group(1).strip(),
            'content': content_m.group(1).strip(),
        })
    return out


def validate(text, vocab):
    words = re.findall(r"[a-z0-9]+", text.lower())
    oov = sorted({w for w in words if w not in vocab})
    in_vocab = sum(1 for w in words if w in vocab)
    coverage = in_vocab / max(len(words), 1)
    return len(words), oov, coverage


def chat(model, tokenizer, prompt, max_new=600):
    msgs = [{"role": "user", "content": prompt}]
    inputs = tokenizer.apply_chat_template(
        msgs,
        return_tensors="pt",
        add_generation_prompt=True,
        return_dict=True,
        enable_thinking=False,
    ).to(model.device)
    input_len = inputs["input_ids"].shape[-1]
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            pad_token_id=tokenizer.eos_token_id,
        )
    return tokenizer.decode(out[0][input_len:], skip_special_tokens=True)


def main():
    ap = argparse.ArgumentParser()
    dataset_config.add_argument(ap)
    ap.add_argument("--label-id", type=int, default=None,
                    help="Target label ID; default = first rare label with freq=target-freq")
    ap.add_argument("--label-ids", type=str, default=None,
                    help="Comma-separated list of label IDs to process in one run (model loaded once). Overrides --label-id / --target-freq.")
    ap.add_argument("--target-freq", type=int, default=3,
                    help="If --label-id / --label-ids not given, pick first label with this freq")
    ap.add_argument("--n-categories", type=int, default=None,
                    help="Override number of samples to generate. If unset, derived as max(0, target_count - freq(label)).")
    ap.add_argument("--target-count", type=int, default=5,
                    help="Per-label sample target: generate max(0, target_count - freq) new samples. Default 5.")
    ap.add_argument("--skip-plan-below", type=int, default=2,
                    help="If k < this value, skip the PLAN step and let the model pick its own categories in a single generate call. Default 2 (skip plan for k=1).")
    ap.add_argument("--fill-below", type=int, default=None,
                    help="Batch mode: process ALL labels with freq <= this value, sorted rarest-first. Resumes from existing --out-jsonl.")
    ap.add_argument("--max-labels", type=int, default=None,
                    help="Cap on labels processed in this run (useful for smoke tests under --fill-below).")
    ap.add_argument("--flush-every", type=int, default=10,
                    help="fsync the JSONL every N labels (and print a progress line). Default 10.")
    ap.add_argument("--model", type=str, default=DEFAULT_MODEL_ID)
    ap.add_argument("--out-jsonl", type=str, default="synthetic_samples.jsonl",
                    help="Append each generated sample (and parse failures) as a JSON line")
    args = ap.parse_args()

    import os, time

    if args.dataset:
        cfg = _apply_dataset(args.dataset)
        print(f"Dataset: {cfg['display_name']}")
    print("Loading resources...")
    t_res_0 = time.time()
    vocab, label_titles, freq, label_to_samples = load_resources()
    t_res = time.time() - t_res_0
    print(f"  vocab={len(vocab)}  labels={len(label_titles)}  labels_with_train={len(freq)}  ({t_res:.1f}s)")

    # --- Scan existing JSONL for resumability: count successful rows per label_id ---
    existing_written = {}  # label_id -> successful row count
    if os.path.exists(args.out_jsonl):
        with open(args.out_jsonl) as rf:
            for line in rf:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if r.get('parse_ok') and r.get('label_id') is not None:
                    existing_written[r['label_id']] = existing_written.get(r['label_id'], 0) + 1
        if existing_written:
            print(f"Resume: {sum(existing_written.values())} rows across {len(existing_written)} labels already in {args.out_jsonl}")

    # --- Resolve candidate label list ---
    if args.fill_below is not None:
        cands = sorted(
            (lid for lid, c in freq.items() if c <= args.fill_below),
            key=lambda lid: (freq[lid], lid),  # rarest-first (tie-break by id for determinism)
        )
        print(f"fill-below={args.fill_below}: {len(cands)} candidate labels (sorted rarest-first)")
    elif args.label_ids:
        cands = [int(x) for x in args.label_ids.split(',') if x.strip()]
    elif args.label_id is not None:
        cands = [args.label_id]
    else:
        first = pick_rare_label(freq, label_titles, args.target_freq)
        if first is None:
            raise SystemExit(f"No label found with freq={args.target_freq}")
        cands = [first]

    # --- Filter out labels already at target (accounting for existing JSONL rows) ---
    lids = []
    for lid in cands:
        need = args.target_count - (freq[lid] + existing_written.get(lid, 0))
        if need > 0:
            lids.append(lid)
    skipped = len(cands) - len(lids)
    if skipped:
        print(f"Skipping {skipped} labels already at >= target_count={args.target_count}")
    if args.max_labels is not None:
        lids = lids[:args.max_labels]
        print(f"--max-labels cap: processing first {len(lids)}")
    if not lids:
        print("Nothing to do.")
        return
    print(f"Labels to process this run: {len(lids)}  (first 5: {lids[:5]})")

    print(f"\nLoading {args.model}...")
    t_mod_0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, device_map="auto"
    )
    model.eval()
    t_mod = time.time() - t_mod_0
    print(f"Model on {model.device}  ({t_mod:.1f}s)")

    totals = {'wrote': 0, 'failed': 0, 'plan_s': 0.0, 'gen_s': 0.0}
    t_steady_0 = time.time()

    with open(args.out_jsonl, 'a') as out_f:
        for idx, lid in enumerate(lids, 1):
            # Adjust effective target_count so we only generate what's still missing.
            already = existing_written.get(lid, 0)
            eff_target = args.target_count  # process_label will compute k = target_count - freq
            # If some rows were written in a prior crash, derive a per-label override:
            if already:
                eff_target = args.target_count - already + freq[lid]
                # e.g. freq=1, target=5, already=2  →  eff=4  →  k = 4 - 1 = 3 (remaining)
            # Stash via a lightweight attribute swap (keep process_label API stable):
            orig_tc = args.target_count
            args.target_count = eff_target
            print(f"\n--- [{idx}/{len(lids)}] lid={lid}  freq={freq[lid]}  already_written={already}  eff_target={eff_target} ---")
            stats = process_label(
                lid, freq, label_titles, label_to_samples, vocab,
                model, tokenizer, args, out_f
            )
            args.target_count = orig_tc

            totals['wrote']  += stats['n_written']
            totals['failed'] += stats['n_failed']
            totals['plan_s'] += stats['plan_s']
            totals['gen_s']  += stats['gen_s']

            if idx % args.flush_every == 0 or idx == len(lids):
                out_f.flush()
                os.fsync(out_f.fileno())
                elapsed = time.time() - t_steady_0
                rate = idx / max(elapsed, 1e-6)
                eta_s = (len(lids) - idx) / max(rate, 1e-6)
                print(f"[checkpoint] {idx}/{len(lids)} labels  elapsed={elapsed/60:.1f}min  "
                      f"rate={rate*3600:.0f} lbl/h  ETA={eta_s/3600:.1f}h  "
                      f"wrote={totals['wrote']} failed={totals['failed']}", flush=True)

    total_steady = time.time() - t_steady_0
    print("\n" + "="*72 + "\nSUMMARY\n" + "="*72)
    print(f"One-time: resources={t_res:.1f}s  model_load={t_mod:.1f}s")
    print(f"Processed: {len(lids)} labels  wall={total_steady/60:.1f}min  "
          f"({total_steady/max(len(lids),1):.1f}s/label avg)")
    print(f"LM time split: plan={totals['plan_s']:.0f}s  gen={totals['gen_s']:.0f}s")
    print(f"Wrote={totals['wrote']}  Failed={totals['failed']}  → {args.out_jsonl}")


def process_label(lid, freq, label_titles, label_to_samples, vocab,
                  model, tokenizer, args, out_f):
    """Run plan+generate for a single label. Returns per-label timing/status dict."""
    import time
    title = label_titles[lid]
    samples = label_to_samples[lid]
    neighborhood = collect_neighborhood(samples, label_to_samples, label_titles)

    cur_freq = freq[lid]
    if args.n_categories is not None:
        k = args.n_categories
    else:
        k = max(0, args.target_count - cur_freq)

    print(f"Title: {title!r}")
    print(f"freq={cur_freq}  target_count={args.target_count}  →  k={k}")
    print(f"Reverse neighborhood size: {len(neighborhood)} (cap {NEIGHBORHOOD_CAP})")

    base = {'lid': lid, 'freq': cur_freq, 'k': k, 'skip_plan': False,
            'plan_s': 0.0, 'gen_s': 0.0, 'n_written': 0, 'n_failed': 0}
    if k == 0:
        print(f"Already has {cur_freq} >= {args.target_count}. Skipping.")
        return base

    skip_plan = k < args.skip_plan_below
    base['skip_plan'] = skip_plan

    # --- STEP 1: plan ---
    if skip_plan:
        print(f"STEP 1 — PLAN SKIPPED (k={k} < skip_plan_below={args.skip_plan_below})")
        categories = [{'category': None, 'rationale': None} for _ in range(k)]
    else:
        print("STEP 1 — PLAN")
        t0 = time.time()
        plan_reply = chat(model, tokenizer,
                          build_plan_prompt(title, samples, neighborhood, label_titles, k),
                          max_new=400)
        base['plan_s'] = time.time() - t0
        categories = parse_plan(plan_reply, k)
        print(f"  plan_s={base['plan_s']:.1f}  parsed_categories={len(categories)}")
        if not categories:
            print("[!] PLAN produced no parseable categories; aborting this label.")
            return base

    # --- STEP 2: generate ---
    mode = "DIRECT" if skip_plan else "PINNED"
    print(f"STEP 2 — GENERATE ({k} samples, {mode})")
    if skip_plan:
        gen_prompt = build_direct_gen_prompt(title, samples, neighborhood, label_titles, k)
    else:
        gen_prompt = build_gen_prompt(title, samples, label_titles, categories)
    t0 = time.time()
    try:
        reply = chat(model, tokenizer, gen_prompt, max_new=400 * k)
    except Exception as e:
        base['gen_s'] = time.time() - t0
        print(f"[!] GENERATE failed: {type(e).__name__}: {e}")
        out_f.write(json.dumps({
            'label_id': lid, 'label_title': title,
            'parse_ok': False, 'error': f"generate_exception: {type(e).__name__}: {e}"
        }) + "\n")
        return base
    base['gen_s'] = time.time() - t0
    print(f"  gen_s={base['gen_s']:.1f}")

    parsed = parse_samples(reply, k)
    for i, (cat, p) in enumerate(zip(categories, parsed), 1):
        pinned_cat = cat['category']
        if p is None:
            print(f"  [!] sample {i}: parse failed")
            out_f.write(json.dumps({
                'label_id': lid, 'label_title': title,
                'pinned_category': pinned_cat,
                'pinned_rationale': cat['rationale'],
                'parse_ok': False, 'error': 'block_missing_title_or_content'
            }) + "\n")
            base['n_failed'] += 1
            continue
        try:
            drift = bool(pinned_cat) and bool(p['category']) and \
                    p['category'].lower().strip() != pinned_cat.lower().strip()
            n_tokens, oov, coverage = validate(p['title'] + " " + p['content'], vocab)
            # Persist only what's needed downstream (encoder + single-label training).
            # Audit-only fields (label_title, pinned_rationale, emitted_category,
            # oov list) stay in stdout for inspection but aren't serialized.
            out_f.write(json.dumps({
                'label_id': lid,
                'pinned_category': pinned_cat,
                'category_drift': drift,
                'title': p['title'], 'content': p['content'],
                'n_tokens_wholeword': n_tokens,
                'whole_word_coverage': round(coverage, 4),
                'n_oov': len(oov),
                'parse_ok': True,
            }) + "\n")
            base['n_written'] += 1
            print(f"  sample {i}: TITLE={p['title'][:65]!r}  coverage={coverage:.0%}  drift={drift}  n_oov={len(oov)}")
        except Exception as e:
            print(f"  [!] sample {i}: error: {type(e).__name__}: {e}")
            out_f.write(json.dumps({
                'label_id': lid, 'label_title': title,
                'pinned_category': pinned_cat,
                'parse_ok': False,
                'error': f"{type(e).__name__}: {e}",
            }) + "\n")
            base['n_failed'] += 1
    return base


if __name__ == "__main__":
    main()
