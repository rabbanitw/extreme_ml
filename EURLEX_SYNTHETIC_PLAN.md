# EURLex-4.3K Synthetic Sample Plan

Augment the 45,000-doc EURLex-4.3K training set with LM-generated synthetic
samples to improve test performance on rare and zero-shot EUROVOC labels.

## Dataset recap (`data/EURLex-4.3K/`, built from Chalkidis 2019 EURLEX57K)

- 45,000 train / 6,000 val / 6,000 test docs
- 4,271 EUROVOC labels; avg 5.07 labels/doc; avg 729 words/doc
- Heavy-tailed label distribution: median freq = 7, 17% singletons,
  **163 labels are zero-shot at test time** (appear in test but never in train)
- 4,108 labels are seen at least once in train

## Goal

Generate one synthetic sample per label so every label has ≥ 1 training
example, plus pad out the singletons where marginal ROI is highest. This
is the "+1 per label" strategy, reused from the LF-AmazonTitles pipeline.

## Stages

### Stage 1 — Prompt rewrite + 100-label pilot

The existing `gen_synthetic.py` / `gen_synthetic_vllm.py` prompts are written
for Amazon product recommendation ("write a product listing customers would
co-purchase with the target product"). EURLex needs legal-document prompts:

- PLAN step: "propose N distinct EU legislative instrument types (Commission
  Implementing Regulation, Directive, Decision, Recommendation, etc.) that
  would plausibly be annotated with this EUROVOC concept"
- GEN step: emit `(title, body)` pairs where the title resembles real EUR-Lex
  titles and the body resembles recitals + articles
- Existing-sample context: truncate main body heavily (legal docs are long)

Pilot: 100 labels drawn from the `3 ≤ freq ≤ 10` bucket. Run, then manually
inspect 10 outputs for realism (EUR-Lex-style, EUROVOC-topic fit) and
WordPiece coverage (≥ 90% target, matching the Amazon run).

### Stage 2 — +1 per in-train label (main run)

For each of 4,108 labels with `freq ≥ 1`, generate 1 synthetic sample.

```bash
python3 gen_synthetic_vllm.py --dataset eurlex-4.3k \
    --fill-below 10000 --n-categories 1 --target-count 10000 \
    --batch-size 32 --flush-every 32 \
    --gpu-memory-utilization 0.85 --max-model-len 8192
```

(The trick from the Amazon run — `--target-count` absurdly high and
`--n-categories 1` — produces exactly "+1 per label regardless of current
freq". Same flags as `HANDOFF.md` documents.)

Expected output: ~4,108 rows of `synthetic_samples.jsonl`. ~15–25 min on
A100-40GB.

### Stage 3 — Zero-shot labels (163 labels with `freq = 0`)

These have no seed document, so the plan/generate flow needs a third variant:
**label-only prompting** — given just the EUROVOC concept title (and
optionally a short EUROVOC thesaurus definition), generate one plausible EU
legal doc. Separate pass, ~5–10 min.

### Stage 4 — Encode + train + A/B

```bash
python3 text_to_bow.py --dataset eurlex-4.3k \
    --from-jsonl synthetic_samples.jsonl --out synthetic_bow.pt

python3 train_nn.py --dataset eurlex-4.3k \
    --synthetic-pt synthetic_bow.pt          # real + synthetic
python3 train_nn.py --dataset eurlex-4.3k    # real only — baseline
```

Train with the existing expanded-CE loss. Report P@1 / P@5 on test, plus the
bottom-20 least-correct labels (same as the `train_nn.py --bottom20` stats).

## Model

**Qwen/Qwen3.5-9B** in bf16 via vLLM — same configuration as the Amazon run.
Known throughput (~18K labels/h at k=1 on A100), proven output quality,
fits A100-40GB (~18 GB model + ~4 GB KV cache at max-model-len=8192).

Environment: fresh VM needs
- `/home/trabbani/.venv-vllm` rebuilt (vLLM 0.19.1, torch 2.10.0+cu128 — per
  the HANDOFF notes)
- Qwen3.5-9B re-downloaded to `~/.cache/huggingface/hub/` (~18 GB)
- ~5 min vLLM warmup on each run

Fallback if 9B output quality is weak on legal jargon: Qwen3.5-72B (60 GB
bf16, needs H100 or 2×A100).

## Scope budget

| Stage | Wall time | Notes |
|---|---|---|
| 1. Prompt rewrite + 100-label pilot | 1–2 hr | human-in-the-loop review |
| 2. +1 per in-train label | 15–25 min | 4,108 rows |
| 3. Zero-shot pass | 5–10 min | 163 rows |
| 4. Encode + train + A/B | 1–2 hr | depends on epoch count |
| **Total** | **~3–5 hr** | end-to-end |

## Decisions baked in

- **+1 per label, not fill-to-K.** Per the Amazon run's observation:
  singletons often classify correctly in test, so marginal value of sample #2
  is high relative to sample #1. Lower compute, smaller risk of synthetic
  overwhelming real samples for any one class.
- **Qwen3.5-9B, not 72B.** Match Amazon run, cheaper to restart. Escalate only
  if the pilot shows clear weakness.
- **BERT WordPiece vocab.** Locked in by `data/EURLex-4.3K/bow/Xf.txt`
  (30,522 tokens). Synthetic text validated against this vocab.
- **Zero-shots handled separately, not rolled into main batch.** They need a
  distinct prompt (no seed sample), so a separate code path is cleaner than
  trying to unify.
- **Gen_synthetic scripts stay dataset-agnostic at the CLI layer.** Domain
  language lives in prompt templates selected via `--dataset` (+
  `dataset_config.DATASETS[*]['domain']`).
