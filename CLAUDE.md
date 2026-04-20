# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

Extreme multi-label classification experiments on **LF-AmazonTitles-131K** (131,073 labels, 294,805 training samples, 40,000 BoW features). Each sample is an Amazon product (title + content); labels are OTHER Amazon products co-purchased with it — so this is a product-to-product recommendation task, not review sentiment. Reference: Yen et al., 2018.

## On-disk dataset layout (`data/LF-AmazonTitles-131K/`)

- `bow/train.txt`, `bow/test.txt` — sparse BoW + labels. Header: `num_samples num_features num_labels`. Data lines: `label1,label2,... feat_id:value feat_id:value ...` (labels comma-separated, before the first space; feature values are TF-IDF floats, not binary).
- `bow/Xf.txt` — vocabulary, 40K lines, line number = feature ID (0-indexed), WordPiece/BERT subwords.
- `raw/lbl.json.gz` — JSONL of label metadata; line index = label ID, `title` is the label string.
- `raw/trn.json.gz` — JSONL of training products with `title`, `content`, `target_ind`.

## Scripts (independent entry points, not a library — all assume CWD = repo root)

Classification:
- `train_nn.py` — 1-hidden FC net `40000 → HIDDEN(256) → 131073`. Trains with **expanded-CE** (for each multi-label sample, replicate its logits once per positive label and sum CE) instead of BCE over 131K — BCE on CPU is prohibitively slow. Adam with linear warmup 1e-5 → 1e-3 over rounds 1–200, flat thereafter. `N_ROUNDS=600`, `EVAL_ROUNDS=[10,50,100,200,400,600]`. Eval reports pass@1 / pass@5, and at the final round prints the 20 least-often-correct labels with their train-set frequencies (the "minimum samples per label" question behind issue #4).
- `bow_to_words.py` — joins `train.txt`/`test.txt` with `Xf.txt` to emit human-readable token files.
- `labels_to_text.py` — joins label IDs with `raw/lbl.json.gz` titles.
- `label_freq_plot.py` — heavy-tail label frequency plot (log-y required; linear scale hides the tail).

Synthetic-sample pipeline for the long tail:
- `gen_synthetic.py` — Qwen3.5-9B (bf16, `device_map="auto"`). Two-step: (1) **plan** — given the target label + its existing samples + the *reverse neighborhood* (other products sharing a co-label), the LM proposes N distinct Amazon product categories that would plausibly co-purchase with the target but differ from existing samples; (2) **generate** — one call emits all N samples in a `### SAMPLE i / CATEGORY / TITLE / CONTENT` format with the planned categories pinned. Each sample is validated against `Xf.txt` vocab (whole-word coverage + OOV list) and appended — along with parse failures — to `synthetic_samples.jsonl`.
- `text_to_bow.py` — converts text into the training feature space. BERT WordPiece tokenizer loaded from `Xf.txt`; weighting is `(1 + log tf) * idf` by default (`--no-dist-match` for linear tf·idf). **IDF trick**: since the published dataset does not document its tf scaling, IDF is derived once as the *minimum positive value per feature across `train.txt`* — under any monotone tf-scaling, the `tf=1` point coincides with IDF. Cached to `idf.npy`. `--from-jsonl` batch mode reads `gen_synthetic.py`'s output and produces a saved `{bow: (N, 40000), labels: (N, 131073), meta: [...]}` of sparse COO tensors ready to drop into `train_nn.py`'s CE-expansion loop.

## Running

```bash
python train_nn.py                                   # GPU strongly recommended (A100-class); ~37s/round at HIDDEN=256
python bow_to_words.py                               # writes train_tokens.txt / test_tokens.txt under data/
python labels_to_text.py                             # writes train_labels.txt / test_labels.txt
python label_freq_plot.py                            # writes label_frequency_distribution.jpg in repo root
python gen_synthetic.py --target-freq 3 --n-categories 5   # first run downloads ~18 GB for Qwen3.5-9B
python text_to_bow.py --from-jsonl synthetic_samples.jsonl --out synthetic_bow.pt
```

## Dataset facts worth knowing

- Heavy-tailed labels: max freq 1553, median 3, min 1. ~70% of labels have freq ≤ 5; ~19% are singletons. Design eval and loss choices around this.
- Real diversity for rare labels can be *lower* than frequency suggests — e.g. label 128956 (freq 3) has two verbatim-identical content entries. Motivates the synthetic pipeline.
- Store labels as Python lists, **not** dense/sparse `(B, 131K)` matrices — materializing targets that wide is the memory killer.
- The `HIDDEN → 131073` output layer dominates compute.
- Training BoW values: min≈2.44, max≈131.59, mean≈7.72 — useful for sanity-checking synthetic vectors.

## Repo gotcha

`data/.gitignore` blocks `*.txt`, `*.npy`, `*.json.gz`. Any generated artifact under `data/` that you actually want to commit needs `git add -f`. The cached `idf.npy` in the repo root is *not* blocked.

## Additional notes

See `skills.md` for accumulated dataset/training/plotting notes — treat it as living documentation; add to it when you learn something non-obvious.
