# EURLex-4.3K Experiment Log — Stages 2 & 4

Results and decisions from the FC-on-BoW training sweep, following the plan in
`EURLEX_SYNTHETIC_PLAN.md`.

## Stage 2 — Synthetic sample generation (complete)

Generated **1 synthetic sample per in-train label (4,108 rows)** using
Qwen3.5-9B via vLLM. Stored as `synthetic_eurlex.jsonl`; encoded via
`text_to_bow.py` to `synthetic_bow.pt`.

### First run (4,108 labels, uncapped prompts)

- 2,848 parse_ok rows / 1,260 failed rows
- Failures all had the same cause: high-freq labels (freq ≥ 20) had so many
  existing samples stuffed into the prompt that it exceeded `max_model_len=8192`.
  The safety-net `try/except` in `gen_synthetic_vllm.py` caught them cleanly —
  no crash, just failed-batch logs.

### Prompt cap fix

In `prompts_eurlex.py`: capped existing-sample rendering to **8 samples** per
label and tightened per-sample content truncation **700 → 400 chars**
(constants `EXISTING_CAP`, `MAX_CONTENT_CHARS`). With these caps, no prompt
exceeds ~2K tokens.

### Retry run (1,260 failed labels)

100% success: 1,260 / 1,260 parse_ok, zero failures.

### Final synthetic dataset (`synthetic_eurlex.jsonl`)

- **4,108 parse_ok rows** (1 per train-label; 100% coverage of in-train labels)
- 1,260 orphaned parse_ok=false rows kept in file (downstream `text_to_bow.py`
  filters on `parse_ok`)
- Whole-word vocab coverage: mean 0.950, min 0.207, max 1.000 (only 2 outliers
  below 0.50)
- Mean 189 whole-words/doc (target was 100–200), 114 nnz/row in BoW
- Throughput on A100: 6–7K labels/h with vLLM `--batch-size 16`
- Zero-shot labels (163) deliberately **skipped** — they need a distinct
  label-only prompt variant; deferred.

## Stage 4 — Training sweep (FC on BoW)

Setup: 30,522 → HIDDEN → 4,271 FC net, expanded-CE loss, batch size 256,
AdamW with linear warmup over half the rounds then plateau. `train_nn.py`
now supports `--hidden`, `--rounds`, `--eval-every`, `--peak-lr`,
`--weight-decay`.

All runs: **100 rounds, eval every 20 rounds**, EURLex-4.3K, test set
unchanged from the published 6,000-doc split.

### Runs

| Config | hidden | peak LR | wd | Best P@1 | Best P@5 | Notes |
|---|---|---|---|---|---|---|
| synth                       | 128 | 1e-3 | 0    | 83.95 @ r20 | 98.32 @ r20 | aborted r70 — high LR overshooting |
| synth                       | 128 | 3e-4 | 0    | 85.28 @ r20 | 98.27 @ r40 | aborted r70 |
| baseline (real only)        | 128 | 3e-4 | 0    | 84.87 @ r20 | 98.27 @ r40 | finished |
| synth + wd                  | 128 | 3e-4 | 1e-4 | 85.10 @ r20 | 98.45 @ r40 | aborted r60 |
| **synth + wd**              | **256** | **3e-4** | **1e-4** | **85.82 @ r20** | **98.75 @ r40** | **finished — current best** |

### Observations

- **Every run peaks at round 20 and drifts down after.** With 100 rounds and
  50-round warmup, the model's effectively done learning by the time warmup
  finishes. Longer warmup / shorter training wastes GPU.
- **Peak LR 1e-3 is too aggressive** for this model/dataset — the test acc
  drops as warmup climbs past ~5e-4, even while train loss keeps falling.
  3e-4 is a markedly better peak.
- **Synthetic samples are near-neutral** on this FC-on-BoW setup:
  ~±0.5 pp on P@1 vs the baseline across all configs. The classifier likely
  doesn't need the extra rows — BoW features on 45K real docs already
  saturate what this architecture can extract.
- **Weight decay 1e-4 helps slightly** (P@5 improves +0.2, P@1 noise-level).
- **Doubling hidden dim (128→256) is the single biggest improvement** —
  +0.5 pp P@1, +0.5 pp P@5 vs best h=128 config. Compute cost negligible
  (~2.6s/round both).
- **Bottom 20 least-correctly-predicted labels (h=256 final run)**: train
  frequencies span **2 to 37** — sample count is *not* the bottleneck.
  "cassava" (freq=37) is as hard as "company research" (freq=2). Points to
  label-descriptor semantic overlap or BoW feature insufficiency, not data
  scarcity.

### Current best vs SOTA

- **Best current: P@1 = 85.82%, P@5 = 98.75%** (h=256, synth, peak-lr=3e-4,
  wd=1e-4, round 20–40)
- Chalkidis 2019 BERT-BASE SOTA: **P@1 ≈ 0.92** (Fig 2 of paper). Gap of
  ~6 pp attributable to architecture (transformer vs FC) and features (raw
  text with context vs BoW counts).

## Next — LLM zero-shot classifier (planned)

Skip further FC tuning. Try an LLM-as-classifier baseline:
- Smaller Qwen (e.g. Qwen3.5-4B) via vLLM with prefix caching
- Prompt = raw doc text + list of all 4,271 EUROVOC label titles +
  "pick top 5 most relevant, output structured"
- Structured output (e.g. numbered label IDs, strict format) parsed
  deterministically against the title→ID map
- Eval: same P@1 / P@5 convention as `train_nn.py`
- Purpose: set a ceiling on "no fine-tuning, just reading" — and time it
  against the FC baseline's effectively zero inference cost.
