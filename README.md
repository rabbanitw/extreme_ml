# extreme_ml

Extreme multi-label classification experiments on **LF-AmazonTitles-131K** (131,073 labels, 294,805 training samples, 40,000 BoW features). Amazon product-title → co-purchased products. Reference: Yen et al., 2018.

## Quickstart

```bash
# Train the 1-hidden FC net (A100 strongly recommended)
python3 train_nn.py

# Heavy-tail label-frequency plot
python3 label_freq_plot.py

# Human-readable views of the BoW/labels
python3 bow_to_words.py
python3 labels_to_text.py

# LM-generated synthetic samples for rare labels
python3 gen_synthetic.py --fill-below 4          # batch, resumable
python3 text_to_bow.py --from-jsonl synthetic_samples.jsonl --out synthetic_bow.pt
python3 train_nn.py --synthetic-pt synthetic_bow.pt   # train on real + synthetic
```

All scripts assume CWD is the repo root.

## Orientation

- **`CLAUDE.md`** — architecture, scripts, dataset layout, pipeline overview.
- **`skills.md`** — accumulated dataset / training / plotting notes (living doc).
- **`HANDOFF.md`** — current in-flight job state, monitoring / kill / resume commands; read first if a long-running generator is already running.

## Key files

| File | Role |
|---|---|
| `train_nn.py` | 1-hidden FC net (40000→256→131073), expanded-CE training |
| `gen_synthetic.py` | Qwen3.5-9B plan→generate synthetic samples for rare labels |
| `text_to_bow.py` | WordPiece tokenize + IDF reweight → sparse COO tensors |
| `bow_to_words.py`, `labels_to_text.py` | BoW/label-ID → readable text dumps |
| `label_freq_plot.py` | Log-y bar plot of the heavy-tail label distribution |
| `idf.npy` | Cached IDF vector (derived from `train.txt` min-positive values) |

## GitHub issues

Experiment planning and progress lives in the issue tracker. Open: `#4` (PT1 training + minimum-samples-per-label analysis).
