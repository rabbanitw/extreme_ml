# Session Handoff

Started 2026-04-20. Read this once to pick up where the previous session left off, then lean on `CLAUDE.md` / `skills.md` for the steady-state picture.

## What is running right now

A long-lived background job is filling the long tail of rare labels with LM-generated synthetic samples.

- **Command**: `nohup python3 -u gen_synthetic.py --fill-below 4 --flush-every 10 > gen.log 2>&1 &`
- **PID**: see `gen.pid`
- **Scope**: 81,414 labels with train-freq ≤ 4, processed **rarest-first**. Projected **~37.7 days** on 1 × A100.
- **Output**: `synthetic_samples.jsonl` (append-only, `fsync` every 10 labels).
- **LM**: Qwen3.5-9B, cached locally.

### Monitoring

```bash
tail -f gen.log                                  # live progress
grep "^\[checkpoint\]" gen.log | tail -5         # ETA / rate history
wc -l synthetic_samples.jsonl                    # rows so far
ps -p $(cat gen.pid) -o pid,etime,pcpu,rss       # alive?
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv
```

### Kill + resume

```bash
kill $(cat gen.pid)                              # safe; JSONL is the checkpoint
# then, later:
nohup python3 -u gen_synthetic.py --fill-below 4 --flush-every 10 > gen.log 2>&1 &
ps -eo pid,comm,args --no-headers | awk '$2=="python3" && /gen_synthetic\.py/ {print $1}' > gen.pid
```

Resumability is automatic: on startup, the script scans `synthetic_samples.jsonl`, counts successful rows per `label_id`, and skips labels that already hit `target_count` (default 5). Partially-filled labels get `k` reduced to just the missing rows.

### After (or during) the run: encode + train

```bash
python3 text_to_bow.py --from-jsonl synthetic_samples.jsonl --out synthetic_bow.pt
python3 train_nn.py --synthetic-pt synthetic_bow.pt           # mixed real+synthetic
python3 train_nn.py                                            # baseline (real only) — for A/B
```

`text_to_bow.py` produces `{bow: torch.sparse_coo_tensor (N, 40000), labels: sparse one-hot (N, 131073), meta: list[dict]}`. `train_nn.py --synthetic-pt PATH` (repeatable) vstacks those rows onto the real training set; each row takes a single-label target from `meta[i]['label_id']`. No flag → original behaviour, so A/B is just toggling the flag.

## Decisions baked into the current pipeline

- **k derived from freq**: `k = max(0, target_count - freq)`; target_count default 5.
- **skip-plan-below = 2**: for k=1 labels, skip the PLAN step; `build_direct_gen_prompt` produces a valid block in one LM call.
- **Audit fields dropped from JSONL** (`label_title`, `pinned_rationale`, `emitted_category`, `oov_whole_words`) — ~32 % smaller rows (~986 B/row, ~218 MB projected). Still printed to `gen.log` for inspection. `text_to_bow.py` uses `.get()` so unaffected.
- **Rarest-first ordering**: if killed early, the most data-starved labels (singletons) are already done.

## Measured cost model

From 2 timed runs covering k ∈ {1,2,3,4,5}:

```
T_label(k) ≈ plan(k) + generate(k)
          ≈ (≈ 0 if k < 2 else ~8 s)  +  ~12.8 × k s
```

Per-sample gen rate held at ~12.8 s across all measurements. Full fill-to-5 (freq ≤ 4 → 5): **~37.7 days / A100** or ~4.7 days on 8 × A100.

## Issue #4 context

Open issue `rabbanitw/extreme_ml#4` asks for PT1 training (1-hidden FC, 128 → 131073) + bottom-20-label analysis to answer "minimum samples per label." The training run reached round 50 (pass@1 27.5 %, pass@5 43.5 %) and stopped. Heavy-tail diagnosis (70 % of labels have freq ≤ 5) motivated the synthetic pipeline now running.

`gh` CLI is installed at `~/.local/bin/gh` and authenticated as `rabbanitw` — use it to post updates on #4 when results come in.

## Uncommitted local changes

Don't commit blindly. The session modified `gen_synthetic.py`, `text_to_bow.py`, `CLAUDE.md`, and added this file + README updates. Review with `git status` / `git diff`. Remember `data/.gitignore` blocks `*.txt`, `*.npy`, `*.json.gz`.

## Gotchas

- `nohup python3 -u ... & echo $! > gen.pid` in a single multi-command bash invocation can lose `$!` if the commands get joined; write the PID via `pgrep` after confirming the process is up.
- `synthetic_samples.jsonl` is append-only. Never truncate — that's your progress record.
- The Qwen model is cached locally; first load takes ~9 s, not minutes.
- If you relaunch and see "0 candidate labels" / "Nothing to do", check `--fill-below` — too low a threshold means everything is already done.
