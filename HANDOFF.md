# Session Handoff

Last updated 2026-04-20 (mid-vLLM run, ~65% complete). Read this first to pick up where the previous session left off, then lean on `CLAUDE.md` / `skills.md` for the steady-state architecture.

## What is running right now

A vLLM-powered synthetic-sample generator, **65% through a +1-per-rare-label augmentation** of the LF-AmazonTitles-131K training set.

- **Command**: `nohup /home/trabbani/.venv-vllm/bin/python3 -u gen_synthetic_vllm.py --fill-below 5 --n-categories 1 --target-count 6 --batch-size 32 --flush-every 32 --gpu-memory-utilization 0.85 --max-model-len 8192 > gen.log 2>&1 &`
- **PID**: see `gen.pid`
- **Strategy**: For every label with train-freq ≤ 5 (92,692 labels = 70th percentile), add **1** synthetic sample. The `--target-count 6 + --n-categories 1` combo is the trick that means "produce one new sample per rare label regardless of existing fill state."
- **Output**: appended to `synthetic_samples.jsonl` (currently ~74 MB / ~60K rows).
- **Why this strategy**: per a previous training observation, even **freq=1 singletons get correctly classified in test sometimes**, so the marginal value of sample #2 is high (high signal-to-cost). +1-per-rare is a half-cost screening experiment vs. the abandoned fill-to-5 plan.

### Progress as of last write

- **Labels completed: 60,229 / 92,662** (~65%)
- **Rows successfully written: 60,489**
- Failures so far: 16 (parse errors, not crashes; safe to ignore)
- Measured rate: **~18,146 lbl/h** (vLLM with `--batch-size 32` on A100-40GB)
- Remaining wall time: **~1.8 hours** of generation after model warmup (~5 min)

### History of the last run

The first vLLM nohup job (08:55–12:18) processed 60,229 labels in ~3.3 hours, then crashed when one label's prompt exceeded the 4096-token `--max-model-len` cap. Crash log archived as `gen.log.vllm_crash`. Relaunched immediately with `--max-model-len 8192` (concurrency drops only from 78× to 39×, well above batch=32 needs). Resumability via JSONL scan skipped the 60,229 already-done labels.

### Monitoring

```bash
tail -f gen.log
grep "^\[checkpoint\]" gen.log | tail -5
wc -l synthetic_samples.jsonl
ps -p $(cat gen.pid) -o pid,etime,state,pcpu,rss
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv
```

### Kill + resume

```bash
kill $(cat gen.pid)
# … relaunch identical command; resumability skips done labels:
nohup /home/trabbani/.venv-vllm/bin/python3 -u gen_synthetic_vllm.py \
    --fill-below 5 --n-categories 1 --target-count 6 \
    --batch-size 32 --flush-every 32 \
    --gpu-memory-utilization 0.85 --max-model-len 8192 \
    > gen.log 2>&1 &
ps -eo pid,comm,args --no-headers | awk '$2=="python3" && /gen_synthetic_vllm/ {print $1; exit}' > gen.pid
```

### After the run: encode + train

```bash
python3 text_to_bow.py --from-jsonl synthetic_samples.jsonl --out synthetic_bow.pt
python3 train_nn.py --synthetic-pt synthetic_bow.pt           # mixed real+synthetic
python3 train_nn.py                                            # baseline (real only) — for A/B
```

`train_nn.py --synthetic-pt PATH` (repeatable) `vstack`s synthetic rows onto the real training set. Each row takes a single-label target from `meta[i]['label_id']`. No flag → original behaviour, so A/B is just toggling the flag.

## Environment notes (changed in this session)

- **vLLM venv**: `/home/trabbani/.venv-vllm` (vllm 0.19.1, torch 2.10.0+cu128). Created with `virtualenv` (pip-installed) because `python3-venv` isn't present. Use `/home/trabbani/.venv-vllm/bin/python3` to invoke vLLM scripts.
- **`python3.10-dev` is installed** (sudo apt). Required for Triton's gcc JIT of CUDA bindings.
- **Disk is tight**: ~6.6 GB free of 58 GB. Already cleaned: pip cache, apt archives, the unused Qwen3.5-4B model (8.7 GB). The 18 GB Qwen3.5-9B in `~/.cache/huggingface/hub/` is needed by both HF and vLLM paths — leave it.
- **HF path still works** — `gen_synthetic.py` (with `python3` from system, not the venv) is intact as a fallback.

## Two scripts now exist

| Script | Use when | Throughput on A100 |
|---|---|---|
| `gen_synthetic.py` (HF transformers) | Single-label dev / debugging; venv unavailable | ~230 lbl/h |
| `gen_synthetic_vllm.py` (vLLM batch) | Production batch runs | **~18,000 lbl/h** (~78× faster) |

Both write the same JSONL format. Both share their prompt builders / parsers / validators (the vLLM variant `import`s from the HF one — keep prompt logic in `gen_synthetic.py` so both stay in sync).

## Decisions baked into the current pipeline

- **Strategy = +1 per rare label** (`--target-count 6 --n-categories 1`), not fill-to-5. ~half the GPU time, smaller risk of synthetic overpowering real samples in any single class vector. Justified by the observation that some singletons already classify correctly in test → marginal value of sample #2 is high.
- **k derivation**: `k = max(0, target_count - freq)` unless `--n-categories` overrides.
- **skip-plan-below = 2**: k=1 labels skip the PLAN step (`build_direct_gen_prompt` produces a valid block in one LM call).
- **Audit fields dropped from JSONL** (`label_title`, `pinned_rationale`, `emitted_category`, `oov_whole_words`) — ~32% smaller rows (~986 B/row, ~90 MB projected for the +1 run). Still printed to `gen.log` for inspection.
- **Rarest-first ordering**: if killed early, the most data-starved labels (singletons) are already done.
- **Try/except around vLLM batched calls** (added after the crash, takes effect on next restart): a future too-long prompt batch logs `gen_batch_failed` per label and continues, doesn't kill the process.

## Archived logs (history)

- `gen.log.fill4` — original HF fill-to-5 run (`--fill-below 4`), partial.
- `gen.log.hf_plus1` — HF +1-per-rare run, killed to switch to vLLM.
- `gen.log.vllm_crash` — vLLM run that did 60,229 labels then died on the 4096-token cap.
- `gen.log` — current live log.

## GitHub state

- gh CLI installed at `~/.local/bin/gh`, authenticated as `rabbanitw`. Token has very broad scopes — revoke from the GitHub Settings page when no longer needed.
- Last commit on `main`: `3564570` "Add synthetic sample pipeline for long-tail labels" (covers HF variant + train_nn `--synthetic-pt` + docs). The vLLM variant + this updated HANDOFF + the safety-net edits are **uncommitted**. `git status` to see the queue.

## Gotchas

- `--max-model-len` must be ≥ longest possible prompt + max_tokens. 4096 was too tight (single label crashed the batch). 8192 has been safe so far. If a future label still crashes, the new try/except will skip+log instead of terminating.
- The vLLM script must be invoked with the venv's python: `/home/trabbani/.venv-vllm/bin/python3`. The system `python3` won't find vllm.
- vLLM model load + CUDA graph capture takes **~5 min** every restart. Build that into your patience.
- `synthetic_samples.jsonl` is append-only and is the resumability checkpoint. Never truncate.
- Don't try to launch a second vLLM process on the same GPU — model footprint is ~18 GB; second instance OOMs immediately.
