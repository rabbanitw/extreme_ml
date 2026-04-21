"""
1-hidden-layer FC neural network for extreme multi-label classification
on a BoW extreme-classification dataset (LF-AmazonTitles-131K or EURLex-4.3K).

Architecture: input(N_FEATURES) -> hidden(HIDDEN) -> output(N_LABELS) + softmax
Reference: Yen et al., 2018
"""

import argparse
import torch
import torch.nn as nn
import numpy as np
from scipy.sparse import lil_matrix, csr_matrix, coo_matrix, vstack as sparse_vstack
from collections import Counter
import time
import gzip
import json
import sys

import dataset_config

# Force unbuffered output
sys.stdout = open(sys.stdout.fileno(), mode='w', buffering=1)

# ─── Config ───
# Dataset-dependent values (DATA_DIR, N_FEATURES, N_LABELS, DATASET_ROOT) are
# initialized from the default dataset at import time; main() overrides them
# after parsing --dataset. Model/training hyperparameters stay constant across
# datasets here (tweak if needed for a specific corpus).
_default_cfg = dataset_config.get()
DATASET_ROOT = _default_cfg['data_dir']
DATA_DIR = DATASET_ROOT / 'bow'
N_FEATURES = _default_cfg['n_features']
N_LABELS = _default_cfg['n_labels']

HIDDEN = 256                                # overridable via --hidden
BATCH_SIZE = 256
N_ROUNDS = 600                              # overridable via --rounds
EVAL_ROUNDS = [10, 50, 100, 200, 400, 600]  # overridable via --eval-every (regular grid)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ─── Load data ───
def load_data(filepath):
    """Load BoW data into sparse feature matrix and label list."""
    label_lists = []
    with open(filepath, 'r') as f:
        header = f.readline().strip().split()
        n_samples = int(header[0])

        X = lil_matrix((n_samples, N_FEATURES), dtype=np.float32)

        for i, line in enumerate(f):
            parts = line.strip().split(' ', 1)
            label_lists.append([int(l) for l in parts[0].split(',')])
            if len(parts) > 1:
                for fv in parts[1].split(' '):
                    fid, val = fv.split(':')
                    X[i, int(fid)] = float(val)
            if (i + 1) % 50000 == 0:
                print(f"    loaded {i+1}/{n_samples}")

    print(f"  Loaded {n_samples} samples from {filepath}")
    return csr_matrix(X), label_lists


def load_synthetic(path):
    """Load gen_synthetic.py → text_to_bow.py output (.pt) and return (X_csr, label_lists).

    Expects {'bow': torch.sparse_coo_tensor (N, N_FEATURES),
             'labels': torch.sparse_coo_tensor (N, N_LABELS) one-hot [unused here],
             'meta':  list of dicts with 'label_id'}.
    Each synthetic row becomes a single-label sample whose label is meta[i]['label_id'].
    """
    d = torch.load(path, weights_only=False)
    bow, meta = d['bow'].coalesce(), d['meta']
    idx = bow.indices().numpy()
    vals = bow.values().numpy()
    X = coo_matrix((vals, (idx[0], idx[1])),
                   shape=(bow.size(0), N_FEATURES), dtype=np.float32).tocsr()
    labels = [[m['label_id']] for m in meta]
    return X, labels


# ─── Model ───
class XMLFC(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(N_FEATURES, HIDDEN)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(HIDDEN, N_LABELS)

    def forward(self, x):
        return self.fc2(self.relu(self.fc1(x)))


# ─── Batch generator ───
def batch_iter(X_csr, label_lists, batch_size, shuffle=True):
    n = X_csr.shape[0]
    idx = np.random.permutation(n) if shuffle else np.arange(n)
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        batch_idx = idx[start:end]
        xb = torch.from_numpy(X_csr[batch_idx].toarray()).to(DEVICE)
        # For softmax: expand multi-label samples into multiple (x, label) pairs
        batch_labels = [label_lists[j] for j in batch_idx]
        yield xb, batch_labels


# ─── Evaluation ───
def evaluate(model, X_test, label_lists):
    model.eval()
    correct_at_1 = 0
    correct_at_5 = 0
    total = 0
    label_correct = Counter()

    with torch.no_grad():
        for xb, batch_labels in batch_iter(X_test, label_lists, BATCH_SIZE, shuffle=False):
            logits = model(xb)
            top5 = torch.topk(logits, 5, dim=1).indices.cpu()
            for i in range(xb.size(0)):
                gt = set(batch_labels[i])
                pred1 = top5[i, 0].item()
                pred5 = set(top5[i].tolist())
                if pred1 in gt:
                    correct_at_1 += 1
                if pred5 & gt:
                    correct_at_5 += 1
                for p in pred5 & gt:
                    label_correct[p] += 1
                total += 1

    p1 = correct_at_1 / total * 100
    p5 = correct_at_5 / total * 100
    model.train()
    return p1, p5, label_correct


# ─── Main ───
def main():
    global HIDDEN, N_ROUNDS, EVAL_ROUNDS, DATASET_ROOT, DATA_DIR, N_FEATURES, N_LABELS
    ap = argparse.ArgumentParser()
    dataset_config.add_argument(ap)
    ap.add_argument("--synthetic-pt", action="append", default=[],
                    help="Path to synthetic .pt bundle from text_to_bow.py --from-jsonl. "
                         "Repeatable. Rows are appended to the training set; each row gets "
                         "a single-label target from meta[i]['label_id'].")
    ap.add_argument("--hidden", type=int, default=HIDDEN,
                    help=f"Hidden-layer size (default {HIDDEN}).")
    ap.add_argument("--rounds", type=int, default=N_ROUNDS,
                    help=f"Number of training rounds / epochs (default {N_ROUNDS}).")
    ap.add_argument("--eval-every", type=int, default=None,
                    help="Eval every N rounds. If set, overrides EVAL_ROUNDS to a regular "
                         "grid [eval_every, 2*eval_every, ..., rounds].")
    ap.add_argument("--peak-lr", type=float, default=1e-3,
                    help="Peak Adam LR reached at end of linear warmup (default 1e-3). "
                         "Warmup starts at 1e-5 base and ramps over N_ROUNDS//2 epochs.")
    ap.add_argument("--weight-decay", type=float, default=0.0,
                    help="AdamW weight-decay coefficient (default 0.0 = plain Adam behavior).")
    args = ap.parse_args()

    HIDDEN = args.hidden
    N_ROUNDS = args.rounds
    if args.eval_every:
        EVAL_ROUNDS = list(range(args.eval_every, N_ROUNDS + 1, args.eval_every))
    else:
        EVAL_ROUNDS = [e for e in EVAL_ROUNDS if e <= N_ROUNDS]

    if args.dataset:
        cfg = dataset_config.get(args.dataset)
        DATASET_ROOT = cfg['data_dir']
        DATA_DIR = DATASET_ROOT / 'bow'
        N_FEATURES = cfg['n_features']
        N_LABELS = cfg['n_labels']
        print(f"Dataset: {cfg['display_name']}  "
              f"(N_FEATURES={N_FEATURES}, N_LABELS={N_LABELS})")
    print(f"Config: HIDDEN={HIDDEN}  N_ROUNDS={N_ROUNDS}  EVAL_ROUNDS={EVAL_ROUNDS}")

    print(f"Device: {DEVICE}")
    print("Loading training data...")
    X_train, train_labels = load_data(DATA_DIR / 'train.txt')
    print("Loading test data...")
    X_test, test_labels = load_data(DATA_DIR / 'test.txt')

    n_real = X_train.shape[0]
    for p in args.synthetic_pt:
        print(f"Merging synthetic bundle: {p}")
        X_syn, labels_syn = load_synthetic(p)
        print(f"  +{X_syn.shape[0]} rows  nnz={X_syn.nnz}  "
              f"distinct labels={len({l[0] for l in labels_syn})}")
        X_train = sparse_vstack([X_train, X_syn]).tocsr()
        train_labels.extend(labels_syn)
    if args.synthetic_pt:
        print(f"Training-set size: {n_real} real + {X_train.shape[0] - n_real} synthetic "
              f"= {X_train.shape[0]} rows")

    # Count training label frequencies (includes synthetic)
    train_label_freq = Counter()
    for labels in train_labels:
        for l in labels:
            train_label_freq[l] += 1

    model = XMLFC().to(DEVICE)
    criterion = nn.CrossEntropyLoss()

    # AdamW with linear warmup: BASE_LR -> peak_lr over first half of training, plateau after.
    BASE_LR = 1e-5
    peak_mult = args.peak_lr / BASE_LR
    optimizer = torch.optim.AdamW(model.parameters(), lr=BASE_LR,
                                  weight_decay=args.weight_decay)
    warmup = max(1, N_ROUNDS // 2)
    print(f"LR schedule: warmup {BASE_LR:.0e} -> {args.peak_lr:.0e} over {warmup} rounds, then plateau; "
          f"weight_decay={args.weight_decay:.0e}")

    def lr_lambda(epoch):
        if epoch < warmup:
            return 1.0 + ((peak_mult - 1.0) * epoch / warmup)
        return peak_mult
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    results = []
    final_label_correct = None

    print(f"\nTraining for {N_ROUNDS} rounds, batch_size={BATCH_SIZE}")
    print(f"Eval at rounds: {EVAL_ROUNDS}\n")

    model.train()
    for epoch in range(1, N_ROUNDS + 1):
        t0 = time.time()
        total_loss = 0
        n_batches = 0

        for xb, batch_labels in batch_iter(X_train, train_labels, BATCH_SIZE, shuffle=True):
            optimizer.zero_grad()
            logits = model(xb)

            # Multi-label softmax: for each sample, average CE loss over its labels
            # Expand: repeat logits for each positive label, targets are the label indices
            targets = []
            logit_indices = []
            for i, lbls in enumerate(batch_labels):
                for l in lbls:
                    logit_indices.append(i)
                    targets.append(l)
            targets_t = torch.tensor(targets, dtype=torch.long, device=DEVICE)
            logits_expanded = logits[logit_indices]
            loss = criterion(logits_expanded, targets_t)

            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            n_batches += 1

        scheduler.step()
        avg_loss = total_loss / n_batches
        elapsed = time.time() - t0
        lr_now = optimizer.param_groups[0]['lr']
        print(f"Round {epoch:4d} | loss={avg_loss:.4f} | lr={lr_now:.6f} | {elapsed:.1f}s")

        if epoch in EVAL_ROUNDS:
            print(f"  Evaluating...")
            p1, p5, label_correct = evaluate(model, X_test, test_labels)
            print(f"  >>> pass@1={p1:.2f}%  pass@5={p5:.2f}%")
            results.append((epoch, p1, p5))
            if epoch == N_ROUNDS:
                final_label_correct = label_correct

    # ─── Summary ───
    print("\n" + "="*60)
    print("RESULTS SUMMARY")
    print("="*60)
    print(f"{'Round':>6} | {'pass@1':>8} | {'pass@5':>8}")
    print("-"*30)
    for epoch, p1, p5 in results:
        print(f"{epoch:>6} | {p1:>7.2f}% | {p5:>7.2f}%")

    # ─── Bottom 20 correctly-predicted labels ───
    if final_label_correct:
        print("\n" + "="*60)
        print("BOTTOM 20 CORRECTLY PREDICTED LABELS (least correct, but > 0)")
        print("="*60)
        sorted_labels = sorted(final_label_correct.items(), key=lambda x: x[1])
        bottom20 = sorted_labels[:20]

        label_titles = []
        with gzip.open(DATASET_ROOT / 'raw' / 'lbl.json.gz', 'rt') as f:
            for line in f:
                obj = json.loads(line)
                label_titles.append(obj['title'])

        print(f"{'LabelID':>8} | {'Correct':>8} | {'TrainFreq':>10} | Title")
        print("-"*80)
        for lid, cnt in bottom20:
            freq = train_label_freq.get(lid, 0)
            title = label_titles[lid][:50]
            print(f"{lid:>8} | {cnt:>8} | {freq:>10} | {title}")

    print("\nDone!")


if __name__ == "__main__":
    main()
