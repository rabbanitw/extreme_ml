"""
1-hidden-layer FC neural network for extreme multi-label classification
on LF-AmazonTitles-131K (BoW features).

Architecture: input(40000) -> hidden(128) -> output(131073) + softmax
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

# Force unbuffered output
sys.stdout = open(sys.stdout.fileno(), mode='w', buffering=1)

# ─── Config ───
DATA_DIR = "data/LF-AmazonTitles-131K/bow"
N_FEATURES = 40000
N_LABELS = 131073
HIDDEN = 256            # default, overridable via --hidden
BATCH_SIZE = 256
N_ROUNDS = 600          # default, overridable via --rounds
EVAL_ROUNDS = [10, 50, 100, 200, 400, 600]  # default, overridable via --eval-every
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
    def __init__(self, hidden=HIDDEN, input_dim=N_FEATURES):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden, N_LABELS)

    def forward(self, x):
        return self.fc2(self.relu(self.fc1(x)))


# ─── Batch generator ───
def batch_iter(X, label_lists, batch_size, shuffle=True):
    """Handles both scipy CSR (BoW) and torch/np dense (Qwen features) inputs."""
    n = X.shape[0]
    idx = np.random.permutation(n) if shuffle else np.arange(n)
    is_dense = isinstance(X, (torch.Tensor, np.ndarray))
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        batch_idx = idx[start:end]
        if is_dense:
            rows = X[batch_idx]
            if isinstance(rows, np.ndarray):
                rows = torch.from_numpy(rows)
            xb = rows.to(DEVICE, dtype=torch.float32)
        else:
            xb = torch.from_numpy(X[batch_idx].toarray()).to(DEVICE)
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
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic-pt", action="append", default=[],
                    help="Path to synthetic .pt bundle from text_to_bow.py --from-jsonl. "
                         "Repeatable. Rows are appended to the training set; each row gets "
                         "a single-label target from meta[i]['label_id'].")
    ap.add_argument("--features-pt", type=str, default=None,
                    help="Load dense features from this .pt (e.g. qwen_features.pt). "
                         "Replaces BoW loading entirely. Incompatible with --synthetic-pt.")
    ap.add_argument("--hidden", type=int, default=HIDDEN,
                    help=f"Hidden-layer width. Default {HIDDEN}.")
    ap.add_argument("--rounds", type=int, default=N_ROUNDS,
                    help=f"Total training rounds. Default {N_ROUNDS}.")
    ap.add_argument("--eval-every", type=int, default=None,
                    help="If set, overrides EVAL_ROUNDS with [eval_every, 2*eval_every, ..., rounds].")
    args = ap.parse_args()

    hidden = args.hidden
    n_rounds = args.rounds
    eval_rounds = (
        list(range(args.eval_every, n_rounds + 1, args.eval_every))
        if args.eval_every else EVAL_ROUNDS
    )
    print(f"Config: hidden={hidden}  rounds={n_rounds}  eval_rounds={eval_rounds}  batch_size={BATCH_SIZE}")

    print(f"Device: {DEVICE}")
    if args.features_pt:
        if args.synthetic_pt:
            raise SystemExit("--features-pt and --synthetic-pt are incompatible for now.")
        print(f"Loading dense features from {args.features_pt} ...")
        bundle = torch.load(args.features_pt, weights_only=False)
        X_train = bundle["train_feats"]    # (N_train, D) fp16 tensor
        train_labels = bundle["train_labels"]
        X_test  = bundle["test_feats"]
        test_labels = bundle["test_labels"]
        input_dim = int(bundle["dim"])
        print(f"  train: {tuple(X_train.shape)}  test: {tuple(X_test.shape)}  "
              f"model={bundle.get('model')}  pooling={bundle.get('pooling')}")
        print(f"  D={input_dim}  prompt_template:\n{bundle.get('prompt_template')}\n")
    else:
        print("Loading training data...")
        X_train, train_labels = load_data(f"{DATA_DIR}/train.txt")
        print("Loading test data...")
        X_test, test_labels = load_data(f"{DATA_DIR}/test.txt")
        input_dim = N_FEATURES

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

    model = XMLFC(hidden=hidden, input_dim=input_dim).to(DEVICE)
    criterion = nn.CrossEntropyLoss()

    # Adam with warmup: 1e-5 -> 1e-3 over min(200, rounds//3) rounds
    warmup_rounds = min(200, max(1, n_rounds // 3))
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-5)

    def lr_lambda(epoch):
        if epoch < warmup_rounds:
            return 1.0 + (99.0 * epoch / warmup_rounds)
        return 100.0
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    results = []
    final_label_correct = None

    print(f"\nTraining for {n_rounds} rounds, batch_size={BATCH_SIZE}, warmup={warmup_rounds} rounds")
    print(f"Eval at rounds: {eval_rounds}\n")

    model.train()
    for epoch in range(1, n_rounds + 1):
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

        if epoch in eval_rounds:
            print(f"  Evaluating...")
            p1, p5, label_correct = evaluate(model, X_test, test_labels)
            print(f"  >>> pass@1={p1:.2f}%  pass@5={p5:.2f}%")
            results.append((epoch, p1, p5))
            if epoch == n_rounds:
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
        with gzip.open("data/LF-AmazonTitles-131K/raw/lbl.json.gz", 'rt') as f:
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
