"""
Convert a text description into a BoW TF-IDF vector matching the
LF-AmazonTitles-131K format, saved as a PyTorch sparse tensor.

Tokenization: BERT WordPiece using bow/Xf.txt as the vocab file.
IDF: derived once from train.txt — for each feature, the minimum positive value
     observed across the training set corresponds to tf=1 (under any monotone
     tf-scaling), so it IS the IDF. Cached to idf.npy.
Weighting: tf * idf. Dataset's exact tf-scaling function isn't published; this
     reproduces the BoW structure (same vocab, rarity-weighted magnitudes)
     closely enough that synthetic vectors share a feature space with training.

Usage:
    python3 text_to_bow.py --text "TITLE: ... CONTENT: ..." --out vec.pt
    python3 text_to_bow.py --in-file sample.txt --out vec.pt
    cat sample.txt | python3 text_to_bow.py --out vec.pt
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordPiece
from tokenizers.normalizers import BertNormalizer
from tokenizers.pre_tokenizers import BertPreTokenizer

import dataset_config

# Dataset-dependent paths + dims — initialized from the default dataset at import
# time; main() overrides them after parsing --dataset.
_default_cfg = dataset_config.get()
DATA = _default_cfg['data_dir'] / 'bow'
VOCAB = DATA / 'Xf.txt'
TRAIN = DATA / 'train.txt'
N_FEATURES = _default_cfg['n_features']
N_LABELS = _default_cfg['n_labels']
IDF_CACHE_DEFAULT = "idf.npy"


def _apply_dataset(name):
    """Switch module-level paths + dims to a named dataset."""
    global DATA, VOCAB, TRAIN, N_FEATURES, N_LABELS
    cfg = dataset_config.get(name)
    DATA = cfg['data_dir'] / 'bow'
    VOCAB = DATA / 'Xf.txt'
    TRAIN = DATA / 'train.txt'
    N_FEATURES = cfg['n_features']
    N_LABELS = cfg['n_labels']
    return cfg


def load_tokenizer() -> Tokenizer:
    tok = Tokenizer(WordPiece.from_file(str(VOCAB), unk_token="[UNK]"))
    tok.normalizer = BertNormalizer(lowercase=True, strip_accents=True)
    tok.pre_tokenizer = BertPreTokenizer()
    return tok


def derive_idf() -> np.ndarray:
    """For each feature, min positive value in train.txt → idf(feature)."""
    idf = np.full(N_FEATURES, np.inf, dtype=np.float32)
    with open(TRAIN) as f:
        f.readline()  # header
        for line in f:
            parts = line.strip().split(' ', 1)
            if len(parts) < 2:
                continue
            for fv in parts[1].split(' '):
                sep = fv.rfind(':')
                fid, val = int(fv[:sep]), float(fv[sep+1:])
                if val < idf[fid]:
                    idf[fid] = val
    idf[np.isinf(idf)] = 0.0  # features never seen in train → weight 0
    return idf


def text_to_bow(text, tokenizer, idf, dist_match=True):
    """Return (feat_ids, values, n_tokens). feat_ids sorted ascending.

    dist_match=True  → use (1 + log(tf)) sublinear scaling (standard TF-IDF).
                       Dampens repeated-token inflation; matches the
                       training-set distribution more closely.
    dist_match=False → use raw tf (linear tf*idf).
    """
    unk_id = tokenizer.token_to_id("[UNK]")
    ids = tokenizer.encode(text).ids
    counts = Counter(i for i in ids if i != unk_id)
    if not counts:
        return np.array([], dtype=np.int64), np.array([], dtype=np.float32), len(ids)
    feat_ids = np.array(sorted(counts), dtype=np.int64)
    tfs = np.array([counts[i] for i in feat_ids], dtype=np.float32)
    tf_weights = (1.0 + np.log(tfs)) if dist_match else tfs
    vals = tf_weights * idf[feat_ids]
    keep = vals > 0
    return feat_ids[keep], vals[keep], len(ids)


def to_sparse_coo(feat_ids, values) -> torch.Tensor:
    """Shape (1, N_FEATURES) torch sparse COO tensor."""
    indices = torch.stack([
        torch.zeros(len(feat_ids), dtype=torch.long),
        torch.from_numpy(feat_ids),
    ])
    values_t = torch.from_numpy(values)
    return torch.sparse_coo_tensor(indices, values_t, size=(1, N_FEATURES)).coalesce()


def load_or_build_idf(cache_path: Path) -> np.ndarray:
    if cache_path.exists():
        print(f"Loaded cached IDF from {cache_path}")
        return np.load(cache_path)
    print(f"Deriving IDF from {TRAIN} (one-time, ~15s)...")
    idf = derive_idf()
    np.save(cache_path, idf)
    print(f"Cached IDF to {cache_path}  ({np.sum(idf > 0)}/{N_FEATURES} features seen in train)")
    return idf


def encode_jsonl(args):
    """Read gen_synthetic.py's JSONL and produce a stacked (N, 40000) sparse tensor."""
    idf = load_or_build_idf(Path(args.idf_cache))
    tokenizer = load_tokenizer()

    rows, meta = [], []
    n_total = n_skipped = 0
    with open(args.from_jsonl) as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            n_total += 1
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as e:
                print(f"[!] line {line_no}: JSON error: {e}")
                n_skipped += 1
                continue
            if not rec.get('parse_ok'):
                n_skipped += 1
                continue
            title = rec.get('title', '')
            content = rec.get('content', '')
            text = (title + " " + content).strip()
            if not text:
                n_skipped += 1
                continue
            try:
                feat_ids, values, _ = text_to_bow(text, tokenizer, idf, dist_match=args.dist_match)
            except Exception as e:
                print(f"[!] line {line_no}: encode error: {type(e).__name__}: {e}")
                n_skipped += 1
                continue
            rows.append((feat_ids, values))
            meta.append({
                'line_no': line_no,
                'label_id': rec.get('label_id'),
                'label_title': rec.get('label_title'),
                'pinned_category': rec.get('pinned_category'),
                'title': title,
                'content': content,
                'nnz': len(feat_ids),
            })

    if not rows:
        raise SystemExit(f"No encodable rows in {args.from_jsonl} ({n_total} seen, {n_skipped} skipped).")

    # Stack BoW into (N, N_FEATURES)
    N = len(rows)
    row_idxs = np.concatenate([np.full(len(v), i, dtype=np.int64) for i, (_, v) in enumerate(rows)])
    col_idxs = np.concatenate([f for f, _ in rows]).astype(np.int64)
    vals = np.concatenate([v for _, v in rows]).astype(np.float32)
    bow_sparse = torch.sparse_coo_tensor(
        torch.stack([torch.from_numpy(row_idxs), torch.from_numpy(col_idxs)]),
        torch.from_numpy(vals),
        size=(N, N_FEATURES),
    ).coalesce()

    # Build label matrix (N, N_LABELS) — one-hot on each row's target label
    label_ids = [m['label_id'] for m in meta]
    if any(lid is None for lid in label_ids):
        raise SystemExit("Some rows missing 'label_id' in meta — cannot build label matrix.")
    if any(lid < 0 or lid >= N_LABELS for lid in label_ids):
        bad = [lid for lid in label_ids if lid < 0 or lid >= N_LABELS]
        raise SystemExit(f"label_id out of range [0, {N_LABELS}): {bad[:5]}...")
    labels_sparse = torch.sparse_coo_tensor(
        torch.stack([
            torch.arange(N, dtype=torch.long),
            torch.tensor(label_ids, dtype=torch.long),
        ]),
        torch.ones(N, dtype=torch.float32),
        size=(N, N_LABELS),
    ).coalesce()

    torch.save({'bow': bow_sparse, 'labels': labels_sparse, 'meta': meta}, args.out)

    nnz_vals = np.array([len(v) for _, v in rows])
    print(f"\nEncoded {N}/{n_total} rows  ({n_skipped} skipped)")
    print(f"Mode: {'dist_match=ON (1+log(tf))' if args.dist_match else 'dist_match=OFF (linear tf)'}")
    print(f"BoW nnz per row: min={nnz_vals.min()}  max={nnz_vals.max()}  mean={nnz_vals.mean():.1f}")
    print(f"\nSaved to {args.out}")
    print(f"  bow:    torch.sparse_coo_tensor  shape={(N, N_FEATURES)}  nnz={bow_sparse._nnz()}")
    print(f"  labels: torch.sparse_coo_tensor  shape={(N, N_LABELS)}   nnz={labels_sparse._nnz()}  (one-hot per row)")
    print(f"  meta:   list of {N} dicts (label_id recoverable as list via [m['label_id'] for m in meta])")
    print(f"\nLoad with:")
    print(f"  d = torch.load('{args.out}', weights_only=False)")
    print(f"  bow, labels, meta = d['bow'], d['labels'], d['meta']")
    print(f"  # For CE-expansion training (as in train_nn.py):")
    print(f"  synthetic_label_lists = [[m['label_id']] for m in meta]")


def main():
    ap = argparse.ArgumentParser()
    dataset_config.add_argument(ap)
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--text", type=str, help="Raw text (title + content concatenated)")
    src.add_argument("--in-file", type=str, help="Read text from file")
    src.add_argument("--from-jsonl", type=str,
                     help="Batch mode: read JSONL (as emitted by gen_synthetic.py) and encode every "
                          "row with parse_ok=true. Produces a stacked (N, 40000) sparse tensor and metadata.")
    ap.add_argument("--out", type=str, default="synthetic_bow.pt",
                    help="Output .pt file (torch sparse COO tensor of shape (1, 40000))")
    ap.add_argument("--idf-cache", type=str, default=None,
                    help="Path to cached IDF numpy array. Default: idf_<dataset>.npy "
                         "(dataset-specific to avoid loading an incompatible vocab).")
    ap.add_argument("--dist-match", action=argparse.BooleanOptionalAction, default=True,
                    help="Sublinear (1 + log(tf)) tf-scaling to match training distribution. "
                         "Use --no-dist-match for linear tf*idf.")
    args = ap.parse_args()

    if args.dataset:
        cfg = _apply_dataset(args.dataset)
        print(f"Dataset: {cfg['display_name']}  "
              f"(N_FEATURES={N_FEATURES}, N_LABELS={N_LABELS})")
    if args.idf_cache is None:
        ds_tag = args.dataset or dataset_config.DEFAULT
        args.idf_cache = f"idf_{ds_tag}.npy"

    if args.from_jsonl:
        encode_jsonl(args)
        return

    if args.text is not None:
        text = args.text
    elif args.in_file:
        text = Path(args.in_file).read_text()
    else:
        text = sys.stdin.read()

    idf = load_or_build_idf(Path(args.idf_cache))
    tokenizer = load_tokenizer()
    feat_ids, values, n_tokens = text_to_bow(text, tokenizer, idf, dist_match=args.dist_match)

    print(f"\nInput length: {len(text)} chars")
    print(f"WordPiece tokens: {n_tokens}")
    print(f"Sparse nonzero features: {len(feat_ids)}")
    print(f"Mode: {'dist_match=ON (1+log(tf))' if args.dist_match else 'dist_match=OFF (linear tf)'}")
    if len(values):
        print(f"Value distribution: min={values.min():.3f}  max={values.max():.3f}  mean={values.mean():.3f}  sum={values.sum():.1f}")
        print(f"Training set reference: min≈2.44  max≈131.59  mean≈7.72")

    sparse = to_sparse_coo(feat_ids, values)
    torch.save(sparse, args.out)
    print(f"\nSaved to {args.out}")
    print(f"  layout: torch.sparse_coo_tensor")
    print(f"  shape:  {tuple(sparse.shape)}")
    print(f"  nnz:    {sparse._nnz()}")
    print(f"  dtype:  {sparse.dtype}")
    print(f"\nLoad with:  t = torch.load('{args.out}')")
    print(f"Dense view: t.to_dense()      # → (1, 40000) float32")
    print(f"CSR form:   t.to_sparse_csr() # for efficient row-wise matmul")


if __name__ == "__main__":
    main()
