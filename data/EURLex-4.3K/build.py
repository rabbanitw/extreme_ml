"""
Build EURLex-4.3K BoW dataset from EURLEX57K raw text.

Output layout mirrors data/LF-AmazonTitles-131K/ so train_nn.py, bow_to_words.py,
labels_to_text.py, and text_to_bow.py run unchanged (modulo N_FEATURES / N_LABELS
/ DATA_DIR constants).

Tokenization: bert-base-uncased WordPiece (30,522 features), lowercased.
Weighting:    (1 + log tf) * log(N_train / df)   — same form as text_to_bow.py.
Labels:       4,271 EUROVOC concepts, int-indexed 0..4270 in numeric-sorted order.
Splits:       45,000 train / 6,000 validation / 6,000 test (from EURLEX57K JSONL).

Inputs (must live in this directory):
    eurlex57k.zip           Chalkidis 2019 dataset (train/dev/test .jsonl)
    eurovoc_concepts.jsonl  EUROVOC concept titles (from archive.org)
    bow/Xf.txt              bert-base-uncased vocab (line i = token for feature i)

Run:
    python3 data/EURLex-4.3K/build.py
"""

import gzip
import json
import math
import time
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer
from tokenizers.models import WordPiece
from tokenizers.normalizers import BertNormalizer
from tokenizers.pre_tokenizers import BertPreTokenizer

ROOT = Path(__file__).parent
SRC_ZIP = ROOT / 'eurlex57k.zip'
SRC_EUROVOC = ROOT / 'eurovoc_concepts.jsonl'
BOW = ROOT / 'bow'
RAW = ROOT / 'raw'
VOCAB = BOW / 'Xf.txt'
BOW.mkdir(exist_ok=True)
RAW.mkdir(exist_ok=True)

# (public split name, raw file prefix, member inside zip)
SPLITS = [('train', 'trn', 'train.jsonl'),
          ('val',   'val', 'dev.jsonl'),
          ('test',  'tst', 'test.jsonl')]


def load_tokenizer():
    tok = Tokenizer(WordPiece.from_file(str(VOCAB), unk_token='[UNK]'))
    tok.normalizer = BertNormalizer(lowercase=True, strip_accents=True)
    tok.pre_tokenizer = BertPreTokenizer()
    return tok


def doc_text(o):
    parts = [o.get('title', '') or '',
             o.get('header', '') or '',
             o.get('recitals', '') or '']
    mb = o.get('main_body', [])
    if isinstance(mb, list):
        parts.extend(x for x in mb if isinstance(x, str))
    elif isinstance(mb, str):
        parts.append(mb)
    return ' '.join(parts)


def count_rows(zip_path, member):
    with zipfile.ZipFile(zip_path) as z, z.open(member) as f:
        return sum(1 for _ in f)


def main():
    t_all = time.time()
    with open(VOCAB) as f:
        N_FEATURES = sum(1 for _ in f)

    tok = load_tokenizer()
    unk_id = tok.token_to_id('[UNK]')

    # Row counts per split
    sizes = {name: count_rows(SRC_ZIP, member) for name, _, member in SPLITS}
    N_TRAIN = sizes['train']
    print(f'rows: train={sizes["train"]}  val={sizes["val"]}  test={sizes["test"]}')

    # ─── Pass 1: collect labels + train DF ───
    print('[1/3] pass 1 — labels + train DF')
    t0 = time.time()
    eurovoc_used = set()
    df = np.zeros(N_FEATURES, dtype=np.int64)

    with zipfile.ZipFile(SRC_ZIP) as z:
        for split_name, _, member in SPLITS:
            with z.open(member) as f:
                for line in f:
                    o = json.loads(line)
                    eurovoc_used.update(o['eurovoc_concepts'])
                    if split_name == 'train':
                        ids = tok.encode(doc_text(o)).ids
                        for i in {i for i in ids if i != unk_id}:
                            df[i] += 1
    print(f'  eurovoc concepts used: {len(eurovoc_used)}   ({time.time()-t0:.1f}s)')

    # Label int assignment: numeric sort where possible, lex fallback for non-numeric IDs
    def ev_key(x):
        try:
            return (0, int(x))
        except ValueError:
            return (1, x)
    ev_sorted = sorted(eurovoc_used, key=ev_key)
    N_LABELS = len(ev_sorted)
    ev_to_int = {ev: i for i, ev in enumerate(ev_sorted)}
    print(f'  N_TRAIN={N_TRAIN}  N_LABELS={N_LABELS}  N_FEATURES={N_FEATURES}')

    with np.errstate(divide='ignore', invalid='ignore'):
        idf = np.where(df > 0, np.log(N_TRAIN / df), 0.0).astype(np.float32)
    nonzero = int((idf > 0).sum())
    print(f'  IDF: min={idf[idf>0].min():.4f}  max={idf.max():.4f}  '
          f'nonzero={nonzero}/{N_FEATURES}')

    # EUROVOC titles
    ev_title_map = {}
    with open(SRC_EUROVOC) as f:
        for line in f:
            o = json.loads(line)
            ev_title_map[o['id']] = o['title']
    mapped = sum(1 for ev in ev_sorted if ev in ev_title_map)
    print(f'  eurovoc titles: {mapped}/{N_LABELS} mapped')

    # ─── Pass 2: encode each split ───
    print('[2/3] pass 2 — encoding')
    for split_name, raw_prefix, member in SPLITS:
        N = sizes[split_name]
        t_split = time.time()
        bow_path = BOW / f'{split_name}.txt'
        raw_path = RAW / f'{raw_prefix}.json.gz'
        total_nnz = 0

        with zipfile.ZipFile(SRC_ZIP) as z, \
             z.open(member) as fin, \
             open(bow_path, 'w') as fbow, \
             gzip.open(raw_path, 'wt') as fraw:

            fbow.write(f'{N} {N_FEATURES} {N_LABELS}\n')

            for idx, line in enumerate(fin):
                o = json.loads(line)
                text = doc_text(o)

                ids = tok.encode(text).ids
                counts = Counter(i for i in ids if i != unk_id)

                fv_parts = []
                for fid in sorted(counts):
                    c = counts[fid]
                    w = (1.0 + math.log(c)) * float(idf[fid])
                    if w > 0:
                        fv_parts.append(f'{fid}:{w:.6f}')

                labels = sorted({ev_to_int[ev] for ev in o['eurovoc_concepts']})
                fbow.write(f'{",".join(str(l) for l in labels)} {" ".join(fv_parts)}\n')
                total_nnz += len(fv_parts)

                fraw.write(json.dumps({
                    'title': o.get('title', ''),
                    'content': text,
                    'target_ind': labels,
                    'celex_id': o.get('celex_id', ''),
                }) + '\n')

                if (idx + 1) % 5000 == 0:
                    print(f'    {split_name}: {idx+1}/{N}  ({time.time()-t_split:.1f}s)')

        print(f'  [{split_name}] avg nnz/row = {total_nnz/N:.1f}   '
              f'wrote {bow_path.name} + {raw_path.name}  ({time.time()-t_split:.1f}s)')

    # ─── Pass 3: lbl.json.gz ───
    print('[3/3] raw/lbl.json.gz')
    with gzip.open(RAW / 'lbl.json.gz', 'wt') as f:
        for ev in ev_sorted:
            f.write(json.dumps({
                'title': ev_title_map.get(ev, f'EUROVOC-{ev}'),
                'id': ev,
            }) + '\n')

    print(f'\nDONE ({time.time()-t_all:.1f}s total)')
    print(f'\nFor train_nn.py on this dataset set:')
    print(f'  DATA_DIR   = "data/EURLex-4.3K/bow"')
    print(f'  N_FEATURES = {N_FEATURES}')
    print(f'  N_LABELS   = {N_LABELS}')


if __name__ == '__main__':
    main()
