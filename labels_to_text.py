"""Convert label IDs in train/test to label title strings using lbl.json.gz."""

import argparse
import gzip
import json

import dataset_config

ap = argparse.ArgumentParser()
dataset_config.add_argument(ap)
args = ap.parse_args()
cfg = dataset_config.get(args.dataset)

DATA_DIR = cfg['data_dir']
BOW_DIR = DATA_DIR / 'bow'

# Load label titles from lbl.json.gz (one JSON object per line)
print(f"Dataset: {cfg['display_name']}")
print("Loading label titles...")
label_titles = []
with gzip.open(DATA_DIR / 'raw' / 'lbl.json.gz', 'rt') as f:
    for line in f:
        obj = json.loads(line)
        label_titles.append(obj['title'])
print(f"Loaded {len(label_titles)} label titles")


def convert(split_name, input_file, output_file, preview_file, n_preview=20):
    print(f"\nConverting {split_name} labels...")
    count = 0
    with open(input_file, 'r') as fin, \
         open(output_file, 'w') as fout, \
         open(preview_file, 'w') as fprev:

        header = fin.readline()  # skip header

        for line in fin:
            parts = line.strip().split(' ', 1)
            labels_str = parts[0]
            label_ids = [int(l) for l in labels_str.split(',')]
            titles = [label_titles[lid] for lid in label_ids]
            out_line = ' | '.join(titles)

            fout.write(out_line + '\n')
            if count < n_preview:
                fprev.write(out_line + '\n')
            count += 1

    print(f"  Wrote {count} lines to {output_file}")
    print(f"  Preview ({n_preview} lines) saved to {preview_file}")


convert("train",
        BOW_DIR / 'train.txt',
        DATA_DIR / 'train_labels.txt',
        DATA_DIR / 'train_labels_preview.txt')

convert("test",
        BOW_DIR / 'test.txt',
        DATA_DIR / 'test_labels.txt',
        DATA_DIR / 'test_labels_preview.txt')

print("\nDone!")
