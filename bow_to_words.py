"""Convert BoW features to token strings using the vocabulary (Xf.txt)."""

import argparse
import dataset_config

ap = argparse.ArgumentParser()
dataset_config.add_argument(ap)
args = ap.parse_args()
cfg = dataset_config.get(args.dataset)

DATA_DIR = cfg['data_dir'] / 'bow'
OUTPUT_DIR = cfg['data_dir']

# Load vocabulary: line i = token for feature ID i
print(f"Dataset: {cfg['display_name']}")
print("Loading vocabulary...")
vocab = []
with open(DATA_DIR / 'Xf.txt') as f:
    for line in f:
        vocab.append(line.strip())
print(f"Vocabulary size: {len(vocab)}")


def convert(split_name, input_file, output_file, preview_file, n_preview=20):
    print(f"\nConverting {split_name}...")
    count = 0
    with open(input_file, 'r') as fin, \
         open(output_file, 'w') as fout, \
         open(preview_file, 'w') as fprev:

        header = fin.readline()  # skip header

        for line in fin:
            parts = line.strip().split(' ', 1)
            if len(parts) < 2:
                # No features, just labels
                fout.write('\n')
                if count < n_preview:
                    fprev.write('\n')
                count += 1
                continue

            feat_str = parts[1]
            tokens = []
            for fv in feat_str.split(' '):
                feat_id = int(fv.split(':')[0])
                tokens.append(vocab[feat_id])

            token_line = ' '.join(tokens)
            fout.write(token_line + '\n')
            if count < n_preview:
                fprev.write(token_line + '\n')
            count += 1

    print(f"  Wrote {count} lines to {output_file}")
    print(f"  Preview ({n_preview} lines) saved to {preview_file}")


convert("train",
        DATA_DIR / 'train.txt',
        OUTPUT_DIR / 'train_tokens.txt',
        OUTPUT_DIR / 'train_tokens_preview.txt')

convert("test",
        DATA_DIR / 'test.txt',
        OUTPUT_DIR / 'test_tokens.txt',
        OUTPUT_DIR / 'test_tokens_preview.txt')

print("\nDone!")
