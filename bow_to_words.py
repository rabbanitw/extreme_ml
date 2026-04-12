"""Convert BoW features to token strings using the vocabulary (Xf.txt)."""

import sys

DATA_DIR = "data/LF-AmazonTitles-131K/bow"
OUTPUT_DIR = "data/LF-AmazonTitles-131K"

# Load vocabulary: line i = token for feature ID i
print("Loading vocabulary...")
vocab = []
with open(f"{DATA_DIR}/Xf.txt", 'r') as f:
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
        f"{DATA_DIR}/train.txt",
        f"{OUTPUT_DIR}/train_tokens.txt",
        f"{OUTPUT_DIR}/train_tokens_preview.txt")

convert("test",
        f"{DATA_DIR}/test.txt",
        f"{OUTPUT_DIR}/test_tokens.txt",
        f"{OUTPUT_DIR}/test_tokens_preview.txt")

print("\nDone!")
