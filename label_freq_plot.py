import argparse
from collections import Counter

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

import dataset_config

ap = argparse.ArgumentParser()
dataset_config.add_argument(ap)
args = ap.parse_args()
cfg = dataset_config.get(args.dataset)

train_path = cfg['data_dir'] / 'bow' / 'train.txt'

label_counts = Counter()

with open(train_path, 'r') as f:
    header = f.readline().strip().split()
    n_samples, n_features, n_labels = int(header[0]), int(header[1]), int(header[2])
    print(f"Dataset: {cfg['display_name']}  ({n_samples} samples, {n_features} features, {n_labels} labels)")

    for line in f:
        parts = line.strip().split(' ', 1)
        if not parts[0]:
            continue
        labels_str = parts[0]
        for lbl in labels_str.split(','):
            label_counts[int(lbl)] += 1

print(f"Labels with at least 1 sample: {len(label_counts)}")

freqs = np.array(sorted(label_counts.values(), reverse=True))

print(f"Max freq: {freqs[0]}, Min freq: {freqs[-1]}, Median freq: {np.median(freqs)}")
print(f"Labels with freq <= 5: {int(np.sum(freqs <= 5))}")
print(f"Labels with freq == 1: {int(np.sum(freqs == 1))}")

fig, ax = plt.subplots(figsize=(12, 6))
ax.bar(range(len(freqs)), freqs, width=1.0,
       color=sns.color_palette("viridis", as_cmap=True)(0.4), edgecolor='none')
ax.set_yscale('log')
ax.set_xlabel('Label Rank (sorted by frequency)', fontsize=13)
ax.set_ylabel('Frequency (log scale)', fontsize=13)
ax.set_title(f"{cfg['display_name']}: Label Frequency Distribution", fontsize=15)
ax.set_xlim(-500, len(freqs) + 500)
sns.despine()
plt.tight_layout()

out_path = f"label_frequency_distribution_{args.dataset or dataset_config.DEFAULT}.jpg"
plt.savefig(out_path, dpi=150, bbox_inches='tight')
print(f"Saved {out_path}")
