import numpy as np
from collections import Counter
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

# Parse train.txt: first line is header, then each line has "label1,label2,... feat:val ..."
train_path = "data/LF-AmazonTitles-131K/bow/train.txt"

label_counts = Counter()

with open(train_path, 'r') as f:
    header = f.readline().strip().split()
    n_samples, n_features, n_labels = int(header[0]), int(header[1]), int(header[2])
    print(f"Dataset: {n_samples} samples, {n_features} features, {n_labels} labels")

    for line in f:
        parts = line.strip().split(' ', 1)
        if not parts[0]:
            continue
        labels_str = parts[0]
        for lbl in labels_str.split(','):
            label_counts[int(lbl)] += 1

print(f"Labels with at least 1 sample: {len(label_counts)}")

# Sort frequencies in descending order
freqs = sorted(label_counts.values(), reverse=True)
freqs = np.array(freqs)

print(f"Max freq: {freqs[0]}, Min freq: {freqs[-1]}, Median freq: {np.median(freqs)}")
print(f"Labels with freq <= 5: {np.sum(freqs <= 5)}")
print(f"Labels with freq == 1: {np.sum(freqs == 1)}")

# Plot on log scale to show heavy tail clearly
fig, ax = plt.subplots(figsize=(12, 6))
ax.bar(range(len(freqs)), freqs, width=1.0, color=sns.color_palette("viridis", as_cmap=True)(0.4), edgecolor='none')
ax.set_yscale('log')
ax.set_xlabel('Label Rank (sorted by frequency)', fontsize=13)
ax.set_ylabel('Frequency (log scale)', fontsize=13)
ax.set_title('LF-AmazonTitles-131K: Label Frequency Distribution', fontsize=15)
ax.set_xlim(-500, len(freqs) + 500)
sns.despine()
plt.tight_layout()
plt.savefig('label_frequency_distribution.jpg', dpi=150, bbox_inches='tight')
print("Saved label_frequency_distribution.jpg")
