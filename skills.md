# Skills & Learnings

## LF-AmazonTitles-131K Dataset

### Data Format (bow/train.txt)
- First line is a header: `num_samples num_features num_labels` (space-separated)
- Each subsequent line: `label1,label2,... feat_id:value feat_id:value ...`
  - Labels are comma-separated integers **before** the first space
  - Features are space-separated `id:value` pairs after the labels

### Label Distribution Stats
- 131,073 total labels, 294,805 training samples
- Max label frequency: 1,553 | Median: 3 | Min: 1
- 70.7% of labels (92,692) have frequency <= 5
- 19.3% of labels (25,253) appear only once (singletons)
- Distribution follows a heavy-tail / power-law shape — a small number of labels dominate while the vast majority are extremely rare

### Vocabulary (bow/Xf.txt)
- One token per line, line number = feature ID (0-indexed)
- 40,000 tokens total, WordPiece/BERT-style (includes ##-prefixed subwords, [PAD], [UNK], etc.)
- Feature IDs in train.txt/test.txt map directly to line numbers in Xf.txt

### BoW -> Token Conversion
- Each sample's features are `feat_id:tfidf_value` pairs — to recover tokens, take the feat_id and look up the corresponding line in Xf.txt
- The tfidf values are not needed for the token string, only the feat_id
- Tokens are subword pieces (not full words), so the output reads like fragmented text — this is expected

### Repo Gotcha
- `data/.gitignore` blocks `*.txt`, `*.npy`, `*.json.gz` — generated output files in data/ need `git add -f` to track

### Training Notes
- BCEWithLogitsLoss over 131K outputs on CPU is prohibitively slow — each epoch takes minutes
- Softmax (CrossEntropyLoss) is more efficient: for multi-label samples, expand each positive label into its own CE term
- The 128→131K output layer dominates compute; GPU (A100) is necessary for 1000 epochs
- Store labels as lists, not dense/sparse matrices — avoids materializing (B, 131K) target tensors

### Plotting Notes
- Log-scale on the y-axis is essential to visualize the heavy tail — linear scale compresses the tail into an invisible sliver
- `matplotlib.use('Agg')` is needed in headless/server environments (no display)
- Using `width=1.0` with `edgecolor='none'` in `ax.bar()` gives a clean filled-area look for 131K bars rather than a jagged mess of thin lines
