#!/bin/bash
# Download the raw EURLEX57K corpus + EUROVOC concept descriptors.
# After this, run `python3 data/EURLex-4.3K/build.py` from the repo root to
# tokenize into the BoW format (bow/*.txt + raw/*.json.gz).
#
# Source: I. Chalkidis et al., "Large-Scale Multi-Label Text Classification on
#         EU Legislation", ACL 2019 — hosted on archive.org.

set -e
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

echo "Downloading EURLEX57K raw text (48 MB)..."
curl -sL -o eurlex57k.zip "https://archive.org/download/EURLEX57K/dataset.zip"

echo "Downloading EUROVOC concept descriptors (320 KB)..."
curl -sL -o eurovoc_concepts.jsonl "https://archive.org/download/EURLEX57K/eurovoc_concepts.jsonl"

echo "Downloading bert-base-uncased WordPiece vocab to bow/Xf.txt (230 KB)..."
mkdir -p bow
curl -sL -o bow/Xf.txt "https://huggingface.co/bert-base-uncased/resolve/main/vocab.txt"

ls -lh eurlex57k.zip eurovoc_concepts.jsonl bow/Xf.txt
echo "Done. Next: python3 data/EURLex-4.3K/build.py"
