#!/bin/bash
# Download LF-AmazonTitles-131K from the Extreme Classification Repository
# Source: http://manikvarma.org/downloads/XC/XMLRepository.html

set -e
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

pip install -q gdown 2>/dev/null

echo "Downloading BoW features..."
gdown "https://drive.google.com/uc?id=1VlfcdJKJA99223fLEawRmrXhXpwjwJKn" -O bow.zip
echo "Downloading raw text..."
gdown "https://drive.google.com/uc?id=1WuquxCAg8D4lKr-eZXPv4nNw2S2lm7_E" -O raw.zip

echo "Extracting..."
python3 -c "
import zipfile, os

for archive, dest in [('bow.zip', 'bow'), ('raw.zip', 'raw')]:
    os.makedirs(dest, exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        for member in z.namelist():
            if member.endswith('/'):
                continue
            fname = member.split('/')[-1]
            with z.open(member) as src, open(os.path.join(dest, fname), 'wb') as dst:
                dst.write(src.read())
"

rm -f bow.zip raw.zip
echo "Done. Files in bow/ and raw/"
