"""Dataset registry for the extreme_ml pipeline.

Scripts pick a dataset via `--dataset` CLI flag, the $XML_DATASET env var,
or the package DEFAULT. Each config supplies everything the rest of the
pipeline needs: data dir, feature/label counts, and the prompt domain
language that `gen_synthetic*.py` splices into its LM prompts.

Add a new dataset by appending an entry to DATASETS. Scripts that were
dataset-specific (hardcoded paths + dimensions) now read from here.
"""

import os
from pathlib import Path

DATASETS = {
    'lf-amazon-131k': {
        'data_dir': Path('data/LF-AmazonTitles-131K'),
        'n_features': 40000,
        'n_labels': 131073,
        'display_name': 'LF-AmazonTitles-131K',
        # Module from which gen_synthetic*.py imports build_plan_prompt,
        # build_gen_prompt, build_direct_gen_prompt. Lets each dataset carry
        # domain-specific prompts without branching inside the main loop.
        'prompt_module': 'prompts_amazon',
    },
    'eurlex-4.3k': {
        'data_dir': Path('data/EURLex-4.3K'),
        'n_features': 30522,
        'n_labels': 4271,
        'display_name': 'EURLex-4.3K',
        'prompt_module': 'prompts_eurlex',
    },
}

DEFAULT = 'lf-amazon-131k'


def get(name=None):
    """Resolve a dataset config. Precedence: explicit > env > DEFAULT."""
    name = (name or os.environ.get('XML_DATASET') or DEFAULT).lower()
    if name not in DATASETS:
        raise SystemExit(f"Unknown dataset {name!r}. Available: {sorted(DATASETS)}")
    return DATASETS[name]


def add_argument(ap):
    """Attach a standard --dataset flag to an argparse.ArgumentParser."""
    ap.add_argument(
        '--dataset', default=None, choices=sorted(DATASETS),
        help=f"Dataset identifier. Default = $XML_DATASET or '{DEFAULT}'.",
    )
