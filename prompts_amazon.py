"""Prompt builders for the LF-AmazonTitles-131K domain.

Extracted from the original gen_synthetic.py. Paired with prompts_eurlex.py
and dispatched via dataset_config['prompt_module'].

All three builders return a plain user-turn string; the chat-template wrap
happens in gen_synthetic(_vllm).py.

Public API (stable across prompt modules):
    build_plan_prompt(label_title, existing, neighborhood, label_titles, n_categories) -> str
    build_gen_prompt(label_title, existing, label_titles, categories) -> str
    build_direct_gen_prompt(label_title, existing, neighborhood, label_titles, n) -> str
"""


def build_plan_prompt(label_title, existing, neighborhood, label_titles, n_categories):
    exist_lines = []
    for i, s in enumerate(existing, 1):
        others = [label_titles[l] for l in s['other_labels']][:3]
        exist_lines.append(
            f"{i}. {s['title']}"
            + (f"\n   Co-labels: {others}" if others else "")
        )
    existing_str = "\n".join(exist_lines)

    if neighborhood:
        nb_str = "\n".join(
            f"- {n['title']}  (via co-label: {n['via_co_label']!r})"
            for n in neighborhood
        )
    else:
        nb_str = "(none — existing samples have no other co-labels)"

    return f"""You are planning data augmentation for an Amazon product-recommendation model. Each training sample is an Amazon product; its labels are OTHER Amazon products that customers co-purchase with it.

TARGET LABEL:
"{label_title}"

EXISTING TRAINING SAMPLES (already map to this label):
{existing_str}

NEIGHBORHOOD — titles of other training samples that share a co-label with our existing samples. These are products customers also buy in this corner of the catalog, and they hint at the space of realistic co-purchases:
{nb_str}

Your task: propose {n_categories} distinct Amazon product CATEGORIES for synthetic samples that would plausibly be co-purchased with the target label, BUT whose categories are different from every existing sample above. Use the neighborhood to ground your intuition about what's actually bought here.

Rules:
- Each category must be a real Amazon product type (e.g. "vinyl LP album", "poetry book", "memoir", "concert film DVD", "band t-shirt", "cookbook", "action figure").
- No two categories should be the same.
- Do NOT propose a category that matches any existing sample above.

Output EXACTLY {n_categories} lines, in this format, nothing else:
1. <category name> — <one-sentence rationale>
2. <category name> — <one-sentence rationale>
...
"""


def build_gen_prompt(label_title, existing, label_titles, categories):
    """Build a single prompt that asks for one sample per category in one output."""
    blocks = []
    for i, s in enumerate(existing, 1):
        content = s['content'].replace('\t', ' ')
        if len(content) > 900:
            content = content[:900] + " [truncated]"
        others = [label_titles[l] for l in s['other_labels']][:3]
        other_str = f"\nOther labels on this sample: {others}" if others else ""
        blocks.append(f"--- Existing sample {i} ---\nTitle: {s['title']}\nContent: {content}{other_str}")
    existing_str = "\n\n".join(blocks)

    cat_lines = "\n".join(
        f"  {i}. Category: {c['category']}\n     Rationale: {c['rationale']}"
        for i, c in enumerate(categories, 1)
    )
    n = len(categories)
    format_block = "\n\n".join(
        f"### SAMPLE {i}\nCATEGORY: {c['category']}\nTITLE: <product title, one line>\nCONTENT: <100-200 word product description>"
        for i, c in enumerate(categories, 1)
    )

    return f"""You are writing {n} synthetic training samples for an Amazon product-recommendation model, one per category.

TARGET LABEL (every synthetic sample must plausibly be co-purchased with this product):
"{label_title}"

EXISTING SAMPLES already mapping to this label (do NOT paraphrase any of them):
{existing_str}

THE {n} PINNED CATEGORIES (one sample each — each sample MUST be a product of its pinned category):
{cat_lines}

For EACH category, write a plausible Amazon product listing in that category. Use natural, conventional English in the voice of a real Amazon product description.

Output EXACTLY this format ({n} blocks, nothing else before, between, or after):

{format_block}
"""


def build_direct_gen_prompt(label_title, existing, neighborhood, label_titles, n):
    """Single-call, no-plan: ask the model to pick its own categories and write n samples.

    Used when n is small enough that the plan step is not worth its cost.
    Output format matches build_gen_prompt so parse_samples works unchanged.
    """
    blocks = []
    for i, s in enumerate(existing, 1):
        content = s['content'].replace('\t', ' ')
        if len(content) > 900:
            content = content[:900] + " [truncated]"
        others = [label_titles[l] for l in s['other_labels']][:3]
        other_str = f"\nOther labels on this sample: {others}" if others else ""
        blocks.append(f"--- Existing sample {i} ---\nTitle: {s['title']}\nContent: {content}{other_str}")
    existing_str = "\n\n".join(blocks)

    if neighborhood:
        nb_str = "\n".join(
            f"- {x['title']}  (via co-label: {x['via_co_label']!r})"
            for x in neighborhood
        )
    else:
        nb_str = "(none — existing samples have no other co-labels)"

    plural = "s" if n > 1 else ""
    distinct_clause = f"{n} DISTINCT product categories (no two alike)" if n > 1 else "1 product category"
    format_block = "\n\n".join(
        f"### SAMPLE {i}\nCATEGORY: <your chosen product category>\nTITLE: <product title, one line>\nCONTENT: <100-200 word product description>"
        for i in range(1, n + 1)
    )

    return f"""You are writing {n} synthetic training sample{plural} for an Amazon product-recommendation model. Each sample is a product that would plausibly be co-purchased with the TARGET LABEL but belongs to a DIFFERENT product category than any existing sample.

TARGET LABEL:
"{label_title}"

EXISTING SAMPLES already mapping to this label (do NOT paraphrase any of them; your samples must be in categories different from these):
{existing_str}

NEIGHBORHOOD — titles of other products that share a co-label with the existing samples. Use these to ground your intuition about what is realistically co-purchased here:
{nb_str}

Pick {distinct_clause} that would plausibly be co-purchased with the target. For each, write a plausible Amazon product listing in that category using natural, conventional English.

Output EXACTLY this format ({n} block{plural}, nothing else before, between, or after):

{format_block}
"""
