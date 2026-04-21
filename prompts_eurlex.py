"""Prompt builders for the EURLex-4.3K domain (EU legal documents, EUROVOC labels).

Mirrors prompts_amazon.py's public API so the generator scaffolding
(gen_synthetic.py, gen_synthetic_vllm.py) can dispatch via
dataset_config['prompt_module'] without behavioral change.

Domain semantics mapped from Amazon recommendation:
    product     -> EU legal document from EUR-Lex
    co-purchase -> EUROVOC concept annotation (topic label)
    category    -> "legislative context" = (instrument type, subject matter)

Output format is identical to prompts_amazon (### SAMPLE / CATEGORY / TITLE /
CONTENT blocks, numbered plan lines) so parse_plan + parse_samples are shared.
"""


EXISTING_CAP = 8        # hard cap on existing samples shown to the LM
MAX_CONTENT_CHARS = 400 # per-sample content truncation (legal docs are long)


def _format_existing(existing, label_titles, max_content_chars=MAX_CONTENT_CHARS, cap=EXISTING_CAP):
    """Render existing samples for the LM, capped in both count and per-sample length.

    High-freq EUROVOC concepts can have hundreds of training docs; without a
    cap the prompt easily exceeds the 8,192-token max_model_len. 8 samples
    with 400-char content blocks lands the total prompt comfortably under 2K
    tokens (plus the neighborhood and instructions)."""
    blocks = []
    for i, s in enumerate(existing[:cap], 1):
        content = (s.get('content') or '').replace('\t', ' ').replace('\n', ' ')
        if len(content) > max_content_chars:
            content = content[:max_content_chars] + " [truncated]"
        others = [label_titles[l] for l in s['other_labels']][:4]
        other_str = f"\nOther EUROVOC concepts on this document: {others}" if others else ""
        blocks.append(
            f"--- Existing document {i} ---\n"
            f"Title: {s['title']}\n"
            f"Content: {content}{other_str}"
        )
    if len(existing) > cap:
        blocks.append(f"(+{len(existing) - cap} more existing documents omitted for brevity)")
    return "\n\n".join(blocks)


def _format_neighborhood(neighborhood):
    if not neighborhood:
        return "(none — existing documents have no other EUROVOC co-concepts)"
    return "\n".join(
        f"- {x['title']}  (via EUROVOC co-concept: {x['via_co_label']!r})"
        for x in neighborhood
    )


def build_plan_prompt(label_title, existing, neighborhood, label_titles, n_categories):
    exist_lines = []
    for i, s in enumerate(existing[:EXISTING_CAP], 1):
        others = [label_titles[l] for l in s['other_labels']][:4]
        exist_lines.append(
            f"{i}. {s['title']}"
            + (f"\n   Other EUROVOC concepts: {others}" if others else "")
        )
    if len(existing) > EXISTING_CAP:
        exist_lines.append(f"(+{len(existing) - EXISTING_CAP} more omitted)")
    existing_str = "\n".join(exist_lines)
    nb_str = _format_neighborhood(neighborhood)

    return f"""You are planning data augmentation for an EU legal-document classification model. Each training sample is a document from EUR-Lex (the EU legislation database); its labels are EUROVOC concepts — thesaurus terms that index the document's subject matter.

TARGET EUROVOC CONCEPT:
"{label_title}"

EXISTING TRAINING DOCUMENTS (already annotated with this concept):
{existing_str}

NEIGHBORHOOD — titles of other EUR-Lex documents that share a EUROVOC concept with our existing documents. These hint at the range of real EU legislation that touches this topic:
{nb_str}

Your task: propose {n_categories} distinct LEGISLATIVE CONTEXTS for synthetic documents that would plausibly be annotated with the target EUROVOC concept, BUT whose contexts are different from every existing document above. Use the neighborhood to ground your intuition about what real legislation in this space looks like.

A legislative context combines:
- Instrument type — e.g. "Commission Implementing Regulation", "Council Decision", "Commission Directive", "Commission Recommendation", "Notice of initiation", "Commission Communication", "Council Regulation", "Commission Implementing Decision".
- Subject matter — a concrete specific topic the legislation addresses.

Example context: "Commission Implementing Regulation imposing provisional anti-dumping duty on bicycle imports from Cambodia".

Rules:
- Each context must be a realistic EU legal instrument and subject pairing.
- No two contexts should share the same instrument type AND subject matter.
- Do NOT propose a context that matches any existing document above.

Output EXACTLY {n_categories} lines, in this format, nothing else:
1. <context> — <one-sentence rationale tying it to the target concept>
2. <context> — <one-sentence rationale tying it to the target concept>
...
"""


def build_gen_prompt(label_title, existing, label_titles, categories):
    """Build a single prompt asking for one document per pinned context in one output."""
    existing_str = _format_existing(existing, label_titles)

    cat_lines = "\n".join(
        f"  {i}. Context: {c['category']}\n     Rationale: {c['rationale']}"
        for i, c in enumerate(categories, 1)
    )
    n = len(categories)
    format_block = "\n\n".join(
        f"### SAMPLE {i}\n"
        f"CATEGORY: {c['category']}\n"
        f"TITLE: <EUR-Lex-style title, one line>\n"
        f"CONTENT: <100-200 words of recitals or a short article in formal EU-legal register>"
        for i, c in enumerate(categories, 1)
    )

    return f"""You are writing {n} synthetic training documents for an EU legal-document classification model, one per pinned legislative context.

TARGET EUROVOC CONCEPT (every synthetic document must plausibly be annotated with this concept):
"{label_title}"

EXISTING DOCUMENTS already annotated with this concept (do NOT paraphrase any of them):
{existing_str}

THE {n} PINNED CONTEXTS (one document each — each MUST be a document of its pinned context):
{cat_lines}

For EACH context, write a plausible EUR-Lex document in that context. The TITLE should resemble a real EUR-Lex title — e.g. "Commission Implementing Regulation (EU) No 727/2014 of 30 June 2014 initiating a 'new exporter' review of Council Implementing Regulation (EU) No 1389/2011". The CONTENT should be 100-200 words of recitals (citing legal bases: "Having regard to the Treaty on the Functioning of the European Union...", "Whereas:", etc.) or a short article, in the formal register of EU legislation.

Output EXACTLY this format ({n} blocks, nothing else before, between, or after):

{format_block}
"""


def build_direct_gen_prompt(label_title, existing, neighborhood, label_titles, n):
    """Single-call, no-plan path: model picks its own contexts and writes n docs.

    Used when n is small enough that the plan step is not worth its cost
    (default: n == 1). Output format matches build_gen_prompt so parse_samples
    works unchanged.
    """
    existing_str = _format_existing(existing, label_titles)
    nb_str = _format_neighborhood(neighborhood)

    plural = "s" if n > 1 else ""
    distinct_clause = (
        f"{n} DISTINCT legislative contexts (different instrument types or subject matter)"
        if n > 1 else "1 legislative context"
    )
    format_block = "\n\n".join(
        f"### SAMPLE {i}\n"
        f"CATEGORY: <your chosen legislative context: instrument type + subject matter>\n"
        f"TITLE: <EUR-Lex-style title, one line>\n"
        f"CONTENT: <100-200 words of recitals or a short article in formal EU-legal register>"
        for i in range(1, n + 1)
    )

    return f"""You are writing {n} synthetic training document{plural} for an EU legal-document classification model. Each sample is an EU legal document that would plausibly be annotated with the TARGET EUROVOC CONCEPT but belongs to a DIFFERENT legislative context than any existing document.

TARGET EUROVOC CONCEPT:
"{label_title}"

EXISTING DOCUMENTS already annotated with this concept (do NOT paraphrase any of them; your synthetic document{plural} must use different instrument types or subject matter):
{existing_str}

NEIGHBORHOOD — titles of other EUR-Lex documents that share a EUROVOC concept with the existing documents. Use these to ground your intuition about what real legislation in this space looks like:
{nb_str}

Pick {distinct_clause} that would plausibly carry the target EUROVOC concept. A legislative context combines (a) an instrument type — e.g. "Commission Implementing Regulation", "Council Decision", "Commission Directive", "Commission Recommendation", "Notice of initiation", "Commission Communication" — with (b) a concrete subject matter.

For each, write a plausible EUR-Lex document. The TITLE should resemble a real EUR-Lex title (e.g. "Commission Implementing Regulation (EU) No 727/2014 of 30 June 2014 initiating..."). The CONTENT should be 100-200 words of recitals (citing legal bases: "Having regard to the Treaty on the Functioning of the European Union...", "Whereas:", etc.) or a short article, in the formal register of EU legislation.

Output EXACTLY this format ({n} block{plural}, nothing else before, between, or after):

{format_block}
"""
