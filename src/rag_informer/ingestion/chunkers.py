"""Doc-type-specific Parent-Child chunkers for Rules, Policies, and Procedures."""

from __future__ import annotations

import re

from rag_informer.ingestion.models import ChildChunk, ParentChunk


def _slugify(text: str, max_len: int = 40) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return slug[:max_len].strip("_") or "section"


def _recursive_split(text: str, max_chars: int = 1200, overlap_chars: int = 120) -> list[str]:
    """Pure-Python recursive splitter (paragraphs -> lines -> sentences -> words)."""
    text = text.strip()
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]

    separators = ["\n\n", "\n", ". ", " "]
    parts: list[str] = []
    for sep in separators:
        if sep in text:
            raw_parts = text.split(sep)
            parts = [p + (sep if sep == ". " and not p.endswith(".") else "") for p in raw_parts]
            break
    if not parts:
        return [text[i : i + max_chars] for i in range(0, len(text), max_chars - overlap_chars)]

    chunks: list[str] = []
    current = ""
    for part in parts:
        part = part.strip()
        if not part:
            continue
        candidate = f"{current}\n{part}".strip() if current else part
        if len(candidate) <= max_chars:
            current = candidate
            continue

        if current:
            chunks.append(current)
            tail = current[-overlap_chars:] if overlap_chars > 0 else ""
            # Snap overlap to a clean word boundary when possible.
            if " " in tail:
                tail = tail.split(" ", 1)[1]
            if len(part) > max_chars:
                chunks.extend(
                    _recursive_split(part, max_chars=max_chars, overlap_chars=overlap_chars)
                )
                current = ""
            else:
                combined = f"{tail} {part}".strip() if tail else part
                current = combined if len(combined) <= max_chars else part
        else:
            # Single part still exceeds max_chars; recurse on finer separator.
            chunks.extend(_recursive_split(part, max_chars=max_chars, overlap_chars=overlap_chars))
            current = ""

    if current:
        chunks.append(current)
    return chunks


def _split_by_headings(
    text: str,
    heading_re: re.Pattern[str],
    default_title: str,
) -> list[tuple[str, str]]:
    """Split text into `(heading, block_text)` sections whenever `heading_re` matches."""
    lines = text.splitlines()
    sections: list[tuple[str, list[str]]] = []
    current_title = default_title
    current_lines: list[str] = []

    for line in lines:
        stripped = line.strip()
        if heading_re.match(stripped):
            body = "\n".join(current_lines).strip()
            if body:
                sections.append((current_title, current_lines))
            current_title = stripped
            current_lines = [line]
        else:
            current_lines.append(line)

    if "\n".join(current_lines).strip():
        sections.append((current_title, current_lines))

    return [(title, "\n".join(body).strip()) for title, body in sections]


def _make_child_chunks(
    parent: ParentChunk,
    raw_segments: list[tuple[str, str]],
    max_chars: int,
    overlap_chars: int,
) -> list[ChildChunk]:
    """Split parent segments into breadcrumb-prefixed ChildChunks linked by parent_id."""
    children: list[ChildChunk] = []
    counter = 0
    for sub_label, seg_text in raw_segments:
        pieces = _recursive_split(seg_text, max_chars=max_chars, overlap_chars=overlap_chars)
        for piece in pieces:
            counter += 1
            breadcrumb = f"[{parent.source} | {parent.doc_type.upper()} | {sub_label}]"
            chunk_id = f"{parent.parent_id}__c{counter:03d}"
            children.append(
                ChildChunk(
                    chunk_id=chunk_id,
                    parent_id=parent.parent_id,
                    doc_type=parent.doc_type,
                    source=parent.source,
                    section=sub_label,
                    text=f"{breadcrumb}\n{piece}",
                    metadata={**parent.metadata, "sub_section": sub_label},
                )
            )
    return children


# ---------------------------------------------------------------------------
# 1. RULES CHUNKER (Structure-first: Rule -> Sub-rule Parents -> Clause Children)
# ---------------------------------------------------------------------------
_RULE_HEADING_RE = re.compile(
    r"^(?:PART\s+[IVX]+|SCHEDULE|\[?\d+[A-Z]?\.\s+(?:\(\d+\)\s+)?[A-Z])"
)
_SUBRULE_SPLIT_RE = re.compile(r"^(?:\d*\[)?\((\d+)\)\s+")
_CLAUSE_SPLIT_RE = re.compile(r"^(?:\d*\[)?\(([a-z]{1,2})\)\s+")


def _group_clause_blocks_for_parents(
    title: str,
    body: str,
    max_parent_chars: int,
) -> list[tuple[str, str]]:
    """Group clauses of an oversized sub-rule into manageable parent sections."""
    clause_blocks = _split_by_headings(body, _CLAUSE_SPLIT_RE, default_title=title)
    if len(clause_blocks) <= 1:
        return [(title, body)]

    grouped: list[tuple[str, str]] = []
    buf_texts: list[str] = []
    first_label = ""
    last_label = ""

    for c_title, c_body in clause_blocks:
        clause_tag = "intro" if c_title == title else c_title[:18].strip()
        candidate_len = sum(len(t) for t in buf_texts) + len(c_body)
        if buf_texts and candidate_len > max_parent_chars:
            group_label = (
                f"{title[:50]} [{first_label} .. {last_label}]"
                if first_label != last_label
                else f"{title[:50]} [{first_label}]"
            )
            grouped.append((group_label, "\n\n".join(buf_texts)))
            buf_texts = [c_body]
            first_label = clause_tag
            last_label = clause_tag
        else:
            if not buf_texts:
                first_label = clause_tag
            last_label = clause_tag
            buf_texts.append(c_body)

    if buf_texts:
        group_label = (
            f"{title[:50]} [{first_label} .. {last_label}]"
            if first_label != last_label
            else f"{title[:50]} [{first_label}]"
        )
        grouped.append((group_label, "\n\n".join(buf_texts)))
    return grouped


def chunk_rules_doc(
    text: str,
    source: str,
    child_max_chars: int = 1100,
    parent_soft_max_chars: int = 4500,
) -> tuple[list[ParentChunk], list[ChildChunk]]:
    """Chunk statutory rules: Rule/Sub-rule parents, clause-aware children."""
    raw_sections = _split_by_headings(text, _RULE_HEADING_RE, default_title="Preamble")

    parents: list[ParentChunk] = []
    children: list[ChildChunk] = []
    current_part = "General"

    for idx, (title, body) in enumerate(raw_sections, start=1):
        if title.startswith("PART ") or title == "SCHEDULE":
            current_part = title
            if len(body.splitlines()) <= 3:
                continue

        # Long rules like Rule 3 or Rule 4 are split at sub-rules `(1)`, `(2)` and clause groups.
        if len(body) > parent_soft_max_chars:
            sub_blocks: list[tuple[str, str]] = []
            for sub_title, sub_body in _split_by_headings(
                body, _SUBRULE_SPLIT_RE, default_title=title
            ):
                base_label = (
                    title if sub_title == title else f"{title[:50]} :: {sub_title[:35]}"
                )
                if len(sub_body) > parent_soft_max_chars:
                    sub_blocks.extend(
                        _group_clause_blocks_for_parents(
                            base_label, sub_body, parent_soft_max_chars
                        )
                    )
                else:
                    sub_blocks.append((base_label, sub_body))
        else:
            sub_blocks = [(title, body)]

        for sub_idx, (label, sub_body) in enumerate(sub_blocks, start=1):
            parent_id = f"rule_{idx:02d}_{sub_idx:02d}_{_slugify(label, 28)}"
            parent = ParentChunk(
                parent_id=parent_id,
                doc_type="rule",
                source=source,
                section=label,
                text=sub_body,
                metadata={"part": current_part, "rule_heading": title[:100]},
            )
            parents.append(parent)

            clause_blocks = _split_by_headings(sub_body, _CLAUSE_SPLIT_RE, default_title=label)
            clause_segments = [
                (label if c_title == label else f"{label} ({c_title[:25]})", c_body)
                for c_title, c_body in clause_blocks
            ]
            children.extend(
                _make_child_chunks(
                    parent,
                    clause_segments,
                    max_chars=child_max_chars,
                    overlap_chars=100,
                )
            )

    return parents, children


# ---------------------------------------------------------------------------
# 2. POLICY CHUNKER (Section Parents -> Paragraph / Sentence Children)
# ---------------------------------------------------------------------------
_POLICY_HEADING_RE = re.compile(
    r"^(?:Preamble|I+\.\s*Vision|I+\.\s*|II\.\s*Mission|III\.\s*Objectives|"
    r"IV\.\s*Strategies|V\.\s*Operationalisation|[A-N]\.\s+[A-Z])"
)


def _sentence_aware_split(text: str, max_chars: int = 900) -> list[str]:
    """Group paragraphs/sentences without breaking mid-sentence."""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: list[str] = []
    current = ""
    for para in paragraphs:
        candidate = f"{current}\n\n{para}".strip() if current else para
        if len(candidate) <= max_chars:
            current = candidate
            continue
        if current:
            chunks.append(current)
            current = ""
        if len(para) <= max_chars:
            current = para
        else:
            # Split long paragraph cleanly on sentence boundaries.
            sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", para)
            buf = ""
            for sent in sentences:
                cand = f"{buf} {sent}".strip() if buf else sent
                if len(cand) <= max_chars:
                    buf = cand
                else:
                    if buf:
                        chunks.append(buf)
                    buf = sent if len(sent) <= max_chars else ""
                    if not buf:
                        chunks.extend(_recursive_split(sent, max_chars=max_chars, overlap_chars=80))
            if buf:
                current = buf
    if current:
        chunks.append(current)
    return chunks


def chunk_policy_doc(
    text: str,
    source: str,
    child_max_chars: int = 900,
) -> tuple[list[ParentChunk], list[ChildChunk]]:
    """Chunk policy documents: Strategy/Section parents, sentence-aware children."""
    raw_sections = _split_by_headings(text, _POLICY_HEADING_RE, default_title="Header")
    parents: list[ParentChunk] = []
    children: list[ChildChunk] = []

    for idx, (title, body) in enumerate(raw_sections, start=1):
        # Skip standalone header-only lines like `IV. Strategies` or orphan `I.`
        if len(body.splitlines()) <= 2 and len(body) < 80:
            continue

        parent_id = f"policy_{idx:02d}_{_slugify(title, 32)}"
        parent = ParentChunk(
            parent_id=parent_id,
            doc_type="policy",
            source=source,
            section=title,
            text=body,
            metadata={"policy_section": title[:100]},
        )
        parents.append(parent)

        child_texts = _sentence_aware_split(body, max_chars=child_max_chars)
        for c_idx, c_text in enumerate(child_texts, start=1):
            breadcrumb = f"[{source} | POLICY | {title}]"
            children.append(
                ChildChunk(
                    chunk_id=f"{parent_id}__c{c_idx:03d}",
                    parent_id=parent_id,
                    doc_type="policy",
                    source=source,
                    section=title,
                    text=f"{breadcrumb}\n{c_text}",
                    metadata={"policy_section": title[:100]},
                )
            )

    return parents, children


# ---------------------------------------------------------------------------
# 3. PROCEDURE CHUNKER (Workflow/Channel Parents -> Reporting/Action Children)
# ---------------------------------------------------------------------------
_PROC_HEADING_RE = re.compile(
    r"^(?:1\.\s*Introduction:|2\.\s*Purpose of the SoP:|"
    r"3\.\s*Guidelines for individuals.*|"
    r"One Stop Centres \(OSCs\):|Approach Intermediaries:|"
    r"National Cybercrime Reporting Portal \(NCRP\):|"
    r"Law Enforcement Agencies \(LEAs\) / Police Station:|"
    r"General Coordination & Follow-up:)"
)
_PROC_STAGE_RE = re.compile(r"^(?:Reporting:|Action to be taken.*:|Disclaimer:)$")


def chunk_procedure_doc(
    text: str,
    source: str,
    child_max_chars: int = 1000,
) -> tuple[list[ParentChunk], list[ChildChunk]]:
    """Chunk SOPs/procedures: Actor/Channel parents, Reporting/Action step children."""
    raw_sections = _split_by_headings(text, _PROC_HEADING_RE, default_title="Overview")
    parents: list[ParentChunk] = []
    children: list[ChildChunk] = []

    for idx, (title, body) in enumerate(raw_sections, start=1):
        # Skip brief intro banner line for `3. Guidelines...` if it's just 3 lines.
        if title.startswith("3. Guidelines") and len(body.splitlines()) <= 4:
            continue

        clean_title = title.rstrip(":")
        parent_id = f"proc_{idx:02d}_{_slugify(clean_title, 32)}"
        parent = ParentChunk(
            parent_id=parent_id,
            doc_type="procedure",
            source=source,
            section=clean_title,
            text=body,
            metadata={"channel": clean_title[:100]},
        )
        parents.append(parent)

        stage_blocks = _split_by_headings(body, _PROC_STAGE_RE, default_title=clean_title)
        stage_segments = [
            (
                clean_title
                if s_title == clean_title
                else f"{clean_title} > {s_title.rstrip(':')}",
                s_body,
            )
            for s_title, s_body in stage_blocks
        ]
        children.extend(
            _make_child_chunks(
                parent,
                stage_segments,
                max_chars=child_max_chars,
                overlap_chars=80,
            )
        )

    return parents, children


def chunk_document(
    doc_type: str, text: str, source: str
) -> tuple[list[ParentChunk], list[ChildChunk]]:
    """Dispatch document to its doc-type-specific Parent-Child chunker."""
    if doc_type == "rule":
        return chunk_rules_doc(text, source)
    if doc_type == "policy":
        return chunk_policy_doc(text, source)
    if doc_type == "procedure":
        return chunk_procedure_doc(text, source)
    raise ValueError(f"Unsupported doc_type: {doc_type!r}")
