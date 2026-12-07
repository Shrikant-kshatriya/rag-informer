"""PDF text extraction and artifact cleaning for Indian government documents."""

from __future__ import annotations

from pathlib import Path
import re
import subprocess


_FOOTNOTE_START_RE = re.compile(
    r"^(?:\d+\s*)?(?:Subs\.|Ins\.|Omitted|Vide)\s*(?:by|G\.S\.R\.)\b"
)
_STANDALONE_PAGE_RE = re.compile(r"^Page\s+\d+\s+of\s+\d+$", re.IGNORECASE)
_STANDALONE_DIGIT_RE = re.compile(r"^\d{1,2}$")


def infer_doc_type(pdf_path: Path) -> str:
    """Infer doc_type ('rule', 'policy', or 'procedure') from filename."""
    name = pdf_path.stem.lower()
    if "rule" in name:
        return "rule"
    if "policy" in name:
        return "policy"
    if "procedure" in name or "sop" in name:
        return "procedure"
    raise ValueError(
        f"Cannot infer doc_type from filename {pdf_path.name!r}. "
        "Include 'rule', 'policy', or 'procedure'/'sop' in the filename."
    )


def extract_pdf_pages(pdf_path: Path) -> list[str]:
    """Extract raw text per page using pypdf when available, else poppler pdftotext."""
    try:
        from pypdf import PdfReader

        reader = PdfReader(str(pdf_path))
        return [page.extract_text() or "" for page in reader.pages]
    except ImportError:
        raw = subprocess.check_output(["pdftotext", str(pdf_path), "-"]).decode(
            "utf-8", errors="replace"
        )
        pages = raw.split("\x0c")
        if pages and not pages[-1].strip():
            pages.pop()
        return pages


def _clean_rule_page(page_text: str) -> str:
    """Strip bottom-of-page Gazette amendment footnotes from IT-rules pages."""
    lines = page_text.splitlines()
    cut_idx = len(lines)
    for idx, line in enumerate(lines):
        stripped = line.strip()
        if _FOOTNOTE_START_RE.match(stripped):
            cut_idx = idx
            # Also drop an immediately preceding standalone footnote number line.
            while cut_idx > 0 and (
                not lines[cut_idx - 1].strip()
                or _STANDALONE_DIGIT_RE.match(lines[cut_idx - 1].strip())
            ):
                if _STANDALONE_DIGIT_RE.match(lines[cut_idx - 1].strip()):
                    cut_idx -= 1
                    break
                cut_idx -= 1
            break

    kept = []
    for line in lines[:cut_idx]:
        if _STANDALONE_PAGE_RE.match(line.strip()):
            continue
        kept.append(line.rstrip())
    return "\n".join(kept)


def _strip_noise_lines(page_text: str, exact_noise: set[str]) -> str:
    """Drop page counters, standalone footnote numbers, and known recurring headers."""
    kept = []
    for line in page_text.splitlines():
        stripped = line.strip()
        if _STANDALONE_PAGE_RE.match(stripped) or _STANDALONE_DIGIT_RE.match(stripped):
            continue
        if stripped in exact_noise:
            continue
        kept.append(line.rstrip())
    return "\n".join(kept)


def _clean_policy_page(page_text: str) -> str:
    """Strip page numbers and short footnote markers from policy pages."""
    return _strip_noise_lines(page_text, {"ISO / IEC 27032-2012"})


def _clean_procedure_page(page_text: str) -> str:
    """Strip recurring SoP headers/footers and URL footnote markers."""
    return _strip_noise_lines(
        page_text,
        {
            "SOP NCII vers.1",
            "MINISTRY OF ELECTRONICS AND INFORMATION TECHNOLOGY",
            "*****",
        },
    )


def load_and_clean_pdf(pdf_path: Path, doc_type: str | None = None) -> tuple[str, str]:
    """Load a PDF and return `(doc_type, cleaned_text)`."""
    resolved_type = doc_type or infer_doc_type(pdf_path)
    pages = extract_pdf_pages(pdf_path)

    cleaner = {
        "rule": _clean_rule_page,
        "policy": _clean_policy_page,
        "procedure": _clean_procedure_page,
    }.get(resolved_type)

    if cleaner is None:
        raise ValueError(f"Unsupported doc_type: {resolved_type!r}")

    cleaned_pages = [cleaner(page) for page in pages]
    joined = "\n".join(p for p in cleaned_pages if p.strip())
    joined = re.sub(r"\n{3,}", "\n\n", joined)
    return resolved_type, joined.strip()
