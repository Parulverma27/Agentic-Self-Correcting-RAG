"""
Phase 2: Page-Aware Recursive Document Parser & Chunker.
Supports PDF (.pdf via pypdf), Word (.docx via python-docx), and plain text/Markdown (.txt, .md).
Preserves exact page numbers and detected section headings in every chunk's metadata
for clickable [Doc, p.X] citations.
"""
import hashlib
import io
import re
from typing import Any, Dict, List, Tuple

from app.schemas import DocumentChunk

_HEADING_RE = re.compile(
    r"^(?:#{1,4}\s+.+|(?:Section|Article|Chapter)\s+\d+(?:\.\d+)*[^\n]{0,80}|[A-Z][A-Z0-9\s,&/-]{2,50})$"
)

_INLINE_SECTION_RE = re.compile(
    r"(?:^|\n|\s)(SUMMARY|OBJECTIVE|PROFILE|EDUCATION|SKILLS|TECHNICAL SKILLS|CORE COMPETENCIES|"
    r"EXPERIENCE|WORK EXPERIENCE|INTERNSHIPS?|PROJECTS|KEY PROJECTS|CERTIFICATIONS?|ACHIEVEMENTS?|"
    r"AWARDS|PUBLICATIONS|RESEARCH|LANGUAGES|LEADERSHIP|EXTRACURRICULAR|REFERENCES)\b"
)


def extract_pages_from_bytes(filename: str, raw_bytes: bytes) -> List[Tuple[int, str]]:
    """Extracts (page_number, text) tuples from PDF, DOCX, TXT, or MD bytes."""
    ext = (filename.rsplit(".", 1)[-1] if "." in filename else "txt").lower()
    if ext == "pdf":
        try:
            from pypdf import PdfReader
            reader = PdfReader(io.BytesIO(raw_bytes))
            pages: List[Tuple[int, str]] = []
            for idx, page in enumerate(reader.pages, start=1):
                txt = (page.extract_text() or "").strip()
                if txt:
                    pages.append((idx, txt))
            return pages if pages else [(1, raw_bytes.decode("utf-8", errors="ignore"))]
        except ImportError:
            return [(1, raw_bytes.decode("utf-8", errors="ignore"))]

    if ext == "docx":
        try:
            import docx
            doc = docx.Document(io.BytesIO(raw_bytes))
            paras = [p.text.strip() for p in doc.paragraphs if p.text and p.text.strip()]
            pages = []
            buf: List[str] = []
            wc = 0
            page_num = 1
            for p in paras:
                buf.append(p)
                wc += len(p.split())
                if wc >= 400:
                    pages.append((page_num, "\n\n".join(buf)))
                    page_num += 1
                    buf, wc = [], 0
            if buf:
                pages.append((page_num, "\n\n".join(buf)))
            return pages if pages else [(1, "")]
        except ImportError:
            return [(1, raw_bytes.decode("utf-8", errors="ignore"))]

    text = raw_bytes.decode("utf-8", errors="ignore").strip()
    return [(1, text)] if text else []


def _normalize_sections(page_text: str) -> str:
    """Inserts clean paragraph breaks before known section headings and bullets in PDF text."""
    text = page_text.replace("\r\n", "\n").replace("\r", "\n")
    # Ensure inline ALL-CAPS section headers (common in pypdf resume extraction) start their own block
    text = _INLINE_SECTION_RE.sub(lambda m: f"\n\n{m.group(1)}\n", text)
    # Put bullet symbols on clean lines so bullets don't glue into one massive run-on sentence
    text = re.sub(r"\s*([•▪◦])\s*", r"\n• ", text)
    return text.strip()


def _detect_heading(text: str, current_section: str) -> str:
    for line in text.splitlines()[:4]:
        s = line.strip()
        if s and len(s) <= 80 and _HEADING_RE.match(s):
            return s.lstrip("#").strip()
    return current_section


def _split_into_section_blocks(page_text: str, default_section: str) -> List[Tuple[str, str]]:
    """Splits a page into (section_name, block_text) segments at heading boundaries."""
    normalized = _normalize_sections(page_text)
    raw_blocks = [b.strip() for b in re.split(r"\n{2,}", normalized) if b.strip()]
    sections: List[Tuple[str, str]] = []
    current_sec = default_section

    for block in raw_blocks:
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        if not lines:
            continue
        first = lines[0]
        if len(first) <= 80 and _HEADING_RE.match(first):
            current_sec = first.lstrip("#").strip()
            body = "\n".join(lines[1:]).strip()
            if body:
                sections.append((current_sec, f"{current_sec}\n{body}"))
        else:
            sections.append((current_sec, "\n".join(lines)))

    return sections if sections else [(default_section, normalized)]


def chunk_pages_recursive(
    filename: str,
    workspace: str,
    pages: List[Tuple[int, str]],
    chunk_words: int = 100,
    overlap_words: int = 20,
) -> List[DocumentChunk]:
    """
    Splits extracted (page, text) pairs into focused, section-aware overlapping DocumentChunks
    (~100 words each) preserving filename, page number, section heading, and bullet formatting.
    """
    chunks: List[DocumentChunk] = []
    doc_hash = hashlib.sha1(f"{workspace}||{filename}".encode("utf-8")).hexdigest()[:8]
    doc_title = re.sub(r"\.[^.]+$", "", filename).replace("_", " ").replace("-", " ").strip() or filename
    current_section = "Overview"
    chunk_idx = 0

    def _with_context_header(sec: str, body: str) -> str:
        header = f"[Document: {doc_title} | Section: {sec}]"
        return f"{header}\n{body.strip()}"

    for page_num, page_text in pages:
        section_blocks = _split_into_section_blocks(page_text, current_section)
        for sec_name, block_text in section_blocks:
            current_section = sec_name
            # Split within each section by newlines/bullets or sentence boundaries
            units = [
                u.strip()
                for u in re.split(r"\n+|(?<=[.!?])\s+(?=[A-Z0-9•\-])", block_text)
                if u.strip()
            ]
            if not units:
                continue

            buf_units: List[str] = []
            buf_wc = 0
            for unit in units:
                u_words = len(unit.split())
                if buf_wc + u_words > chunk_words and buf_units:
                    chunk_idx += 1
                    chunk_text = _with_context_header(current_section, "\n".join(buf_units))
                    chunks.append(
                        DocumentChunk(
                            chunk_id=f"doc_{doc_hash}_p{page_num}_c{chunk_idx:03d}",
                            domain=workspace,
                            text=chunk_text,
                            metadata={
                                "filename": filename,
                                "title": filename,
                                "page": page_num,
                                "section": current_section,
                                "source": f"{filename} • {current_section} (p.{page_num})",
                            },
                        )
                    )
                    # Keep a small overlap from the last unit if under overlap_words
                    if overlap_words > 0 and buf_units:
                        tail_words = buf_units[-1].split()[-overlap_words:]
                        buf_units = [" ".join(tail_words)]
                        buf_wc = len(tail_words)
                    else:
                        buf_units = []
                        buf_wc = 0
                buf_units.append(unit)
                buf_wc += u_words

            if buf_units:
                chunk_idx += 1
                chunk_text = _with_context_header(current_section, "\n".join(buf_units))
                chunks.append(
                    DocumentChunk(
                        chunk_id=f"doc_{doc_hash}_p{page_num}_c{chunk_idx:03d}",
                        domain=workspace,
                        text=chunk_text,
                        metadata={
                            "filename": filename,
                            "title": filename,
                            "page": page_num,
                            "section": current_section,
                            "source": f"{filename} • {current_section} (p.{page_num})",
                        },
                    )
                )

    return chunks
