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
    r"^(?:#{1,4}\s+.+|(?:Section|Article|Chapter)\s+\d+(?:\.\d+)*[^\n]{0,80}|[A-Z][A-Z0-9\s,&-]{4,60})$"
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
            # Approximate logical pages (~400 words/page) for DOCX citations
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


def _detect_heading(text: str, current_section: str) -> str:
    for line in text.splitlines()[:4]:
        s = line.strip()
        if s and len(s) <= 90 and _HEADING_RE.match(s):
            return s.lstrip("#").strip()
    return current_section


def chunk_pages_recursive(
    filename: str,
    workspace: str,
    pages: List[Tuple[int, str]],
    chunk_words: int = 220,
    overlap_words: int = 40,
) -> List[DocumentChunk]:
    """
    Splits extracted (page, text) pairs into overlapping sentence-aligned DocumentChunks
    preserving filename, page number, and section heading metadata.
    """
    chunks: List[DocumentChunk] = []
    doc_hash = hashlib.sha1(f"{workspace}||{filename}".encode("utf-8")).hexdigest()[:8]
    current_section = "Introduction"
    chunk_idx = 0

    for page_num, page_text in pages:
        current_section = _detect_heading(page_text, current_section)
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n{2,}", page_text) if s.strip()]
        if not sentences:
            continue

        buf_words: List[str] = []
        for sent in sentences:
            w = sent.split()
            if len(buf_words) + len(w) > chunk_words and buf_words:
                chunk_idx += 1
                chunk_text = " ".join(buf_words).strip()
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
                            "source": f"{filename} (p.{page_num})",
                        },
                    )
                )
                buf_words = buf_words[-overlap_words:] if overlap_words > 0 else []
            buf_words.extend(w)

        if buf_words:
            chunk_idx += 1
            chunk_text = " ".join(buf_words).strip()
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
                        "source": f"{filename} (p.{page_num})",
                    },
                )
            )

    return chunks
