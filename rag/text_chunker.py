"""Step 4: split page text into meaningful chunks without losing page numbers.

* Chunks never cross a page boundary, so every chunk has an exact page citation.
* Headings (e.g. "2.1 Linear Regression") are detected and stored as the chunk's section.
* Study material is split on sentence boundaries; syllabus files keep their line structure
  so the Planning Agent can still read "Unit 1: ... Topics: ..." lines.
"""
import re
from dataclasses import dataclass

from config import settings
from rag.pdf_loader import PageText
from rag.text_utils import split_sentences

HEADING_RE = re.compile(r"^(unit|chapter|module|section)\s+\w+\s*[:.\-]", re.I)
NUMBERED_RE = re.compile(r"^\d+(\.\d+)+\s+[A-Z]")
SMALL_WORDS = {"of", "and", "the", "in", "to", "for", "vs", "is", "a", "an", "on", "with", "or"}


def is_heading(line: str, strong_only: bool = False) -> bool:
    line = line.strip()
    if not line or len(line) > 80:
        return False
    if HEADING_RE.match(line) or NUMBERED_RE.match(line):
        return True
    if strong_only:          # syllabus files: only "Unit 1:" style lines split blocks
        return False
    if line.endswith((".", ",", ";")):
        return False
    words = [w for w in re.findall(r"[A-Za-z][A-Za-z\-]*", line) if w.lower() not in SMALL_WORDS]
    if not (1 <= len(line.split()) <= 8) or not words:
        return False
    return sum(w[0].isupper() for w in words) / len(words) >= 0.8 and line[0].isupper()


@dataclass
class Chunk:
    chunk_id: str
    text: str            # clean passage text (what gets cited)
    embed_text: str      # text used for the embedding (section title + passage)
    doc_name: str
    page: int
    section: str
    doc_type: str
    index: int


def _pack(units: list[str], size: int, overlap: int, joiner: str) -> list[str]:
    """Greedy packing of sentences/lines into chunks of ~size characters with a small overlap."""
    out, cur = [], []
    for u in units:
        if cur and len(joiner.join(cur)) + len(u) + 1 > size:
            out.append(joiner.join(cur))
            keep, total = [], 0
            for prev in reversed(cur):          # carry trailing sentences as overlap
                if total + len(prev) > overlap:
                    break
                keep.insert(0, prev)
                total += len(prev)
            cur = keep
        cur.append(u)
    if cur:
        out.append(joiner.join(cur))
    # drop a final chunk that is only the overlap of the previous one
    if len(out) > 1 and out[-1] in out[-2]:
        out.pop()
    return out


def chunk_pages(pages: list[PageText], doc_type: str = "material",
                chunk_size: int | None = None, overlap: int | None = None) -> list[Chunk]:
    size = chunk_size or settings.chunk_size
    syllabus = doc_type == "syllabus"
    overlap = 0 if syllabus else (settings.chunk_overlap if overlap is None else overlap)
    chunks: list[Chunk] = []
    section = ""
    stem_name = ""
    for page in pages:
        stem_name = re.sub(r"[^A-Za-z0-9]+", "-", page.doc_name.rsplit(".", 1)[0]).strip("-").lower()
        blocks: list[tuple[str, list[str]]] = []      # (section, lines)
        lines: list[str] = []
        has_body = False
        for raw in page.text.splitlines():
            line = raw.strip()
            if not line:
                continue
            if is_heading(line, strong_only=syllabus):
                if has_body:
                    blocks.append((section, lines))
                    lines, has_body = [], False
                section = line.rstrip(":")
                if syllabus:
                    lines.append(line)
            else:
                lines.append(line)
                has_body = True
        if lines and (has_body or syllabus):
            blocks.append((section, lines))
        n = 0
        for sec, block_lines in blocks:
            if syllabus:
                pieces = _pack(block_lines, size, 0, "\n")
            else:
                pieces = _pack(split_sentences(" ".join(block_lines)), size, overlap, " ")
            for text in pieces:
                if len(text.strip()) < 30:
                    continue
                n += 1
                chunks.append(Chunk(
                    chunk_id=f"{stem_name}-p{page.page}-c{n}", text=text.strip(),
                    embed_text=text.strip() if syllabus or not sec else f"{sec}. {text.strip()}",
                    doc_name=page.doc_name, page=page.page, section=sec,
                    doc_type=doc_type, index=len(chunks)))
    return chunks
