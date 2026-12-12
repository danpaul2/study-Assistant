"""Extraction + chunking. Page numbers (PDF/PPTX) and section headings are preserved
in every chunk so that citations are exact."""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import get_settings

SUPPORTED = {".pdf", ".docx", ".pptx", ".txt", ".md"}

_HEADING = re.compile(
    r"^(?:#{1,4}\s+.+|\d+(?:\.\d+)*[.)]?\s+[A-Z][^\n]{2,80}|[A-Z][A-Z0-9 ,:&/-]{5,70})$")


@dataclass
class Segment:
    doc: str
    page: int | None
    section: str
    text: str


def _is_heading(line: str) -> bool:
    line = line.strip()
    return bool(line) and len(line) <= 90 and not line.endswith((".", ",", ";")) and bool(_HEADING.match(line))


def _split_by_headings(doc: str, page: int | None, text: str, current: str) -> tuple[list[Segment], str]:
    segs, buf = [], []
    for line in text.splitlines():
        if _is_heading(line):
            if "".join(buf).strip():
                segs.append(Segment(doc, page, current, "\n".join(buf).strip()))
            buf = []
            current = line.strip().lstrip("#").strip()
        else:
            buf.append(line)
    if "".join(buf).strip():
        segs.append(Segment(doc, page, current, "\n".join(buf).strip()))
    return segs, current


def extract(path: Path) -> tuple[list[Segment], int | None]:
    ext, name = path.suffix.lower(), path.name
    segs: list[Segment] = []
    if ext == ".pdf":
        from pypdf import PdfReader
        reader = PdfReader(str(path))
        section = "Introduction"
        for i, page in enumerate(reader.pages, start=1):
            s, section = _split_by_headings(name, i, page.extract_text() or "", section)
            segs += s
        return segs, len(reader.pages)
    if ext == ".pptx":
        from pptx import Presentation
        prs = Presentation(str(path))
        for i, slide in enumerate(prs.slides, start=1):
            title = (slide.shapes.title.text if slide.shapes.title is not None else f"Slide {i}")
            body = "\n".join(sh.text_frame.text for sh in slide.shapes if sh.has_text_frame)
            if body.strip():
                segs.append(Segment(name, i, title, body))
        return segs, len(prs.slides)
    if ext == ".docx":
        import docx
        d = docx.Document(str(path))
        section, buf = "Introduction", []
        for p in d.paragraphs:
            if p.style is not None and p.style.name.lower().startswith("heading"):
                if "".join(buf).strip():
                    segs.append(Segment(name, None, section, "\n".join(buf)))
                buf, section = [], p.text.strip() or section
            elif p.text.strip():
                buf.append(p.text)
        if "".join(buf).strip():
            segs.append(Segment(name, None, section, "\n".join(buf)))
        return segs, None
    if ext in {".txt", ".md"}:
        s, _ = _split_by_headings(name, None, path.read_text(errors="ignore"), "Introduction")
        return s, None
    raise ValueError(f"unsupported file type: {ext}")


def chunk_segments(segments: list[Segment], start_index: int = 1) -> list[dict]:
    s = get_settings()
    splitter = RecursiveCharacterTextSplitter(chunk_size=s.chunk_size, chunk_overlap=s.chunk_overlap)
    out, n = [], start_index
    for seg in segments:
        for piece in splitter.split_text(seg.text):
            if len(piece.strip()) < 25:
                continue
            out.append({"sid": f"S{n}", "doc": seg.doc, "page": seg.page, "section": seg.section, "text": piece.strip()})
            n += 1
    return out
