"""FAISS vector store per job + retrieval helpers returning cited passages."""
from __future__ import annotations

import hashlib
import threading
from pathlib import Path

from langchain_community.vectorstores import FAISS

from app import db
from app.config import get_settings
from app.rag.embeddings import get_embeddings
from app.rag.ingest import SUPPORTED, chunk_segments, extract
from app.util import sha256_bytes

_cache: dict[str, FAISS] = {}
_lock = threading.Lock()


def citation(p: dict) -> str:
    parts = [p["doc"]]
    if p.get("page"):
        parts.append(f"p.{p['page']}")
    if p.get("section"):
        parts.append(f"§ {p['section']}")
    return ", ".join(parts)


def _index_dir(job_id: str) -> Path:
    return get_settings().index_path / job_id


def ingest_job(job_id: str, files: list[Path]) -> list[dict]:
    """Extract -> chunk -> embed -> index all files of a job. Returns per-document metadata."""
    all_chunks: list[dict] = []
    meta: list[dict] = []
    for f in files:
        if f.suffix.lower() not in SUPPORTED:
            raise ValueError(f"{f.name}: unsupported type (supported: {sorted(SUPPORTED)})")
        segs, pages = extract(f)
        chunks = chunk_segments(segs, start_index=len(all_chunks) + 1)
        if not chunks:
            raise ValueError(f"{f.name}: no extractable text (scanned PDF? try OCR first)")
        all_chunks += chunks
        sha = sha256_bytes(f.read_bytes())
        db.add_document(job_id, f.name, sha, pages, len(chunks))
        meta.append({"filename": f.name, "pages": pages, "chunks": len(chunks), "sha256": sha})
    db.add_chunks(job_id, all_chunks)
    vs = FAISS.from_texts(
        [c["text"] for c in all_chunks], get_embeddings(),
        metadatas=[{k: c[k] for k in ("sid", "doc", "page", "section")} for c in all_chunks])
    d = _index_dir(job_id)
    d.mkdir(parents=True, exist_ok=True)
    vs.save_local(str(d))
    with _lock:
        _cache[job_id] = vs
    return meta


def ensure_ingested(job_id: str) -> list[dict]:
    """Idempotent: (re)build the index from stored uploads if chunks/index are missing."""
    docs = [d for d in db.documents(job_id) if d.get("role", "notes") == "notes"]
    if docs and (_index_dir(job_id) / "index.faiss").exists():
        return [{"filename": d["filename"], "pages": d["pages"], "chunks": d["n_chunks"], "sha256": d["sha256"]} for d in docs]
    folder = get_settings().uploads_path / job_id
    files = sorted(p for p in folder.glob("*") if p.is_file())
    if not files:
        raise FileNotFoundError(f"no uploaded files for job {job_id}")
    return ingest_job(job_id, files)


def _load(job_id: str) -> FAISS:
    with _lock:
        if job_id in _cache:
            return _cache[job_id]
    vs = FAISS.load_local(str(_index_dir(job_id)), get_embeddings(), allow_dangerous_deserialization=True)
    with _lock:
        _cache[job_id] = vs
    return vs


def search(job_id: str, query: str, k: int | None = None) -> list[dict]:
    """Top-k passages with cosine similarity score, enriched with full chunk text from the DB."""
    k = k or get_settings().retrieval_k
    vs = _load(job_id)
    chunks = db.chunks_by_sid(job_id)
    out = []
    for doc, dist in vs.similarity_search_with_score(query, k=k):
        sid = doc.metadata["sid"]
        c = chunks[sid]
        out.append({**c, "sid": sid, "score": round(max(0.0, 1.0 - float(dist) / 2.0), 4)})
    return out


def drop_cache(job_id: str) -> None:
    with _lock:
        _cache.pop(job_id, None)


def syllabus_text_of(path: Path) -> str:
    """Raw text of a syllabus file. Headings are kept (a syllabus is mostly headings / list items)."""
    if path.suffix.lower() in (".txt", ".md"):
        return path.read_text(errors="ignore")
    segs, _ = extract(path)
    return "\n".join(f"{s.section}\n{s.text}" for s in segs)


def read_syllabus(job_id: str, max_chars: int = 8000) -> str:
    """Plain text of the optional syllabus (kept OUT of the evidence index: it lists topics, it is not a source of facts)."""
    folder = get_settings().uploads_path / job_id / "syllabus"
    parts = [syllabus_text_of(f) for f in sorted(folder.glob("*")) if f.is_file()] if folder.exists() else []
    return "\n\n".join(parts).strip()[:max_chars]
