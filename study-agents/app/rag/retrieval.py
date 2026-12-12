"""Higher-level retrieval used by the workflow nodes."""
from __future__ import annotations

from app import db
from app.rag import store

SEED_QUERIES = [
    "key concepts and definitions",
    "important explanations and how it works",
    "examples, algorithms and procedures",
    "advantages, disadvantages and comparisons",
    "common problems and solutions",
]


def render(passages: list[dict], max_chars: int = 1400) -> str:
    """Prompt-ready evidence block: [S3] (doc, p.2, § Heading)\\ntext"""
    blocks = []
    for p in passages:
        blocks.append(f"[{p['sid']}] ({store.citation(p)})\n{p['text'][:max_chars]}")
    return "\n\n".join(blocks)


def gather_note_passages(job_id: str, cap: int = 24) -> list[dict]:
    """Broad retrieval for note-writing: seed queries + one query per section heading,
    merged round-robin, de-duplicated and capped. Small corpora are covered entirely."""
    chunks = db.chunks_by_sid(job_id)
    if len(chunks) <= cap:
        picked = [{**c, "score": 1.0} for c in chunks.values()]
    else:
        sections = list(dict.fromkeys((c["doc"], c["section"]) for c in chunks.values()))
        queries = SEED_QUERIES + [s for _, s in sections]
        lists = [store.search(job_id, q, k=3) for q in queries]
        picked, seen = [], set()
        for rank in range(3):
            for lst in lists:
                if rank < len(lst) and lst[rank]["sid"] not in seen:
                    seen.add(lst[rank]["sid"])
                    picked.append(lst[rank])
                    if len(picked) >= cap:
                        break
            if len(picked) >= cap:
                break
    return sorted(picked, key=lambda p: (p["doc"], p["page"] or 0, int(p["sid"][1:])))


def gather_quiz_passages(job_id: str, notes: dict, base: list[dict], cap: int = 20) -> list[dict]:
    """Passages cited by the notes plus nearest neighbours of each note heading."""
    chunks = db.chunks_by_sid(job_id)
    seen: dict[str, dict] = {}
    for sec in notes.get("sections", []):
        for item in sec.get("key_points", []) + sec.get("definitions", []):
            for sid in item.get("citations", []):
                if sid in chunks:
                    seen.setdefault(sid, {**chunks[sid], "score": 1.0})
        for p in store.search(job_id, sec.get("heading", ""), k=2):
            seen.setdefault(p["sid"], p)
    for p in base:
        if len(seen) >= cap:
            break
        seen.setdefault(p["sid"], p)
    return sorted(seen.values(), key=lambda p: (p["doc"], p["page"] or 0, int(p["sid"][1:])))[:cap]


def verification_evidence(job_id: str, item: dict, k: int = 4) -> list[dict]:
    """Evidence for an *independent* check: the item's own citations + fresh retrieval."""
    chunks = db.chunks_by_sid(job_id)
    ev: dict[str, dict] = {}
    for sid in item.get("citations", []):
        if sid in chunks:
            ev[sid] = {**chunks[sid], "score": 1.0}
    query = f"{item.get('question', '')} {item.get('answer', '')}".strip()
    for p in store.search(job_id, query, k=k):
        ev.setdefault(p["sid"], p)
    return list(ev.values())


def topic_evidence(job_id: str, topic: dict, gate: bool, k: int = 4) -> dict:
    """Evidence for one study topic. With a syllabus (gate=True) a topic is 'covered' only if retrieval finds
    passages above TOPIC_MIN_RELEVANCE - otherwise it is reported as a limitation instead of being invented."""
    from app.config import get_settings
    thr = get_settings().topic_min_relevance
    query = f"{topic['title']} {', '.join(topic.get('subtopics', [])[:6])}".strip()
    hits = store.search(job_id, query, k=k)
    best = hits[0]["score"] if hits else 0.0
    covered = (best >= thr) if gate else bool(hits)
    uncovered_sub: list[str] = []
    if gate and covered:
        for sub in topic.get("subtopics", [])[:8]:
            h = store.search(job_id, f"{topic['title']} {sub}", k=1)
            if not h or h[0]["score"] < thr:
                uncovered_sub.append(sub)
    return {"covered": covered, "score": round(best, 3), "passages": hits if covered else [], "uncovered_subtopics": uncovered_sub}
