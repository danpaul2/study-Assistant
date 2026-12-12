from pathlib import Path

from app import db
from app.rag import retrieval, store
from app.verify import checks
from app.util import extract_json

SAMPLES = Path(__file__).resolve().parent.parent / "sample_materials"


def _job():
    db.init_db()
    jid = db.create_job("t", {})
    store.ingest_job(jid, [SAMPLES / "os_lecture_notes.pdf", SAMPLES / "os_supplement.md"])
    return jid


def test_pdf_pages_and_sections_preserved():
    jid = _job()
    ch = db.chunks_by_sid(jid)
    pdf = [c for c in ch.values() if c["doc"].endswith(".pdf")]
    assert {c["page"] for c in pdf} == {1, 2, 3}
    md = [c for c in ch.values() if c["doc"].endswith(".md")]
    assert all(c["page"] is None and c["section"] for c in md)
    assert any("Deadlocks" in c["section"] and c["page"] == 3 for c in pdf)


def test_retrieval_finds_right_passage_with_citation():
    jid = _job()
    hits = store.search(jid, "What is the convoy effect in FCFS scheduling?", k=3)
    assert "convoy" in hits[0]["text"].lower()
    assert store.citation(hits[0]).startswith("os_lecture_notes.pdf, p.1")
    assert hits[0]["score"] > 0.12


def test_unsupported_question_has_low_support_and_is_flagged():
    jid = _job()
    chunks = db.chunks_by_sid(jid)
    quiz = {"questions": [{"id": "q1", "type": "short_answer", "question": "In which year was the Linux kernel first released?",
                           "answer": "1991", "options": [], "explanation": "", "citations": ["S999"], "evidence_quote": "Linux 1991"}]}
    codes = {f["code"] for f in checks.check_quiz(quiz, chunks, jid)}
    assert "invalid_citation" in codes and "low_retrieval_support" in codes


def test_grounded_question_passes_programmatic_checks():
    jid = _job()
    chunks = db.chunks_by_sid(jid)
    sid = next(s for s, c in chunks.items() if "convoy" in c["text"])
    quiz = {"questions": [{"id": "q1", "type": "short_answer", "question": "What is the convoy effect in FCFS?",
                           "answer": "short processes wait behind one long process", "options": [], "explanation": "",
                           "citations": [sid], "evidence_quote": "short processes wait behind one long process"}]}
    assert [f for f in checks.check_quiz(quiz, chunks, jid) if f["severity"] == "error"] == []


def test_extract_json_handles_fences_and_chatter():
    assert extract_json('Sure!\n```json\n{"a": [1, 2, {"b": "}"}]}\n```') == {"a": [1, 2, {"b": "}"}]}
