"""Deterministic grounding checks (no LLM): citation ids, quote-in-source, MCQ sanity, retrieval support.
These run in addition to the Accuracy Reviewer agent so hallucinated citations cannot slip through."""
from __future__ import annotations

from app.config import get_settings
from app.rag import store
from app.util import tokens


def quote_coverage(quote: str, texts: list[str]) -> float:
    qt = tokens(quote)
    if not qt:
        return 0.0
    hay = set()
    for t in texts:
        hay |= set(tokens(t))
    return sum(1 for w in qt if w in hay) / len(qt)


def _f(item_id, code, detail, severity="error", verdict="unsupported"):
    return {"item_id": item_id, "source": "programmatic", "verdict": verdict, "severity": severity,
            "detail": f"[{code}] {detail}", "code": code}


def check_notes(notes: dict, chunks: dict[str, dict]) -> list[dict]:
    out = []
    for s in notes["sections"]:
        for item in s["key_points"] + s["definitions"]:
            cites = item["citations"]
            if not cites:
                out.append(_f(item["id"], "missing_citation", "note has no source citation"))
            for c in cites:
                if c not in chunks:
                    out.append(_f(item["id"], "invalid_citation", f"cited passage {c} does not exist"))
    return out


def check_quiz(quiz: dict, chunks: dict[str, dict], job_id: str) -> list[dict]:
    st = get_settings()
    out = []
    for q in quiz["questions"]:
        qid, cites = q["id"], q["citations"]
        if not cites:
            out.append(_f(qid, "missing_citation", "question has no source citation"))
        bad = [c for c in cites if c not in chunks]
        for c in bad:
            out.append(_f(qid, "invalid_citation", f"cited passage {c} does not exist"))
        good = [chunks[c]["text"] for c in cites if c in chunks]
        if good:
            if not q["evidence_quote"]:
                out.append(_f(qid, "no_evidence_quote", "no verbatim evidence quote supplied", "warning"))
            else:
                cov = quote_coverage(q["evidence_quote"], good)
                if cov < 0.75:
                    out.append(_f(qid, "quote_not_in_source",
                                  f"evidence quote not found in cited passages (coverage {cov:.2f})"))
        if q["type"] == "mcq" and q["answer"] not in q["options"]:
            if not any(q["answer"].strip().lower() == o.strip().lower() for o in q["options"]):
                out.append(_f(qid, "answer_not_in_options", "MCQ answer is not one of the options"))
        top = store.search(job_id, f"{q['question']} {q['answer'] if q['type'] != 'true_false' else ''}", k=3)
        best = top[0]["score"] if top else 0.0
        if best < st.min_relevance:
            out.append(_f(qid, "low_retrieval_support",
                          f"best retrieval similarity {best:.2f} < {st.min_relevance}: no evidence in documents"))
    return out


def check_plan(plan: dict, chunks: dict[str, dict]) -> list[dict]:
    """The study plan may only schedule covered topics and must cite real passages for its reading."""
    out = []
    covered = {t["id"] for t in plan.get("topics", []) if t.get("covered")}
    learner = plan.get("learner", {})
    if not plan.get("days"):
        return [_f("p0", "empty_plan", "the study plan has no days")]
    for d in plan["days"]:
        pid = d["id"]
        if not d["topic_ids"]:
            out.append(_f(pid, "no_topic", "plan day is not linked to any topic"))
        for t in d["topic_ids"]:
            if t not in covered:
                out.append(_f(pid, "uncovered_topic", f"plan day schedules topic {t}, which is unknown or not covered by the notes"))
        reads = any(a["type"] == "read" for a in d["activities"])
        if reads and not d["citations"]:
            out.append(_f(pid, "missing_citation", "reading activity has no source citation"))
        for c in d["citations"]:
            if c not in chunks:
                out.append(_f(pid, "invalid_citation", f"cited passage {c} does not exist"))
        limit = learner.get("minutes_per_day")
        if limit and d["minutes"] > limit * 1.15:
            out.append(_f(pid, "over_time", f"{d['minutes']} min exceeds the {limit} min/day budget", "warning", "ambiguous"))
    if learner.get("days") and len(plan["days"]) > learner["days"]:
        out.append(_f("p1", "too_many_days", f"plan has {len(plan['days'])} days but only {learner['days']} are available", "warning", "ambiguous"))
    return out
