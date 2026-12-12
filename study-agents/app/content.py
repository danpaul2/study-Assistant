"""Normalisation of LLM output into strict schemas + deterministic id assignment + rendering."""
from __future__ import annotations

from app.rag.store import citation

DIFFS = {"easy", "medium", "hard"}
TYPES = {"mcq", "true_false", "short_answer"}


def _cites(x) -> list[str]:
    if isinstance(x, str):
        x = [x]
    return [str(c).strip().strip("[]") for c in (x or []) if str(c).strip()]


def normalize_notes(raw: dict) -> dict:
    sections = []
    for i, s in enumerate(raw.get("sections", []) or [], start=1):
        pts = [{"id": f"n{i}.{j}", "text": str(p.get("text", "")).strip(), "citations": _cites(p.get("citations"))}
               for j, p in enumerate(s.get("key_points", []) or [], start=1) if isinstance(p, dict) and p.get("text")]
        defs = [{"id": f"n{i}.d{j}", "term": str(d.get("term", "")).strip(),
                 "definition": str(d.get("definition", "")).strip(), "citations": _cites(d.get("citations"))}
                for j, d in enumerate(s.get("definitions", []) or [], start=1) if isinstance(d, dict) and d.get("term")]
        if pts or defs:
            sections.append({"id": f"n{i}", "topic_id": str(s.get("topic_id") or "").strip(),
                             "heading": str(s.get("heading", f"Section {i}")).strip(),
                             "summary": str(s.get("summary", "")).strip(), "key_points": pts, "definitions": defs})
    return {"title": str(raw.get("title", "Study Notes")).strip() or "Study Notes",
            "sections": sections, "unsupported_topics": [str(u) for u in raw.get("unsupported_topics", []) or []]}


def normalize_quiz(raw: dict) -> dict:
    qs = raw.get("questions", raw if isinstance(raw, list) else []) or []
    out = []
    for i, q in enumerate(qs, start=1):
        if not isinstance(q, dict) or not q.get("question"):
            continue
        t = str(q.get("type", "short_answer")).lower().replace("/", "_").replace("-", "_")
        t = {"multiple_choice": "mcq", "truefalse": "true_false", "tf": "true_false", "short": "short_answer"}.get(t, t)
        if t not in TYPES:
            t = "short_answer"
        opts = [str(o).strip() for o in (q.get("options") or [])]
        ans = str(q.get("answer", "")).strip()
        if t == "true_false":
            opts = ["True", "False"]
            ans = "True" if ans.lower().startswith("t") else "False"
        if t != "mcq" and t != "true_false":
            opts = []
        diff = str(q.get("difficulty", "medium")).lower()
        out.append({
            "id": f"q{i}", "type": t, "difficulty": diff if diff in DIFFS else "medium", "topic_id": str(q.get("topic_id") or "").strip(),
            "question": str(q["question"]).strip(), "options": opts, "answer": ans,
            "explanation": str(q.get("explanation", "")).strip(), "citations": _cites(q.get("citations")),
            "evidence_quote": str(q.get("evidence_quote", "")).strip(),
            **({"injected_fault": q["injected_fault"]} if q.get("injected_fault") else {}),
        })
    return {"questions": out}


def reindex_quiz(quiz: dict) -> dict:
    for i, q in enumerate(quiz["questions"], start=1):
        q["id"] = f"q{i}"
    return quiz


def drop_items(notes: dict, quiz: dict, item_ids: set[str]) -> tuple[dict, dict]:
    import copy
    notes, quiz = copy.deepcopy(notes), copy.deepcopy(quiz)
    for s in notes["sections"]:
        s["key_points"] = [p for p in s["key_points"] if p["id"] not in item_ids]
        s["definitions"] = [d for d in s["definitions"] if d["id"] not in item_ids]
    notes["sections"] = [s for s in notes["sections"] if s["key_points"] or s["definitions"]]
    quiz["questions"] = [q for q in quiz["questions"] if q["id"] not in item_ids]
    return notes, quiz


def render_citations(ids: list[str], chunks: dict[str, dict]) -> list[str]:
    return [f"[{sid}] {citation(chunks[sid])}" for sid in ids if sid in chunks]


def render_final(notes: dict, quiz: dict, chunks: dict[str, dict], plan: dict | None = None) -> dict:
    """Self-contained payload for e-mail / storage: citations resolved to doc + page/section."""
    import copy
    n, qz, pl = copy.deepcopy(notes), copy.deepcopy(quiz), copy.deepcopy(plan or {})
    for d in pl.get("days", []):
        d["sources"] = render_citations(d.get("citations", []), chunks)
    for t in pl.get("topics", []):
        t["sources"] = render_citations(t.get("passages", []), chunks)
    for s in n["sections"]:
        for item in s["key_points"] + s["definitions"]:
            item["sources"] = render_citations(item["citations"], chunks)
    for q in qz["questions"]:
        q["sources"] = render_citations(q["citations"], chunks)
        q.pop("injected_fault", None)
    return {"notes": n, "quiz": qz, "plan": pl}


def apply_note_fixes(notes: dict, result: dict) -> dict:
    import copy
    notes = copy.deepcopy(notes)
    remove = set(result.get("remove", []) or [])
    fixes = {f.get("id"): f for f in result.get("fixes", []) or [] if isinstance(f, dict)}
    for s in notes["sections"]:
        for p in s["key_points"]:
            f = fixes.get(p["id"])
            if f and f.get("text"):
                p["text"], p["citations"] = str(f["text"]).strip(), _cites(f.get("citations"))
        for d in s["definitions"]:
            f = fixes.get(d["id"])
            if f and (f.get("definition") or f.get("text")):
                d["definition"] = str(f.get("definition") or f.get("text")).strip()
                d["citations"] = _cites(f.get("citations"))
    notes, _ = drop_items(notes, {"questions": []}, remove)
    return notes


# ------------------------------------------------------------------ topics + study plan
DEFAULT_LEARNER = {"level": "intermediate", "days": 7, "minutes_per_day": 60, "goal": "", "weak_topics": ""}
ACT_TYPES = {"read", "practice", "quiz", "review"}


def learner_profile(options: dict) -> dict:
    p = {**DEFAULT_LEARNER, **(options.get("learner") or {})}
    try:
        p["days"] = max(1, min(60, int(p["days"])))
        p["minutes_per_day"] = max(10, min(600, int(p["minutes_per_day"])))
    except (TypeError, ValueError):
        p["days"], p["minutes_per_day"] = DEFAULT_LEARNER["days"], DEFAULT_LEARNER["minutes_per_day"]
    return p


def normalize_topics(raw: dict, cap: int = 8) -> list[dict]:
    out, seen = [], set()
    for t in (raw.get("topics", []) if isinstance(raw, dict) else raw) or []:
        title = str(t.get("title", t) if isinstance(t, dict) else t).strip()
        if not title or title.lower() in seen:
            continue
        seen.add(title.lower())
        subs = [str(s).strip() for s in (t.get("subtopics", []) if isinstance(t, dict) else []) if str(s).strip()][:8]
        out.append({"id": f"t{len(out) + 1}", "title": title, "subtopics": subs})
        if len(out) >= cap:
            break
    return out


def normalize_plan(raw: dict, base: dict) -> dict:
    """LLM only supplies days/summary. Learner profile, topic coverage and limitations come from code."""
    days = []
    for i, d in enumerate((raw or {}).get("days", []) or [], start=1):
        if not isinstance(d, dict):
            continue
        acts = []
        for a in d.get("activities", []) or []:
            if not isinstance(a, dict) or not a.get("text"):
                continue
            typ = str(a.get("type", "read")).lower()
            try:
                mins = max(0, int(a.get("minutes", 0)))
            except (TypeError, ValueError):
                mins = 0
            acts.append({"type": typ if typ in ACT_TYPES else "read", "text": str(a["text"]).strip(), "minutes": mins})
        if not acts:
            continue
        try:
            dayno = int(d.get("day", i))
        except (TypeError, ValueError):
            dayno = i
        days.append({"id": f"p{len(days) + 1}", "day": dayno, "title": str(d.get("title", f"Day {dayno}")).strip(),
                     "topic_ids": [str(t).strip() for t in (d.get("topic_ids") or []) if str(t).strip()],
                     "activities": acts, "minutes": sum(a["minutes"] for a in acts), "citations": _cites(d.get("citations"))})
    return {"learner": base.get("learner", {}), "topics": base.get("topics", []), "limitations": base.get("limitations", []),
            "summary": str((raw or {}).get("summary", "")).strip(), "days": days}


def plan_base(plan: dict) -> dict:
    return {k: plan.get(k, v) for k, v in (("learner", {}), ("topics", []), ("limitations", []))}


def drop_plan_days(plan: dict, ids: set[str]) -> dict:
    import copy
    plan = copy.deepcopy(plan or {})
    if plan.get("days"):
        plan["days"] = [d for d in plan["days"] if d["id"] not in ids]
    return plan
