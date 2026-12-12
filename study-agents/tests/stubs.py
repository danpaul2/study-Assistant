"""Deterministic stand-in for the LLM crews (used ONLY in unit tests; the app itself always calls real crews)."""
import json
import re

PASSAGE = re.compile(r"^\[(S\d+)\] \([^\n]*\)$\n(.*?)(?=^\[S\d+\] \(|\Z)", re.M | re.S)


def passages(text: str) -> dict:
    return {sid: body.strip() for sid, body in PASSAGE.findall(text)}


def first_sentence(t: str) -> str:
    return re.split(r"(?<=[.])\s", t.strip().replace("\n", " "))[0]


def stub_kickoff(crew):
    desc = crew.tasks[-1].description
    kind = re.match(r"TASK: (\w+)", desc).group(1)
    ps = passages(desc)
    if kind == "TOPICS":
        if "SYLLABUS:\n" in desc:
            block = desc.split("SYLLABUS:\n", 1)[1].split("\n\nSECTIONS FOUND", 1)[0]
            out, cur = [], None
            for line in block.splitlines():
                m = re.match(r"^\d+\.\s+(.+)$", line)
                if m:
                    cur = {"title": m.group(1).strip(), "subtopics": []}
                    out.append(cur)
                elif cur and re.match(r"^\s+-\s+(.+)$", line):
                    cur["subtopics"] += [x.strip() for x in line.strip()[2:].split(",")]
            return json.dumps({"topics": out[:8]})
        else:
            block = desc.split("NOTES:\n", 1)[1]
            titles = [re.sub(r"^\d+\.\s*|\s*\(continued\).*|\s*\([^)]*\)$", "", m.group(1)).strip() for m in re.finditer(r"^- (.+)$", block, re.M)]
        return json.dumps({"topics": [{"title": t, "subtopics": []} for t in dict.fromkeys(titles)][:8]})
    if kind in ("STUDY_PLAN", "TEACHER_PLAN"):
        days = []
        for i, m in enumerate(re.finditer(r"^TOPIC (t\d+): (.+?) \|.*\n  SOURCES: \[(S\d+)\]", desc, re.M), 1):
            days.append({"day": i, "title": f"Study {m.group(2)}", "topic_ids": [m.group(1)], "citations": [m.group(3)],
                         "activities": [{"type": "read", "text": f"Read about {m.group(2)}", "minutes": 25}, {"type": "quiz", "text": "Self-test", "minutes": 10}]})
        return json.dumps({"summary": "stub plan", "days": days})
    if kind == "NOTES":
        secs = [{"heading": f"Topic {i}", "summary": "s", "key_points": [{"text": first_sentence(t), "citations": [sid]}], "definitions": []}
                for i, (sid, t) in enumerate(list(ps.items())[:4], 1)]
        return json.dumps({"title": "Notes", "sections": secs, "unsupported_topics": []})
    if kind == "QUIZ":
        qs = []
        for i, (sid, t) in enumerate(list(ps.items())[:5]):
            s = first_sentence(t)
            words = s.split()
            ans = " ".join(words[:3])
            qs.append({"type": "mcq", "difficulty": ["easy", "medium", "hard"][i % 3], "question": f"Complete: {' '.join(words[3:9])} ...?",
                       "options": [ans, "Alpha", "Beta", "Gamma"], "answer": ans, "explanation": s, "citations": [sid], "evidence_quote": s})
        sid, t = list(ps.items())[0]
        qs.append({"type": "true_false", "difficulty": "easy", "question": first_sentence(t), "answer": "True", "explanation": first_sentence(t), "citations": [sid], "evidence_quote": first_sentence(t)})
        return json.dumps({"questions": qs})
    if kind == "REVIEW_NOTES":
        conflicts = []
        if "exactly three conditions" in desc and "Four conditions" in desc:
            a = next(s for s, t in ps.items() if "exactly three conditions" in t)
            b = next(s for s, t in ps.items() if "Four conditions" in t)
            conflicts = [{"description": "documents disagree on the number of deadlock conditions", "passages": [a, b], "items": []}]
        ids = re.findall(r'"id": "(n[\d.d]+)"', desc)
        return json.dumps({"notes_review": [{"item_id": i, "verdict": "supported", "explanation": "ok"} for i in ids], "source_conflicts": conflicts})
    if kind == "REVIEW_QUIZ":
        out = []
        for m in re.finditer(r"### (q\d+)\nQUESTION ITEM: (\{.*?\})\nEVIDENCE:\n(.*?)(?=\n\n### |\Z)", desc, re.S):
            qid, item, ev = m.group(1), json.loads(m.group(2)), m.group(3).lower()
            ans = [w for w in re.findall(r"[a-z0-9]+", item["answer"].lower()) if len(w) > 3]
            expl = item["explanation"].lower()
            if "conditions must hold" in item["question"] and "exactly three conditions" in ev:
                v = "contradiction"
            elif not ans or sum(w in ev for w in ans) / len(ans) < 0.5:
                v = "unsupported"
            elif item["type"] == "mcq" and not all(w in expl for w in ans):
                v = "incorrect_answer"
            else:
                v = "supported"
            out.append({"item_id": qid, "verdict": v, "explanation": f"stub:{v}", "corrected_answer": None})
        return json.dumps({"quiz_review": out})
    if kind == "ADJUDICATE":
        ids = re.findall(r"c\d+", desc) or ["c1"]
        return json.dumps({"resolutions": [{"conflict_id": c, "resolved": False, "final_verdict": "source_conflict", "reasoning": "sources contradict; teacher must decide"} for c in sorted(set(re.findall(r"### (c\d+)", " ".join(t.description for t in crew.tasks)) or ids))]})
    if kind == "REVISE_QUIZ":
        blocks = re.split(r"^### ", desc, flags=re.M)[1:]
        qs = []
        for b in blocks:
            ev = passages(b)
            sid, t = next(iter(ev.items()))
            s = first_sentence(t)
            qs.append({"type": "short_answer", "difficulty": "medium", "question": f"Explain: {' '.join(s.split()[:6])}", "answer": s, "explanation": s, "citations": [sid], "evidence_quote": s})
        return json.dumps({"questions": qs})
    if kind in ("TEACHER_NOTES", "TEACHER_QUIZ"):
        return "{}"
    raise AssertionError(f"unhandled stub task {kind}")
