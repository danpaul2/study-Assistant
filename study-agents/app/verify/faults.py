"""TEST HARNESS ONLY. Optionally plants known-bad items into the *generated* quiz before review
(options.inject_faults) so the verification/escalation paths can be demonstrated deterministically.
The verification pipeline itself is unchanged and treats the planted items like any other."""
from __future__ import annotations

from app.rag import store


def inject(job_id: str, quiz: dict, faults: list[str], chunks: dict[str, dict]) -> dict:
    qs = quiz["questions"]
    if "wrong_answer" in faults:
        for q in qs:
            if q["type"] == "mcq" and len(q["options"]) > 1:
                q["answer"] = next(o for o in q["options"] if o != q["answer"])
                q["injected_fault"] = "wrong_answer"
                break
        else:
            for q in qs:
                if q["type"] == "true_false":
                    q["answer"] = "False" if q["answer"] == "True" else "True"
                    q["injected_fault"] = "wrong_answer"
                    break
    if "unsupported" in faults:
        qs.append({
            "id": "", "type": "short_answer", "difficulty": "easy", "options": [],
            "question": "In which year was the Linux kernel first released, and by whom?",
            "answer": "1991, by Linus Torvalds.",
            "explanation": "Linux was first released in 1991 by Linus Torvalds.",
            "citations": [next(iter(chunks))], "evidence_quote": "Linux was first released in 1991 by Linus Torvalds.",
            "injected_fault": "unsupported"})
    if "contested_fact" in faults:
        hit = store.search(job_id, "necessary conditions for deadlock mutual exclusion hold and wait", k=1)
        if hit:
            qs.append({
                "id": "", "type": "mcq", "difficulty": "medium",
                "question": "How many conditions must hold simultaneously for a deadlock to be possible?",
                "options": ["Two", "Three", "Four", "Five"], "answer": "Four",
                "explanation": "Mutual exclusion, hold and wait, no preemption and circular wait must all hold.",
                "citations": [hit[0]["sid"]], "evidence_quote": "", "injected_fault": "contested_fact"})
    for i, q in enumerate(qs, start=1):
        q["id"] = f"q{i}"
    return quiz
