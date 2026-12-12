"""Agent 3 - Accuracy Reviewer: verifies notes/questions/answers/explanations against source passages,
detects unsupported claims, wrong answers and contradictions, and (with the other two agents)
tries to resolve disagreements before escalating to the teacher."""
from __future__ import annotations

import json

from crewai import Agent, Crew, Process, Task

from app.agents import content_analyst, quiz_creator
from app.agents.crew_utils import run_json
from app.rag.retrieval import render


def make_agent(llm) -> Agent:
    return Agent(
        role="Accuracy Reviewer",
        goal="Reject anything that the source passages do not clearly support; catch wrong answers and contradictions.",
        backstory=("You are a strict fact-checker. You judge ONLY against the passages you are given, not against what you "
                   "know. 'True in the real world' is not enough: if the passages do not say it, it is unsupported."),
        llm=llm, allow_delegation=False, verbose=False, max_iter=3)


def review_notes(llm, notes: dict, cited: list[dict], all_passages: list[dict]) -> dict:
    flat = [{"id": it["id"], "text": it.get("text") or f"{it['term']}: {it['definition']}", "citations": it["citations"]}
            for s in notes["sections"] for it in s["key_points"] + s["definitions"]]

    def make(extra: str) -> Crew:
        a = make_agent(llm)
        t = Task(
            description=(
                "TASK: REVIEW_NOTES\n"
                "1) For each note item decide: supported | unsupported | contradiction, using ONLY its cited passages "
                "(and the other passages when checking contradictions).\n"
                "2) Scan ALL passages for statements that CONTRADICT each other (e.g. two documents giving different "
                "numbers/definitions for the same thing). List them under source_conflicts.\n"
                "Output ONLY JSON: {\"notes_review\": [{\"item_id\": \"n1.1\", \"verdict\": \"supported|unsupported|contradiction\", "
                "\"explanation\": \"string\"}], \"source_conflicts\": [{\"description\": \"string\", \"passages\": [\"S1\", \"S9\"], "
                "\"items\": [\"n1.1\"]}]}\n\n"
                f"NOTE ITEMS:\n{json.dumps(flat)}\n\nCITED PASSAGES:\n{render(cited)}\n\n"
                f"ALL PASSAGES (for the contradiction scan):\n{render(all_passages, 600)}{extra}"),
            expected_output="JSON review of the notes.", agent=a)
        return Crew(agents=[a], tasks=[t], process=Process.sequential, verbose=False)
    return run_json(make)


def review_quiz(llm, questions: list[dict], evidence: dict[str, list[dict]]) -> dict:
    def make(extra: str) -> Crew:
        a = make_agent(llm)
        blocks = []
        for q in questions:
            view = {k: v for k, v in q.items() if k not in ("injected_fault",)}
            blocks.append(f"### {q['id']}\nQUESTION ITEM: {json.dumps(view)}\nEVIDENCE:\n{render(evidence[q['id']])}")
        t = Task(
            description=(
                "TASK: REVIEW_QUIZ\n"
                "For each question decide using ONLY its evidence passages:\n"
                "- supported: the passages clearly support the question, the stated answer AND the explanation\n"
                "- unsupported: the passages do not contain the information (even if it is true in general)\n"
                "- incorrect_answer: the passages contradict the stated answer (give corrected_answer)\n"
                "- contradiction: the evidence passages contradict each other on this point\n"
                "Output ONLY JSON: {\"quiz_review\": [{\"item_id\": \"q1\", \"verdict\": \"supported|unsupported|incorrect_answer|contradiction\", "
                "\"explanation\": \"string\", \"corrected_answer\": null}]}\n\n" + "\n\n".join(blocks) + extra),
            expected_output="JSON review of the questions.", agent=a)
        return Crew(agents=[a], tasks=[t], process=Process.sequential, verbose=False)
    return run_json(make)


def resolve_conflicts(llm, conflicts: list[dict], evidence: dict[str, list[dict]]) -> dict:
    """Three-agent debate (sequential crew): Quiz Creator defends -> Content Analyst checks the wider evidence
    -> Accuracy Reviewer adjudicates. Anything not clearly resolved is returned as resolved=false."""
    def make(extra: str) -> Crew:
        creator, analyst, reviewer = quiz_creator.make_agent(llm), content_analyst.make_agent(llm), make_agent(llm)
        blocks = []
        for c in conflicts:
            blocks.append(f"### {c['conflict_id']} (kind: {c['kind']})\n{json.dumps(c['detail'])}\n"
                          f"EXPANDED EVIDENCE:\n{render(evidence.get(c['conflict_id'], []))}")
        body = "\n\n".join(blocks)
        defend = Task(
            description=("TASK: DEFEND\nThe items below are in dispute between agents (or two sources disagree). "
                         "As the Quiz Creator, state for each conflict your best evidence-based position, quoting passage IDs. "
                         "If you cannot defend it from the passages, concede.\n\n" + body),
            expected_output="Short evidence-based position per conflict.", agent=creator)
        check = Task(
            description=("TASK: EVIDENCE_CHECK\nAs the Content Analyst, check the expanded evidence for each conflict: is there a "
                         "passage that settles it (newer/more authoritative/context-specific), or do sources genuinely disagree? "
                         "Quote passage IDs."),
            expected_output="Per conflict: what the evidence settles.", agent=analyst, context=[defend])
        adjudicate = Task(
            description=("TASK: ADJUDICATE\nAs the Accuracy Reviewer make the final call per conflict using the arguments above "
                         "and the evidence. Only mark resolved=true if the passages CLEARLY settle it (e.g. the two statements "
                         "are about different contexts, or one passage is explicitly authoritative). If two sources simply "
                         "contradict each other, or you are unsure, resolved=false (a human teacher will decide).\n"
                         "Output ONLY JSON: {\"resolutions\": [{\"conflict_id\": \"c1\", \"resolved\": true|false, "
                         "\"final_verdict\": \"supported|unsupported|incorrect_answer|source_conflict\", \"reasoning\": \"string\"}]}"
                         + extra),
            expected_output="JSON with a resolution per conflict.", agent=reviewer, context=[defend, check])
        return Crew(agents=[creator, analyst, reviewer], tasks=[defend, check, adjudicate],
                    process=Process.sequential, verbose=False)
    return run_json(make)
