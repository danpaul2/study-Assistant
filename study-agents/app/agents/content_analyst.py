"""Agent 1 - Content Analyst: turns retrieved passages into cited, structured study notes."""
from __future__ import annotations

import json

from crewai import Agent, Crew, Process, Task

from app.agents.crew_utils import run_json
from app.rag.retrieval import render

NOTES_SCHEMA = """{
  "title": "string",
  "sections": [
    {"heading": "string", "summary": "2-3 sentences",
     "key_points": [{"text": "string", "citations": ["S1"]}],
     "definitions": [{"term": "string", "definition": "string", "citations": ["S1"]}]}
  ],
  "unsupported_topics": ["topics a student would expect but the passages do not cover"]
}"""


def make_agent(llm) -> Agent:
    return Agent(
        role="Content Analyst",
        goal="Produce accurate, well-structured study notes that are fully grounded in the supplied course passages.",
        backstory=("You are a meticulous teaching assistant. You never use outside knowledge: every sentence you write "
                   "is traceable to a passage ID. When the material does not cover something you say so instead of guessing."),
        llm=llm, allow_delegation=False, verbose=False, max_iter=3)


def notes_task(agent: Agent, passages: list[dict], extra: str = "") -> Task:
    return Task(
        description=(
            "TASK: NOTES\n"
            "Write structured study notes using ONLY the passages below.\n"
            "Rules:\n"
            "- Cover the important concepts, definitions and explanations (4-8 sections).\n"
            "- Every key point and definition MUST list the passage IDs that support it in \"citations\" (e.g. [\"S3\"]).\n"
            "- Cite only IDs that appear below. Never invent IDs. Never add facts that are not in the passages.\n"
            "- If two passages disagree, do not pick a side silently: write the point using the passage you cite and "
            "mention the disagreement in the summary.\n"
            f"- Output ONLY valid JSON matching this schema:\n{NOTES_SCHEMA}\n\n"
            f"PASSAGES:\n{render(passages)}{extra}"),
        expected_output="A single valid JSON object with study notes.",
        agent=agent)


def generate_notes_by_topic(llm, topics: list[dict], passages_by_topic: dict[str, list[dict]]) -> dict:
    """Tutor behaviour: for every study topic, retrieve-and-explain from ITS passages only; one notes section per topic."""
    blocks = []
    for t in topics:
        blocks.append(f"=== TOPIC {t['id']}: {t['title']} (subtopics: {', '.join(t.get('subtopics', [])) or '-'}) ===\n"
                      f"{render(passages_by_topic.get(t['id'], []))}")

    def make(extra: str) -> Crew:
        a = make_agent(llm)
        t = Task(
            description=(
                "TASK: NOTES\n"
                "You are acting as the Tutor. Write a study summary for EACH topic below using ONLY the passages listed under that topic.\n"
                "Rules:\n- Exactly one section per topic; \"heading\" = the topic title; \"topic_id\" = the topic id (e.g. \"t1\").\n"
                "- Explain clearly for a student: a short summary, key points and definitions.\n"
                "- Every key point and definition MUST list supporting passage IDs in \"citations\". Cite only IDs shown below.\n"
                "- If the passages do not cover a subtopic, do NOT explain it from memory: list it in \"unsupported_topics\".\n"
                "- If passages disagree, say so in the summary and cite both.\n"
                f"- Output ONLY valid JSON matching this schema (sections also carry \"topic_id\"):\n{NOTES_SCHEMA}\n\n"
                + "\n\n".join(blocks) + extra),
            expected_output="A single valid JSON object with topic-wise study notes.", agent=a)
        return Crew(agents=[a], tasks=[t], process=Process.sequential, verbose=False)
    return run_json(make)


def facts_task(agent: Agent, notes: dict, passages: list[dict], n: int) -> Task:
    return Task(
        description=(
            "TASK: FACTS\n"
            f"From the notes and passages below, select the {n + 4} most testable facts (definitions, mechanisms, "
            "numbers, comparisons) that a teacher would examine. Mix easy, medium and hard.\n"
            "Output ONLY JSON: {\"facts\": [{\"fact\": \"string\", \"citations\": [\"S1\"], \"difficulty\": \"easy|medium|hard\"}]}\n\n"
            f"NOTES:\n{json.dumps(notes)[:6000]}\n\nPASSAGES:\n{render(passages)}"),
        expected_output="A JSON object listing testable facts with passage IDs.",
        agent=agent)


def generate_notes(llm, passages: list[dict]) -> dict:
    def make(extra: str) -> Crew:
        a = make_agent(llm)
        return Crew(agents=[a], tasks=[notes_task(a, passages, extra)], process=Process.sequential, verbose=False)
    return run_json(make)


def revise_notes(llm, items: list[dict], notes: dict, feedback: dict[str, str], evidence: dict[str, list[dict]]) -> dict:
    """Fix flagged note items. Returns {"fixes": [{"id","text"|"definition","citations"}], "remove": [ids]}."""
    def make(extra: str) -> Crew:
        a = make_agent(llm)
        blocks = [f"### {it['id']}\nCURRENT: {json.dumps(it)}\nREVIEWER FINDINGS: {feedback.get(it['id'], '')}\n"
                  f"FRESH EVIDENCE:\n{render(evidence.get(it['id'], []))}" for it in items]
        t = Task(
            description=("TASK: REVISE_NOTES\nFix each flagged note so it is fully supported by its fresh evidence (correct "
                         "text + correct passage IDs), or put its id in \"remove\" if the evidence does not support it.\n"
                         "Output ONLY JSON: {\"fixes\": [{\"id\": \"n1.2\", \"text\": \"...\" (for definitions: \"definition\": \"...\"), "
                         "\"citations\": [\"S1\"]}], \"remove\": [\"n2.1\"]}\n\n" + "\n\n".join(blocks) + extra),
            expected_output="JSON with fixes and removals.", agent=a)
        return Crew(agents=[a], tasks=[t], process=Process.sequential, verbose=False)
    return run_json(make)


def apply_teacher_feedback(llm, notes: dict, comments: str, evidence: list[dict]) -> dict:
    def make(extra: str) -> Crew:
        a = make_agent(llm)
        t = Task(
            description=("TASK: TEACHER_NOTES\nA teacher asked for modifications. Update the notes accordingly, using ONLY the "
                         "passages below (cite passage IDs for every point). Keep everything the teacher did not criticise.\n"
                         f"TEACHER COMMENTS: {comments}\n\nCURRENT NOTES: {json.dumps(notes)[:7000]}\n\n"
                         f"PASSAGES:\n{render(evidence)}\n\nOutput ONLY valid JSON matching:\n{NOTES_SCHEMA}{extra}"),
            expected_output="Updated notes JSON.", agent=a)
        return Crew(agents=[a], tasks=[t], process=Process.sequential, verbose=False)
    return run_json(make)
