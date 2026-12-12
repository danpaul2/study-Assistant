"""Agent 2 - Quiz Creator: MCQ / true-false / short-answer questions grounded in retrieved passages.
In the generation crew it collaborates with the Content Analyst: the analyst's 'testable facts'
task output is passed to the creator as task context."""
from __future__ import annotations

import json

from crewai import Agent, Crew, Process, Task

from app.agents import content_analyst
from app.agents.crew_utils import run_json
from app.rag.retrieval import render

QUIZ_SCHEMA = """{"questions": [
  {"type": "mcq", "difficulty": "easy|medium|hard", "question": "string",
   "options": ["A text", "B text", "C text", "D text"], "answer": "must equal one option exactly",
   "explanation": "why the answer is right, referring to the source", "citations": ["S3"],
   "evidence_quote": "short VERBATIM sentence (<=200 chars) copied from a cited passage"},
  {"type": "true_false", "difficulty": "...", "question": "statement", "answer": "True|False", "explanation": "...", "citations": ["S1"], "evidence_quote": "..."},
  {"type": "short_answer", "difficulty": "...", "question": "string", "answer": "model answer, 1-2 sentences", "explanation": "...", "citations": ["S2"], "evidence_quote": "..."}
]}"""

RULES = ("- Every question MUST be answerable from the passages. Cite the passage IDs and copy one short verbatim "
         "evidence_quote from a cited passage.\n"
         "- Never use outside knowledge; never invent passage IDs.\n"
         "- MCQ: exactly 4 options, exactly one correct, plausible distractors.\n"
         "- If the passages do not support a topic, do not write a question about it.\n")


def make_agent(llm) -> Agent:
    return Agent(
        role="Quiz Creator",
        goal="Write fair, unambiguous quiz questions with correct answers and explanations, each grounded in source passages.",
        backstory=("You are an experienced examiner. You write questions only about facts that the course material states, "
                   "and you always quote the supporting sentence so a reviewer can check you."),
        llm=llm, allow_delegation=False, verbose=False, max_iter=3)


def generate_quiz(llm, notes: dict, passages: list[dict], n_mcq: int, n_tf: int, n_short: int, learner_note: str = "") -> dict:
    n = n_mcq + n_tf + n_short

    def make(extra: str) -> Crew:
        analyst, creator = content_analyst.make_agent(llm), make_agent(llm)
        facts = content_analyst.facts_task(analyst, notes, passages, n)
        quiz = Task(
            description=(
                "TASK: QUIZ\n"
                f"Using the testable facts (from your colleague, the Content Analyst) and the passages, write exactly "
                f"{n_mcq} MCQ, {n_tf} true_false and {n_short} short_answer questions with a mix of difficulties.\n"
                f"{RULES}{learner_note}Add a \"topic_id\" (e.g. \"t1\", taken from the notes sections) to every question.\n"
                f"Output ONLY valid JSON matching:\n{QUIZ_SCHEMA}\n\nPASSAGES:\n{render(passages)}{extra}"),
            expected_output="A single valid JSON object with the quiz.", agent=creator, context=[facts])
        return Crew(agents=[analyst, creator], tasks=[facts, quiz], process=Process.sequential, verbose=False)
    return run_json(make)


def revise_items(llm, items: list[dict], feedback: dict[str, str], evidence: dict[str, list[dict]],
                 extra_instruction: str = "") -> dict:
    """items: flagged question dicts. feedback: item_id -> reviewer findings. evidence: item_id -> fresh passages."""
    def make(extra: str) -> Crew:
        creator = make_agent(llm)
        blocks = []
        for it in items:
            blocks.append(f"### {it['id']}\nCURRENT QUESTION: {json.dumps({k: v for k, v in it.items() if k != 'injected_fault'})}\n"
                          f"REVIEWER FINDINGS: {feedback.get(it['id'], '')}\n"
                          f"FRESH EVIDENCE:\n{render(evidence.get(it['id'], []))}")
        t = Task(
            description=(
                "TASK: REVISE_QUIZ\n"
                "The Accuracy Reviewer flagged the questions below. For EACH one either fix it so that it is fully "
                "supported by the fresh evidence, or REPLACE it by a new question about a fact that the evidence does "
                "support. Never keep an unsupported claim, never invent evidence.\n"
                f"{RULES}{extra_instruction}\nOutput ONLY JSON: {{\"questions\": [...]}} with exactly {len(items)} "
                f"question(s), in the same order, same schema as:\n{QUIZ_SCHEMA}\n\n" + "\n\n".join(blocks) + extra),
            expected_output="JSON object with the revised questions.", agent=creator)
        return Crew(agents=[creator], tasks=[t], process=Process.sequential, verbose=False)
    return run_json(make)


def apply_teacher_feedback(llm, quiz: dict, comments: str, evidence: list[dict], notes: dict) -> dict:
    def make(extra: str) -> Crew:
        c = make_agent(llm)
        clean = {"questions": [{k: v for k, v in q.items() if k != "injected_fault"} for q in quiz["questions"]]}
        t = Task(
            description=("TASK: TEACHER_QUIZ\nA teacher asked for modifications. Update the quiz accordingly (change, add or "
                         f"remove questions) using ONLY the passages. Keep unaffected questions as they are.\n{RULES}"
                         f"TEACHER COMMENTS: {comments}\n\nUPDATED NOTES (for consistency): {json.dumps(notes)[:3000]}\n\n"
                         f"CURRENT QUIZ: {json.dumps(clean)[:7000]}\n\nPASSAGES:\n{render(evidence)}\n\n"
                         f"Output ONLY valid JSON matching:\n{QUIZ_SCHEMA}{extra}"),
            expected_output="Updated quiz JSON.", agent=c)
        return Crew(agents=[c], tasks=[t], process=Process.sequential, verbose=False)
    return run_json(make)
