"""Planning Agent: identifies study topics from the syllabus (or from the notes' structure when no syllabus is given)
and builds a personalised, source-grounded study plan. It never schedules a topic the notes do not cover."""
from __future__ import annotations

import json

from crewai import Agent, Crew, Process, Task

from app.agents.crew_utils import run_json

PLAN_SCHEMA = """{
  "summary": "2-3 sentences describing the strategy and how it fits the learner",
  "days": [
    {"day": 1, "title": "string", "topic_ids": ["t1"],
     "activities": [{"type": "read|practice|quiz|review", "text": "string", "minutes": 25}],
     "citations": ["S3", "S4"]}
  ]
}"""


def make_agent(llm) -> Agent:
    return Agent(
        role="Planning Agent",
        goal="Turn a syllabus and uploaded notes into a clear list of study topics and a realistic, personalised study plan.",
        backstory=("You are an academic coach. You plan only what the uploaded material can actually support: if a syllabus topic is "
                   "not covered by the notes you say so, you never fill the gap with outside knowledge."),
        llm=llm, allow_delegation=False, verbose=False, max_iter=3)


def identify_topics(llm, syllabus_text: str, outline: list[str], max_topics: int = 8) -> dict:
    outline_txt = "\n".join(f"- {o}" for o in outline)

    def make(extra: str) -> Crew:
        a = make_agent(llm)
        if syllabus_text:
            body = ("Identify the topics that the SYLLABUS requires (at most %d). Use the syllabus wording for titles and list its "
                    "subtopics. Do NOT drop a syllabus topic because the notes seem not to cover it - coverage is checked "
                    "separately.\n\nSYLLABUS:\n%s\n\nSECTIONS FOUND IN THE UPLOADED NOTES (reference only):\n%s"
                    % (max_topics, syllabus_text, outline_txt))
        else:
            body = ("No syllabus was supplied. Group the sections found in the uploaded notes into at most %d coherent study "
                    "topics, each with its subtopics.\n\nSECTIONS FOUND IN THE UPLOADED NOTES:\n%s" % (max_topics, outline_txt))
        t = Task(description=("TASK: TOPICS\n" + body + "\n\nOutput ONLY JSON: "
                              '{"topics": [{"title": "string", "subtopics": ["string"]}]}' + extra),
                 expected_output="JSON list of study topics.", agent=a)
        return Crew(agents=[a], tasks=[t], process=Process.sequential, verbose=False)
    return run_json(make)


def _topic_block(topics: list[dict], labels: dict[str, str]) -> str:
    out = []
    for t in topics:
        src = "; ".join(f"[{s}] {labels.get(s, '')}" for s in t.get("passages", []))
        out.append(f"TOPIC {t['id']}: {t['title']} | subtopics: {', '.join(t.get('subtopics', [])) or '-'}\n  SOURCES: {src}")
    return "\n".join(out)


def make_study_plan(llm, topics: list[dict], notes: dict, learner: dict, labels: dict[str, str],
                    feedback: str = "", prev_plan: dict | None = None) -> dict:
    summaries = "\n".join(f"- {s['heading']}: {s['summary']}" for s in notes.get("sections", []))
    fb = ""
    if feedback:
        prev = json.dumps({"days": (prev_plan or {}).get("days", [])})[:5000]
        fb = f"\n\nFEEDBACK ON THE PREVIOUS PLAN (fix these problems): {feedback}\nPREVIOUS PLAN: {prev}"

    def make(extra: str) -> Crew:
        a = make_agent(llm)
        t = Task(
            description=(
                "TASK: STUDY_PLAN\n"
                f"Create a personalised study plan.\nLEARNER: level={learner['level']}; days available={learner['days']}; "
                f"minutes per day={learner['minutes_per_day']}; goal={learner.get('goal') or 'general mastery'}; "
                f"weak topics={learner.get('weak_topics') or 'none stated'}.\n"
                "Rules:\n- At most the number of days available; each day's activity minutes must not exceed the minutes per day.\n"
                "- Only schedule the topics listed below (they are covered by the notes). Put weak topics earlier / give them more time.\n"
                "- Adapt to the level (beginner: definitions first; advanced: more practice and mixed review). Add spaced review and a "
                "final self-quiz day.\n- Every day with a \"read\" activity MUST list in \"citations\" the passage IDs (from that "
                "topic's SOURCES) to read. Never invent IDs.\n"
                f"- Output ONLY valid JSON:\n{PLAN_SCHEMA}\n\nTOPICS:\n{_topic_block(topics, labels)}\n\n"
                f"NOTES SUMMARY:\n{summaries}{fb}{extra}"),
            expected_output="A single valid JSON object with the study plan.", agent=a)
        return Crew(agents=[a], tasks=[t], process=Process.sequential, verbose=False)
    return run_json(make)


def apply_teacher_feedback(llm, plan: dict, comments: str, learner: dict, topics: list[dict], labels: dict[str, str]) -> dict:
    def make(extra: str) -> Crew:
        a = make_agent(llm)
        t = Task(
            description=(
                "TASK: TEACHER_PLAN\nA teacher requested modifications to the learning package. If the comments concern the study "
                "plan (days, order, time, emphasis) update the plan; otherwise return the plan unchanged. Keep the same rules: "
                f"only covered topics, cite source IDs for reading, at most {learner['days']} days, at most "
                f"{learner['minutes_per_day']} minutes per day.\nTEACHER COMMENTS: {comments}\n\n"
                f"CURRENT PLAN: {json.dumps({'days': plan.get('days', [])})[:6000]}\n\nTOPICS:\n{_topic_block(topics, labels)}\n\n"
                f"Output ONLY valid JSON:\n{PLAN_SCHEMA}{extra}"),
            expected_output="Updated plan JSON.", agent=a)
        return Crew(agents=[a], tasks=[t], process=Process.sequential, verbose=False)
    return run_json(make)
