from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict


def _merge(a: dict | None, b: dict | None) -> dict:
    return {**(a or {}), **(b or {})}


class WState(TypedDict, total=False):
    """Shared LangGraph state (checkpointed to SQLite after every node)."""
    job_id: str
    options: dict
    doc_meta: list                       # document metadata
    passages: Annotated[dict, _merge]    # sid -> retrieved passage
    topics: list                         # Planning Agent: syllabus/notes topics + coverage
    limitations: list                    # stated limitations (missing evidence) shown in the package
    coverage_gaps: list                  # uncovered topics -> human review
    gaps_acknowledged: bool
    plan: dict                           # personalised study plan
    notes: dict                          # generated content
    quiz: dict
    content_version: int
    specialist: dict                     # item_id -> A2A specialist review
    specialist_error: str | None
    findings: list                       # items needing revision [{item_id, reasons}]
    conflicts: list                      # unresolved conflicts -> human escalation
    agent_feedback: Annotated[list, operator.add]
    revision_history: Annotated[list, operator.add]
    revision_count: int                  # automatic revision rounds used in this cycle
    teacher_revisions: int               # teacher-requested modification rounds
    review_round: int
    approval: dict                       # latest teacher decision
    status: str
