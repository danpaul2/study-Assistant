from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from app.workflow import nodes as N
from app.workflow.state import WState


def build_graph(checkpointer=None):
    g = StateGraph(WState)
    for name, fn in [("ingest_retrieve", N.ingest_retrieve), ("plan_topics", N.plan_topics), ("analyze", N.analyze),
                     ("study_plan", N.study_plan), ("generate_quiz", N.generate_quiz),
                     ("specialist", N.specialist), ("review", N.review), ("revise", N.revise),
                     ("human_approval", N.human_approval), ("human_escalation", N.human_escalation),
                     ("modify", N.modify), ("finalize", N.finalize), ("reject_end", N.reject_end)]:
        g.add_node(name, fn)
    g.add_edge(START, "ingest_retrieve")
    g.add_edge("ingest_retrieve", "plan_topics")      # Planning Agent: topics + coverage check
    g.add_edge("plan_topics", "analyze")              # Tutor: topic-wise cited summaries
    g.add_edge("analyze", "study_plan")               # Planning Agent: personalised study plan
    g.add_edge("study_plan", "generate_quiz")
    g.add_edge("generate_quiz", "specialist")
    g.add_edge("specialist", "review")
    # verified -> approval | unsupported -> revision | unresolved conflicts / limit reached -> escalation
    g.add_conditional_edges("review", N.route_after_review,
                            {"human_approval": "human_approval", "revise": "revise", "human_escalation": "human_escalation"})
    g.add_edge("revise", "specialist")           # bounded loop (revision_count < max_revisions)
    # teacher decision: approved -> finalize | rejected -> end | modifications -> modify -> re-verify
    for gate in ("human_approval", "human_escalation"):
        g.add_conditional_edges(gate, N.route_after_human,
                                {"finalize": "finalize", "reject_end": "reject_end", "modify": "modify"})
    g.add_conditional_edges("modify", N.route_after_modify, {"specialist": "specialist", "__end__": END})
    g.add_edge("finalize", END)
    g.add_edge("reject_end", END)
    return g.compile(checkpointer=checkpointer)
