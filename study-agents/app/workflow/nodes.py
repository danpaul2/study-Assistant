"""LangGraph nodes. Each node does one job and returns a partial state update."""
from __future__ import annotations

import json
import logging
import time

from langgraph.types import interrupt

from app import content as C
from app import db, delivery
from app.agents import accuracy_reviewer, content_analyst, planning_agent, quiz_creator
from app.agents.crew_utils import build_llm
from app.config import get_settings
from app.rag import retrieval, store
from app.verify import checks, faults

log = logging.getLogger("studygen.nodes")
ISSUES = {"unsupported", "incorrect_answer", "contradiction"}
SPEC_MAP = {"correct": "supported", "incorrect": "incorrect_answer", "unsupported": "unsupported", "ambiguous": "ambiguous"}


def _ev(state, node, msg, level="info", data=None):
    log.info("[%s] %s: %s", state["job_id"], node, msg)
    db.log_event(state["job_id"], node, msg, level, data)


def _sid_key(p):  # numeric order of S-ids
    return int(p["sid"][1:])


def _max_revisions(state) -> int:
    return int(state.get("options", {}).get("max_revisions", get_settings().max_revisions))


# ------------------------------------------------------------------ 1. ingestion + retrieval
def ingest_retrieve(state):
    jid = state["job_id"]
    db.set_job_status(jid, "running")
    meta = store.ensure_ingested(jid)
    passages = retrieval.gather_note_passages(jid)
    _ev(state, "ingest_retrieve", f"{len(meta)} document(s) indexed; {len(passages)} passages retrieved for note generation", data=meta)
    return {"doc_meta": meta, "passages": {p["sid"]: p for p in passages}, "revision_count": 0,
            "teacher_revisions": 0, "review_round": 0, "status": "ingested"}


# ------------------------------------------------------------------ 1b. topic planning (Planning Agent)
def _labels(jid: str) -> dict[str, str]:
    return {sid: store.citation(c) for sid, c in db.chunks_by_sid(jid).items()}


def plan_topics(state):
    """Planning Agent identifies topics; retrieval decides which are actually covered by the uploaded notes."""
    jid, llm = state["job_id"], build_llm()
    syllabus = store.read_syllabus(jid)
    chunks = db.chunks_by_sid(jid)
    outline = list(dict.fromkeys(f"{c['section']} ({c['doc']})" for c in chunks.values()))[:40]
    topics = C.normalize_topics(planning_agent.identify_topics(llm, syllabus, outline))
    if not topics:
        raise RuntimeError("Planning Agent identified no topics")
    thr = get_settings().topic_min_relevance
    limitations, gaps, passages = [], [], {}
    for t in topics:
        ev = retrieval.topic_evidence(jid, t, gate=bool(syllabus))
        t.update(covered=ev["covered"], score=ev["score"], passages=[p["sid"] for p in ev["passages"]],
                 uncovered_subtopics=ev["uncovered_subtopics"])
        for p in ev["passages"]:
            passages[p["sid"]] = p
        if not ev["covered"]:
            gaps.append(t["id"])
            limitations.append(f"Syllabus topic \"{t['title']}\" is not covered by the uploaded notes (best retrieval similarity "
                               f"{ev['score']:.2f} < {thr}). No summary, study plan or quiz content was generated for it; "
                               "teacher review is requested.")
        for sub in ev["uncovered_subtopics"]:
            limitations.append(f"Subtopic \"{sub}\" of \"{t['title']}\" is not covered by the uploaded notes and was not explained.")
    covered = [t for t in topics if t["covered"]]
    if not covered:
        raise RuntimeError("none of the syllabus topics is covered by the uploaded notes - check that the right files were uploaded")
    _ev(state, "plan_topics", f"Planning Agent: {len(topics)} topic(s), {len(covered)} covered, {len(gaps)} gap(s)"
        f"{' (syllabus supplied)' if syllabus else ' (derived from notes)'}", level="warning" if gaps else "info",
        data=[{"id": t["id"], "title": t["title"], "covered": t["covered"], "score": t["score"]} for t in topics])
    return {"topics": topics, "limitations": limitations, "coverage_gaps": gaps, "passages": passages}


# ------------------------------------------------------------------ 2. content analysis (Tutor behaviour of the Content Analyst)
def analyze(state):
    llm = build_llm()
    covered = [t for t in state.get("topics", []) if t["covered"]]
    chunks = db.chunks_by_sid(state["job_id"])
    _ev(state, "analyze", f"Tutor (Content Analyst) writing summaries for {len(covered)} topic(s)")
    by_topic = {t["id"]: [chunks[s] for s in t["passages"] if s in chunks] for t in covered}
    notes = C.normalize_notes(content_analyst.generate_notes_by_topic(llm, covered, by_topic))
    for i, sec in enumerate(notes["sections"]):          # make sure every section is tied to a topic
        if sec["topic_id"] not in {t["id"] for t in covered}:
            match = next((t for t in covered if t["title"].lower() == sec["heading"].lower()), None)
            sec["topic_id"] = match["id"] if match else (covered[i]["id"] if i < len(covered) else "")
    if not notes["sections"]:
        raise RuntimeError("Content Analyst returned no usable sections")
    _ev(state, "analyze", f"notes ready: {len(notes['sections'])} topic summaries")
    return {"notes": notes, "status": "notes_generated"}


# ------------------------------------------------------------------ 2b. personalised study plan (Planning Agent)
def study_plan(state):
    jid, llm = state["job_id"], build_llm()
    learner = C.learner_profile(state.get("options", {}))
    covered = [t for t in state["topics"] if t["covered"]]
    raw = planning_agent.make_study_plan(llm, covered, state["notes"], learner, _labels(jid))
    plan = C.normalize_plan(raw, {"learner": learner, "topics": state["topics"], "limitations": state.get("limitations", [])})
    if not plan["days"]:
        raise RuntimeError("Planning Agent returned no usable study plan")
    _ev(state, "study_plan", f"study plan ready: {len(plan['days'])} day(s) for a {learner['level']} learner "
        f"({learner['days']} days x {learner['minutes_per_day']} min)")
    return {"plan": plan}


# ------------------------------------------------------------------ 3. quiz generation (Quiz Creator + Content Analyst)
def generate_quiz(state):
    jid, o, s = state["job_id"], state.get("options", {}), get_settings()
    n_mcq, n_tf, n_short = int(o.get("n_mcq", s.default_num_mcq)), int(o.get("n_tf", s.default_num_tf)), int(o.get("n_short", s.default_num_short))
    base = sorted(state["passages"].values(), key=_sid_key)
    qp = retrieval.gather_quiz_passages(jid, state["notes"], base)
    _ev(state, "generate_quiz", f"Quiz Creator + Content Analyst crew: {n_mcq} MCQ / {n_tf} T-F / {n_short} short; {len(qp)} passages")
    learner = C.learner_profile(o)
    lnote = (f"The learner is {learner['level']}; weak topics: {learner.get('weak_topics') or 'none stated'}. "
             "Choose the difficulty mix accordingly.\n")
    quiz = C.normalize_quiz(quiz_creator.generate_quiz(build_llm(), state["notes"], qp, n_mcq, n_tf, n_short, lnote))
    if not quiz["questions"]:
        raise RuntimeError("Quiz Creator returned no usable questions")
    if o.get("inject_faults"):
        _ev(state, "generate_quiz", f"TEST HARNESS: injecting faults {o['inject_faults']}", level="warning")
        quiz = faults.inject(jid, quiz, o["inject_faults"], db.chunks_by_sid(jid))
    v = db.save_version(jid, state["notes"], quiz, "quiz_creator", f"{len(quiz['questions'])} questions", plan=state.get("plan"))
    return {"quiz": quiz, "content_version": v["version"], "passages": {p["sid"]: p for p in qp}, "status": "quiz_generated"}


# ------------------------------------------------------------------ 4. A2A specialist consultation
def _select_for_specialist(quiz: dict, limit: int) -> list[dict]:
    rank = {"hard": 0, "medium": 1, "easy": 2}
    qs = sorted(quiz["questions"], key=lambda q: (rank.get(q["difficulty"], 1), q["type"] != "mcq"))
    return qs[:limit]


def specialist(state):
    from app import a2a_client
    jid, s = state["job_id"], get_settings()
    quiz = state["quiz"]
    selected = _select_for_specialist(quiz, s.specialist_max_items)
    items = []
    for q in selected:
        ev = retrieval.verification_evidence(jid, q, k=3)
        items.append({"item_id": q["id"], "type": q["type"], "question": q["question"], "options": q["options"],
                      "answer": q["answer"], "explanation": q["explanation"],
                      "evidence": [{"sid": p["sid"], "citation": store.citation(p), "text": p["text"]} for p in ev]})
    _ev(state, "specialist", f"A2A: sending {len(items)} item(s) to specialist at {s.a2a_specialist_url}")
    t0 = time.time()
    try:
        res = a2a_client.send_review_request(items, context_id=jid)
        ms = int((time.time() - t0) * 1000)
        pid = res["served_by"].get("pid")
        db.add_a2a_call(jid, res["agent"]["url"], res["task_id"], {"items": items}, {"reviews": res["reviews"], "served_by": res["served_by"]}, "completed", ms, pid)
        _ev(state, "specialist", f"A2A task {res['task_id'][:8]} completed by specialist pid={pid} in {ms} ms", data=res["served_by"])
        return {"specialist": {r["item_id"]: r for r in res["reviews"]}, "specialist_error": None}
    except Exception as e:  # noqa
        ms = int((time.time() - t0) * 1000)
        db.add_a2a_call(jid, s.a2a_specialist_url, None, {"items": items}, {"error": str(e)}, "failed", ms, None)
        _ev(state, "specialist", f"A2A call FAILED: {e}", level="error")
        return {"specialist": {}, "specialist_error": str(e)}


# ------------------------------------------------------------------ 5. accuracy review (Accuracy Reviewer)
def review(state):
    jid, s, llm = state["job_id"], get_settings(), build_llm()
    notes, quiz, version = state["notes"], state["quiz"], state["content_version"]
    rnd = state.get("review_round", 0) + 1
    chunks = db.chunks_by_sid(jid)
    spec = state.get("specialist") or {}
    _ev(state, "review", f"Accuracy Reviewer round {rnd} on content v{version}")

    plan = state.get("plan") or {}
    prog = checks.check_notes(notes, chunks) + checks.check_quiz(quiz, chunks, jid) + (checks.check_plan(plan, chunks) if plan else [])
    prog_by: dict[str, list[dict]] = {}
    for f in prog:
        prog_by.setdefault(f["item_id"], []).append(f)

    cited_ids = sorted({c for sec in notes["sections"] for it in sec["key_points"] + sec["definitions"] for c in it["citations"] if c in chunks})
    rn = accuracy_reviewer.review_notes(llm, notes, [chunks[c] | {"sid": c} for c in cited_ids], sorted(state["passages"].values(), key=_sid_key))
    note_rev = {r.get("item_id"): r for r in rn.get("notes_review", []) if isinstance(r, dict)}
    qs = quiz["questions"]
    evidence = {q["id"]: retrieval.verification_evidence(jid, q) for q in qs}
    quiz_rev: dict[str, dict] = {}
    for i in range(0, len(qs), 6):
        for r in accuracy_reviewer.review_quiz(llm, qs[i:i + 6], evidence).get("quiz_review", []):
            if isinstance(r, dict):
                quiz_rev[r.get("item_id")] = r

    rows: list[dict] = list(prog)           # findings persisted to DB
    needs: dict[str, list[str]] = {}        # item -> reasons (-> revision)
    cands: list[dict] = []                  # conflict candidates (-> resolution -> escalation)
    final: dict[str, tuple[str, str]] = {}  # item -> (verdict, detail)

    def classify(item_id, rev, sp, is_quiz):
        verdict = (rev or {}).get("verdict") or "unsupported"
        expl = (rev or {}).get("explanation") or ("reviewer returned no verdict" if not rev else "")
        rows.append({"item_id": item_id, "source": "reviewer", "verdict": verdict, "severity": "error" if verdict in ISSUES else "info", "detail": expl})
        sv, conf, rat = None, 0.0, ""
        if sp:
            sv, conf, rat = SPEC_MAP.get(sp["verdict"], "ambiguous"), float(sp.get("confidence", 0.5)), sp.get("rationale", "")
            rows.append({"item_id": item_id, "source": "specialist", "verdict": sv,
                         "severity": "error" if sv in ISSUES else "info", "detail": f"(conf {conf:.2f}) {rat}"})
        errs = [f["detail"] for f in prog_by.get(item_id, []) if f["severity"] == "error"]
        if errs:
            needs[item_id] = errs + ([expl] if verdict in ISSUES and expl else [])
            final[item_id] = ("unsupported", "; ".join(errs))
        elif verdict == "contradiction":
            cands.append({"kind": "source_conflict", "items": [item_id], "detail": {"description": expl, "item_id": item_id}})
        elif verdict in ISSUES:
            if is_quiz and sv == "supported" and conf >= 0.6:
                cands.append({"kind": "agent_disagreement", "items": [item_id], "detail": {
                    "item_id": item_id, "reviewer": {"verdict": verdict, "explanation": expl},
                    "specialist": {"verdict": "correct", "confidence": conf, "rationale": rat}}})
            else:
                needs[item_id] = [f"{verdict}: {expl}"]
                final[item_id] = (verdict, expl)
        else:
            if is_quiz and sv in ("incorrect_answer", "unsupported") and conf >= 0.6:
                cands.append({"kind": "agent_disagreement", "items": [item_id], "detail": {
                    "item_id": item_id, "reviewer": {"verdict": "supported", "explanation": expl},
                    "specialist": {"verdict": sp["verdict"], "confidence": conf, "rationale": rat}}})
            else:
                final[item_id] = ("ambiguous", rat) if sv == "ambiguous" else ("supported", expl)

    for sec in notes["sections"]:
        for it in sec["key_points"] + sec["definitions"]:
            classify(it["id"], note_rev.get(it["id"]), None, False)
    for q in qs:
        classify(q["id"], quiz_rev.get(q["id"]), spec.get(q["id"]), True)

    for d in plan.get("days", []):               # study-plan days: deterministic grounding verdicts
        errs = [f["detail"] for f in prog_by.get(d["id"], []) if f["severity"] == "error"]
        if errs:
            needs[d["id"]] = errs
            final[d["id"]] = ("unsupported", "; ".join(errs))
        else:
            final[d["id"]] = ("supported", "plan day uses covered topics and valid sources")

    if state.get("coverage_gaps") and not state.get("gaps_acknowledged"):
        titles = [t["title"] for t in state.get("topics", []) if t["id"] in state["coverage_gaps"]]
        cands.append({"kind": "missing_evidence", "items": [], "detail": {
            "description": "Syllabus topics with no supporting evidence in the uploaded notes: " + "; ".join(titles), "topics": titles}})

    for sc in rn.get("source_conflicts", []) or []:
        pids = [p for p in sc.get("passages", []) if p in chunks]
        if len(set(pids)) >= 2:
            cands.append({"kind": "source_conflict", "items": [i for i in sc.get("items", []) if isinstance(i, str)],
                          "detail": {"description": sc.get("description", ""), "passages": pids}})
    if state.get("specialist_error") and s.specialist_required:
        cands.append({"kind": "specialist_unavailable", "items": [], "detail": {"description": f"A2A specialist unreachable: {state['specialist_error']}"}})

    # ---- resolution attempts: Quiz Creator defends -> Content Analyst checks -> Reviewer adjudicates
    unresolved: list[dict] = []
    NO_AGENT_FIX = ("specialist_unavailable", "missing_evidence")      # only a human can settle these
    resolvable = [c for c in cands if c["kind"] not in NO_AGENT_FIX]
    unresolved += [c for c in cands if c["kind"] in NO_AGENT_FIX]
    for i, c in enumerate(resolvable, start=1):
        c["conflict_id"] = f"c{i}"
    pending = resolvable
    for attempt in range(s.max_resolution_attempts):
        if not pending:
            break
        ev_map = {}
        for c in pending:
            if c["kind"] == "agent_disagreement":
                q = next(x for x in qs if x["id"] == c["items"][0])
                ev_map[c["conflict_id"]] = retrieval.verification_evidence(jid, q, k=8)
            else:
                ids = c["detail"].get("passages") or []
                extra = [chunks[p] | {"sid": p} for p in ids if p in chunks]
                if c["items"]:
                    q = next((x for x in qs if x["id"] == c["items"][0]), None)
                    if q:
                        extra += [p for p in retrieval.verification_evidence(jid, q, k=6) if p["sid"] not in ids]
                ev_map[c["conflict_id"]] = extra
        _ev(state, "review", f"{len(pending)} conflict(s): 3-agent resolution attempt {attempt + 1}", level="warning", data=[{"id": c["conflict_id"], "kind": c["kind"]} for c in pending])
        try:
            res = accuracy_reviewer.resolve_conflicts(llm, [{"conflict_id": c["conflict_id"], "kind": c["kind"], "detail": c["detail"]} for c in pending], ev_map)
            rmap = {r.get("conflict_id"): r for r in res.get("resolutions", []) if isinstance(r, dict)}
        except Exception as e:  # noqa
            _ev(state, "review", f"resolution crew failed: {e}", level="error")
            rmap = {}
        still = []
        for c in pending:
            r = rmap.get(c["conflict_id"])
            if r and r.get("resolved") is True:
                fv = r.get("final_verdict", "supported")
                db.add_conflict(jid, version, c["kind"], c["detail"] | {"items": c["items"]}, "resolved", r.get("reasoning", ""))
                for it in c["items"]:
                    rows.append({"item_id": it, "source": "resolution", "verdict": fv if fv in ISSUES else "supported", "severity": "info", "detail": r.get("reasoning", "")})
                    if fv in ("unsupported", "incorrect_answer"):
                        needs[it] = [f"{fv}: {r.get('reasoning', '')}"]
                        final[it] = (fv, r.get("reasoning", ""))
                    else:
                        final[it] = ("supported", f"resolved: {r.get('reasoning', '')}")
            else:
                c["resolution_note"] = (r or {}).get("reasoning", "no resolution reached")
                still.append(c)
        pending = still
    unresolved += pending
    for c in unresolved:
        db.add_conflict(jid, version, c["kind"], c["detail"] | {"items": c["items"]}, "unresolved", c.get("resolution_note", ""))
        for it in c["items"]:
            final[it] = ("disputed", c["detail"].get("description") or c.get("resolution_note", "unresolved conflict"))

    for it, (v, d) in final.items():
        rows.append({"item_id": it, "source": "final", "verdict": v, "severity": "error" if v in ISSUES else ("warning" if v in ("disputed", "ambiguous") else "info"), "detail": d})
    db.add_findings(jid, version, rnd, rows)
    summary = {"round": rnd, "version": version, "needs_revision": sorted(needs), "unresolved_conflicts": [c["kind"] for c in unresolved],
               "programmatic_flags": len(prog)}
    _ev(state, "review", f"round {rnd}: {len(needs)} item(s) need revision, {len(unresolved)} unresolved conflict(s)", data=summary)
    return {"findings": [{"item_id": k, "reasons": v} for k, v in needs.items()],
            "conflicts": [{"kind": c["kind"], "items": c["items"], "detail": c["detail"], "note": c.get("resolution_note", "")} for c in unresolved],
            "review_round": rnd, "agent_feedback": [summary], "status": "reviewed"}


def route_after_review(state) -> str:
    if state.get("conflicts"):
        return "human_escalation"
    if state.get("findings"):
        return "revise" if state.get("revision_count", 0) < _max_revisions(state) else "human_escalation"
    return "human_approval"


# ------------------------------------------------------------------ 6. revision / regeneration
def revise(state):
    jid, llm = state["job_id"], build_llm()
    rnd = state.get("revision_count", 0) + 1
    notes, quiz = state["notes"], state["quiz"]
    reasons = {f["item_id"]: "; ".join(f["reasons"]) for f in state["findings"]}
    flagged_q = [q for q in quiz["questions"] if q["id"] in reasons]
    flagged_n = [it | {"kind": "note"} for sec in notes["sections"] for it in sec["key_points"] + sec["definitions"] if it["id"] in reasons]
    _ev(state, "revise", f"revision round {rnd}: {len(flagged_q)} question(s), {len(flagged_n)} note item(s)", level="warning", data=reasons)
    keep_cited = {c for q in quiz["questions"] if q["id"] not in reasons for c in q["citations"]}
    alts = [p for p in sorted(state["passages"].values(), key=_sid_key) if p["sid"] not in keep_cited][:4]

    if flagged_q:
        ev = {q["id"]: (retrieval.verification_evidence(jid, q, k=3) + alts)[:7] for q in flagged_q}
        new = C.normalize_quiz(quiz_creator.revise_items(llm, flagged_q, reasons, ev))["questions"]
        if len(new) == len(flagged_q):
            by_old = {q["id"]: n for q, n in zip(flagged_q, new)}
            quiz = {"questions": [(by_old[q["id"]] | {"id": q["id"]}) if q["id"] in by_old else q for q in quiz["questions"]]}
        else:
            quiz = C.reindex_quiz({"questions": [q for q in quiz["questions"] if q["id"] not in reasons] + new})
    if flagged_n:
        ev = {it["id"]: retrieval.verification_evidence(jid, {"question": it.get("text") or it.get("definition", ""), "answer": "", "citations": []}, k=4) for it in flagged_n}
        notes = C.apply_note_fixes(notes, content_analyst.revise_notes(llm, flagged_n, notes, reasons, ev))
    plan = state.get("plan") or {}
    flagged_p = [d for d in plan.get("days", []) if d["id"] in reasons]
    if flagged_p:
        covered = [t for t in plan["topics"] if t["covered"]]
        raw = planning_agent.make_study_plan(llm, covered, notes, plan["learner"], _labels(jid),
                                             feedback="; ".join(f"{d['id']}: {reasons[d['id']]}" for d in flagged_p), prev_plan=plan)
        new_plan = C.normalize_plan(raw, C.plan_base(plan))
        plan = new_plan if new_plan["days"] else plan
    v = db.save_version(jid, notes, quiz, "revision", f"round {rnd}: revised {sorted(reasons)}", plan=plan)
    db.add_revision(jid, rnd, "auto_revision", json.dumps(reasons))
    return {"notes": notes, "quiz": quiz, "plan": plan, "content_version": v["version"], "revision_count": rnd, "findings": [], "conflicts": [],
            "revision_history": [{"round": rnd, "items": sorted(reasons), "version": v["version"]}], "status": "revised"}


# ------------------------------------------------------------------ 7. human gates (LangGraph interrupt)
def _gate(state, kind: str, reason: str):
    jid = state["job_id"]
    db.set_job_status(jid, "awaiting_teacher")
    data = {"kind": kind, "version": state["content_version"], "round": state.get("review_round", 0),
            "teacher_revisions": state.get("teacher_revisions", 0), "reason": reason}
    if not any(e["node"] == f"human_{kind}" and e["data_json"] == json.dumps(data, default=str) for e in db.events(jid)):
        db.log_event(jid, f"human_{kind}", f"awaiting teacher decision: {reason}", level="warning", data=data)
    decision = interrupt(data)          # execution pauses here until /decision resumes the graph
    latest = db.latest_version(jid)
    db.log_event(jid, f"human_{kind}", f"teacher decision received: {decision.get('decision')}", data={k: decision.get(k) for k in ("decision", "reviewer", "comments")})
    return {"approval": decision, "notes": latest["notes"], "quiz": latest["quiz"], "plan": latest["plan"],
            "content_version": latest["version"], "gaps_acknowledged": True, "status": "teacher_decided"}


def human_approval(state):
    return _gate(state, "approval", "content verified - please review and decide")


def human_escalation(state):
    parts = []
    if state.get("conflicts"):
        parts.append("unresolved conflicts: " + ", ".join(sorted({c["kind"] for c in state["conflicts"]})))
    if state.get("findings"):
        parts.append(f"revision limit reached with {len(state['findings'])} item(s) still unsupported/incorrect: {[f['item_id'] for f in state['findings']]}")
    return _gate(state, "escalation", "; ".join(parts) or "escalated")


def route_after_human(state) -> str:
    return {"approved": "finalize", "rejected": "reject_end", "modifications_requested": "modify"}[state["approval"]["decision"]]


# ------------------------------------------------------------------ 8. teacher-requested modification
def modify(state):
    jid, s, llm = state["job_id"], get_settings(), build_llm()
    tr = state.get("teacher_revisions", 0) + 1
    if tr > s.max_teacher_revisions:
        db.set_job_status(jid, "closed", "teacher modification limit reached")
        _ev(state, "modify", "teacher modification limit reached - job closed", level="error")
        return {"status": "closed_modification_limit", "teacher_revisions": tr}
    comments = state["approval"].get("comments") or "(no comments)"
    _ev(state, "modify", f"applying teacher modifications (round {tr}): {comments[:200]}")
    db.set_job_status(jid, "running")
    ev = retrieval.verification_evidence(jid, {"question": comments, "answer": "", "citations": []}, k=6)
    base = sorted(state["passages"].values(), key=_sid_key)[:6]
    ev = (ev + [p for p in base if p["sid"] not in {e["sid"] for e in ev}])[:10]
    notes = C.normalize_notes(content_analyst.apply_teacher_feedback(llm, state["notes"], comments, ev))
    if not notes["sections"]:
        notes = state["notes"]
    quiz = C.normalize_quiz(quiz_creator.apply_teacher_feedback(llm, state["quiz"], comments, ev, notes))
    if not quiz["questions"]:
        quiz = state["quiz"]
    plan = state.get("plan") or {}
    if plan.get("days"):
        try:
            raw = planning_agent.apply_teacher_feedback(llm, plan, comments, plan["learner"], [t for t in plan["topics"] if t["covered"]], _labels(jid))
            new_plan = C.normalize_plan(raw, C.plan_base(plan))
            plan = new_plan if new_plan["days"] else plan
        except Exception as e:  # noqa - keep the previous plan if the Planning Agent cannot apply the feedback
            _ev(state, "modify", f"plan feedback not applied: {e}", level="warning")
    v = db.save_version(jid, notes, quiz, "teacher_modification", comments[:300], plan=plan)
    db.add_revision(jid, tr, "teacher_modification", comments)
    return {"notes": notes, "quiz": quiz, "plan": plan, "content_version": v["version"], "teacher_revisions": tr, "revision_count": 0,
            "findings": [], "conflicts": [], "revision_history": [{"round": f"teacher-{tr}", "version": v["version"]}], "status": "modified"}


def route_after_modify(state) -> str:
    return "__end__" if state.get("status") == "closed_modification_limit" else "specialist"


# ------------------------------------------------------------------ 9. finalization / rejection
def finalize(state):
    jid = state["job_id"]
    appr, ver = db.latest_approval(jid), db.latest_version(jid)
    if not appr or appr["status"] != "approved":
        raise PermissionError("finalization refused: no teacher approval on record")
    if appr["content_hash"] != ver["content_hash"]:
        raise PermissionError("finalization refused: content changed after approval")
    db.insert_final_output(jid, ver["version"], ver["content_hash"], ver["notes"], ver["quiz"], ver["plan"])   # SQL trigger re-checks
    db.set_job_status(jid, "finalized")
    _ev(state, "finalize", f"content v{ver['version']} finalized (approved by {appr['reviewer']} at {appr['decided_at']})")
    res = delivery.trigger_delivery(jid)
    return {"status": "finalized", "agent_feedback": [{"delivery": res}]}


def reject_end(state):
    jid = state["job_id"]
    db.set_job_status(jid, "rejected")
    _ev(state, "reject_end", "teacher rejected the content: NOT finalized, NOT stored, NOT emailed", level="warning")
    return {"status": "rejected"}
