"""Streamlit UI: upload -> generate (via n8n webhook) -> teacher review -> delivery / receipt status."""
import json
import os
import time
from pathlib import Path

import httpx
import streamlit as st
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / ".env")
BACKEND = os.getenv("BACKEND_URL", "http://localhost:8000").rstrip("/")
HDR = {"X-API-Key": os.getenv("API_KEY", "change-me-please")}
N8N_GEN = f"{os.getenv('N8N_WEBHOOK_BASE', 'http://localhost:5678/webhook').rstrip('/')}/{os.getenv('N8N_GENERATE_PATH', 'study-generate')}"
MAILPIT = os.getenv("MAILPIT_URL", "http://localhost:8025")

st.set_page_config(page_title="Agentic Study Generator", layout="wide")


def api(method, path, **kw):
    r = httpx.request(method, f"{BACKEND}{path}", headers=HDR, timeout=kw.pop("timeout", 60), **kw)
    if r.status_code >= 400:
        st.error(f"{r.status_code}: {r.text[:400]}")
        return None
    return r.json()


def cite_str(cites, cmap):
    return " ".join(f"`[{c}] {cmap.get(c, {}).get('citation', 'UNKNOWN SOURCE')}`" for c in cites)


def show_plan(plan, cmap, flagged=None):
    flagged = flagged or {}
    if not plan or not plan.get("days"):
        st.info("No study plan in this package.")
        return
    lr = plan.get("learner", {})
    st.caption(f"Personalised for a **{lr.get('level')}** learner · {lr.get('days')} days × {lr.get('minutes_per_day')} min"
               + (f" · goal: {lr['goal']}" if lr.get("goal") else "") + (f" · weak topics: {lr['weak_topics']}" if lr.get("weak_topics") else ""))
    if plan.get("summary"):
        st.write(plan["summary"])
    titles = {t["id"]: t["title"] for t in plan.get("topics", [])}
    for d in plan["days"]:
        flag = flagged.get(d["id"])
        with st.container(border=True):
            st.markdown(f"**{'🚩 ' if flag else ''}Day {d['day']}: {d['title']}** · {d['minutes']} min · topics: "
                        + ", ".join(titles.get(t, t) for t in d["topic_ids"]))
            for a in d["activities"]:
                st.write(f"- `{a['type']}` {a['text']} ({a['minutes']} min)")
            if d.get("citations"):
                st.markdown("Read: " + cite_str(d["citations"], cmap))
            if flag:
                st.warning(f"{flag['verdict']}: {flag['detail']}")


STATUS_ICON = {"uploaded": "📄", "running": "⚙️", "awaiting_teacher": "🧑‍🏫", "finalized": "✅", "delivered": "📬",
               "rejected": "⛔", "failed": "❌", "delivery_unverified": "⚠️", "delivery_failed": "⚠️", "closed": "🔒"}

st.title("📚 Agentic Study Material & Quiz Generator")
tab_up, tab_review, tab_jobs, tab_quiz = st.tabs(["1 · Upload & generate", "2 · Teacher review", "3 · Jobs, delivery & logs", "4 · Take the quiz"])

# ------------------------------------------------------------------ tab 1
with tab_up:
    files = st.file_uploader("Course materials (PDF, DOCX, PPTX, TXT, MD)", accept_multiple_files=True,
                             type=["pdf", "docx", "pptx", "txt", "md"])
    syllabus_files = st.file_uploader("Syllabus (optional) - the Planning Agent builds the topic list from it", accept_multiple_files=True,
                                      type=["pdf", "docx", "pptx", "txt", "md"], key="syllabus")
    title = st.text_input("Title", "Operating Systems - Unit 1")
    st.markdown("**Learner profile (personalises the study plan and quiz difficulty)**")
    l1, l2, l3 = st.columns(3)
    level = l1.selectbox("Level", ["beginner", "intermediate", "advanced"], index=1)
    days = l2.number_input("Days until exam / study window", 1, 60, 7)
    mins = l3.number_input("Minutes per day", 10, 600, 60, step=5)
    goal = st.text_input("Goal (optional)", "")
    weak = st.text_input("Weak topics (optional, comma separated)", "")
    c1, c2, c3, c4 = st.columns(4)
    n_mcq, n_tf, n_short = c1.number_input("MCQ", 0, 20, 4), c2.number_input("True/False", 0, 20, 3), c3.number_input("Short answer", 0, 20, 3)
    max_rev = c4.number_input("Max auto-revisions", 0, 5, 2)
    recipient = st.text_input("Test inbox (blank = TEST_INBOX from .env)", "")
    faults = st.multiselect("Test harness: inject faults (demo only)", ["unsupported", "wrong_answer", "contested_fact"])
    via_n8n = st.checkbox("Trigger through n8n webhook", True)
    if st.button("Upload, index & generate", type="primary", disabled=not files):
        opts = {"n_mcq": n_mcq, "n_tf": n_tf, "n_short": n_short, "max_revisions": max_rev, "inject_faults": faults,
                "learner": {"level": level, "days": days, "minutes_per_day": mins, "goal": goal, "weak_topics": weak}}
        if recipient:
            opts["recipient"] = recipient
        with st.spinner("Extracting, chunking, embedding, indexing..."):
            res = api("POST", "/api/jobs", files=[("files", (f.name, f.getvalue())) for f in files] +
                      [("syllabus", (f.name, f.getvalue())) for f in (syllabus_files or [])],
                      data={"title": title, "options": json.dumps(opts)}, timeout=600)
        if res:
            jid = res["job_id"]
            st.session_state["job_id"] = jid
            st.success(f"Job {jid} created. Indexed: " + ", ".join(f"{d['filename']} ({d['chunks']} chunks)" for d in res["documents"]))
            try:
                if via_n8n:
                    r = httpx.post(N8N_GEN, json={"job_id": jid}, timeout=60)
                    r.raise_for_status()
                    st.info("Generation triggered by n8n → backend.")
                else:
                    api("POST", f"/api/jobs/{jid}/run")
                    st.info("Generation started directly (n8n bypassed).")
            except Exception as e:
                st.error(f"n8n trigger failed: {e}")
                if st.button("Start directly instead"):
                    api("POST", f"/api/jobs/{jid}/run")

# ------------------------------------------------------------------ tab 3 (jobs) - defined first so tab 2 can use selection
jobs = api("GET", "/api/jobs") or []
with tab_jobs:
    if st.button("Refresh"):
        st.rerun()
    for j in jobs:
        st.write(f"{STATUS_ICON.get(j['status'], '•')} `{j['id']}` **{j['title']}** — {j['status']}  _{j['updated_at']}_")
    ids = [j["id"] for j in jobs]
    sel = st.selectbox("Job", ids, index=ids.index(st.session_state["job_id"]) if st.session_state.get("job_id") in ids else 0) if ids else None
    if sel:
        st.session_state["job_id"] = sel
        s = api("GET", f"/api/jobs/{sel}")
        if s:
            st.json({k: s[k] for k in ("status", "error", "approval", "documents")})
            d = s.get("delivery")
            if d:
                st.subheader("E-mail delivery")
                st.write(f"Recipient `{d['recipient']}` · token `{d['token']}`")
                st.write(f"n8n reported: **{d['n8n_status']}** (not trusted)  ·  Independent mailbox verification: "
                         + ("**✅ VERIFIED**" if d["verified"] else "**❌ not verified**"))
                st.caption(d.get("verification_detail") or "")
                st.markdown(f"[Open test inbox (Mailpit)]({MAILPIT})")
                if st.button("Re-run mailbox verification"):
                    st.json(api("POST", f"/api/jobs/{sel}/verify-email"))
            ev = api("GET", f"/api/jobs/{sel}/events") or []
            st.subheader("Event log")
            st.dataframe([{"time": e["ts"][11:19], "node": e["node"], "level": e["level"], "message": e["message"]} for e in ev], use_container_width=True)

# ------------------------------------------------------------------ tab 2
with tab_review:
    jid = st.session_state.get("job_id")
    if not jid:
        st.info("Upload material first or pick a job in tab 3.")
    else:
        s = api("GET", f"/api/jobs/{jid}")
        st.write(f"Job `{jid}` — status **{s['status']}**")
        if s["status"] == "running":
            st.info("Agents are working... use Refresh below.")
            if st.button("Refresh status"):
                st.rerun()
        rv = api("GET", f"/api/jobs/{jid}/review") if s["status"] not in ("uploaded",) else None
        if rv:
            cmap, flagged = rv["citations"], rv["flagged"]
            if rv["pending"]:
                kind = rv["pending"]["kind"]
                (st.error if kind == "escalation" else st.success)(f"{'🚨 ESCALATED TO TEACHER' if kind == 'escalation' else 'Verified - ready for approval'}: {rv['pending']['reason']}")
            if rv.get("limitations"):
                st.warning("**Stated limitations of this package (evidence missing or unresolved - human review requested)**\n\n"
                           + "\n".join(f"- {l}" for l in rv["limitations"]))
            if rv.get("plan", {}).get("topics"):
                with st.expander("🧭 Topics identified by the Planning Agent and evidence coverage", expanded=bool(rv.get("limitations"))):
                    st.dataframe([{"topic": t["id"] + " " + t["title"], "covered by notes": "✅" if t["covered"] else "❌ no evidence",
                                   "best similarity": t.get("score"), "subtopics not covered": ", ".join(t.get("uncovered_subtopics", []))}
                                  for t in rv["plan"]["topics"]], use_container_width=True)
            with st.expander("🗓️ Personalised study plan", expanded=True):
                show_plan(rv.get("plan"), cmap, flagged)
            if rv["conflicts"]:
                with st.expander(f"⚔️ Conflicts ({len(rv['conflicts'])})", expanded=True):
                    for c in rv["conflicts"]:
                        st.write(f"**{c['kind']}** — {c['status']}")
                        st.json(c["detail"])
                        if c["resolution"]:
                            st.caption(c["resolution"])
            L, R = st.columns(2)
            with L:
                st.subheader(rv["notes"]["title"])
                for sec in rv["notes"]["sections"]:
                    st.markdown(f"#### {sec['heading']}")
                    st.write(sec["summary"])
                    for p in sec["key_points"] + sec["definitions"]:
                        txt = p.get("text") or f"**{p['term']}**: {p['definition']}"
                        flag = flagged.get(p["id"])
                        st.markdown(f"- {'🚩 ' if flag else ''}{txt}  \n  {cite_str(p['citations'], cmap)}")
                        if flag:
                            st.caption(f"flag: {flag['verdict']} — {flag['detail']}")
            with R:
                st.subheader("Quiz")
                for q in rv["quiz"]["questions"]:
                    flag = flagged.get(q["id"])
                    with st.container(border=True):
                        st.markdown(f"**{q['id']} · {q['type']} · {q['difficulty']}** {'🚩' if flag else ''}")
                        st.write(q["question"])
                        for o in q["options"]:
                            st.write(("✅ " if o == q["answer"] else "◻️ ") + o)
                        if q["type"] != "mcq":
                            st.write(f"**Answer:** {q['answer']}")
                        st.write(f"_Why:_ {q['explanation']}")
                        st.markdown(cite_str(q["citations"], cmap))
                        if flag:
                            st.warning(f"{flag['verdict']}: {flag['detail']}")
                        fs = [f for f in rv["findings"] if f["item_id"] == q["id"] and f["source"] in ("reviewer", "specialist", "programmatic")]
                        if fs:
                            with st.expander("Verification findings"):
                                for f in fs[-6:]:
                                    st.write(f"`{f['source']}` → **{f['verdict']}** {f['detail'][:300]}")
            with st.expander("🛰️ A2A specialist calls (separate process)"):
                for c in rv["a2a_calls"]:
                    st.write(f"task `{c['task_id']}` · status **{c['status']}** · pid **{c['specialist_pid']}** · {c['latency_ms']} ms · {c['agent_url']}")
                    st.json((c["response"] or {}).get("reviews", c["response"]))
            with st.expander("Revision history & versions"):
                st.json({"revisions": rv["revisions"], "versions": rv["versions"], "approvals": rv["approvals"]})
            with st.expander("Source passages cited"):
                for sid, c in cmap.items():
                    st.markdown(f"**[{sid}] {c['citation']}**\n\n> {c['text'][:600]}")

            if s["status"] == "awaiting_teacher":
                st.divider()
                st.subheader("Teacher decision")
                reviewer = st.text_input("Your name", "Teacher")
                comments = st.text_area("Comments (required for modifications)")
                rm = st.checkbox(f"Approve but remove flagged items ({len(flagged)})", disabled=not flagged)
                a, b, c = st.columns(3)
                for col, label, dec in ((a, "✅ Approve", "approved"), (b, "✏️ Request modifications", "modifications_requested"), (c, "⛔ Reject", "rejected")):
                    if col.button(label, key=dec):
                        r = api("POST", f"/api/jobs/{jid}/decision", json={"decision": dec, "reviewer": reviewer, "comments": comments, "remove_flagged": rm})
                        if r:
                            st.success(f"Recorded: {dec}")
                            time.sleep(1)
                            st.rerun()


# ------------------------------------------------------------------ tab 4: interactive quiz (answers hidden until submit)
with tab_quiz:
    jid = st.session_state.get("job_id")
    if not jid:
        st.info("Generate a job first (tab 1), or pick one in tab 3.")
    else:
        r = httpx.get(f"{BACKEND}/api/jobs/{jid}/approved-output", headers=HDR, timeout=60)
        plan_view, plan_cmap = None, {}
        if r.status_code == 200:
            pkg = r.json()
            questions = pkg["quiz"]["questions"]
            srcs = {q["id"]: q.get("sources", []) for q in questions}
            plan_view = pkg.get("plan")
            plan_cmap = {}
            for d in (plan_view or {}).get("days", []):
                for src in d.get("sources", []):
                    plan_cmap[src.split("]")[0].lstrip("[")] = {"citation": src.split("] ", 1)[-1]}
            st.success("Teacher-approved learning package")
            for lim in pkg.get("limitations", []):
                st.warning(lim)
        else:
            rv = api("GET", f"/api/jobs/{jid}/review")
            questions, srcs = [], {}
            if rv:
                questions = rv["quiz"]["questions"]
                srcs = {q["id"]: [f"[{c}] {rv['citations'].get(c, {}).get('citation', '?')}" for c in q["citations"]] for q in questions}
                plan_view, plan_cmap = rv.get("plan"), rv["citations"]
                st.warning("Preview mode: this package has not been approved by the teacher yet.")
        if plan_view and plan_view.get("days"):
            with st.expander("🗓️ My study plan"):
                show_plan(plan_view, plan_cmap)
        if questions:
            skey, done = f"answers_{jid}", f"submitted_{jid}"
            if not st.session_state.get(done):
                with st.form(f"quizform_{jid}"):
                    for i, q in enumerate(questions, 1):
                        st.markdown(f"**Q{i}. {q['question']}**  _({q['type'].replace('_', ' ')}, {q['difficulty']})_")
                        if q["type"] in ("mcq", "true_false"):
                            st.radio("Your answer", q["options"], index=None, key=f"w_{jid}_{q['id']}", label_visibility="collapsed")
                        else:
                            st.text_area("Your answer", key=f"w_{jid}_{q['id']}", label_visibility="collapsed")
                    if st.form_submit_button("Submit answers", type="primary"):
                        st.session_state[skey] = {q["id"]: st.session_state.get(f"w_{jid}_{q['id']}") for q in questions}
                        st.session_state[done] = True
                        st.rerun()
            else:
                given, correct, auto_total = st.session_state[skey], 0, 0
                for i, q in enumerate(questions, 1):
                    ans = given.get(q["id"])
                    with st.container(border=True):
                        st.markdown(f"**Q{i}. {q['question']}**")
                        if q["type"] in ("mcq", "true_false"):
                            auto_total += 1
                            ok = (ans or "").strip().lower() == q["answer"].strip().lower()
                            correct += ok
                            st.write(("✅ Correct" if ok else "❌ Incorrect") + f" - you chose: {ans or '(no answer)'}")
                            if not ok:
                                st.write(f"Correct answer: **{q['answer']}**")
                        else:
                            auto_total += 1
                            st.write(f"Your answer: {ans or '(no answer)'}")
                            st.write(f"Model answer: **{q['answer']}**")
                            mark = st.checkbox("I got this right", key=f"self_{jid}_{q['id']}")
                            correct += bool(mark)
                        st.caption(f"Why: {q['explanation']}")
                        if srcs.get(q["id"]):
                            st.caption("Source: " + "; ".join(srcs[q["id"]]))
                st.subheader(f"Score: {correct} / {auto_total}")
                st.caption("Short-answer questions are self-marked using the checkboxes.")
                if st.button("Retake quiz"):
                    for k in [skey, done] + [k for k in st.session_state if k.startswith((f"w_{jid}_", f"self_{jid}_"))]:
                        st.session_state.pop(k, None)
                    st.rerun()
