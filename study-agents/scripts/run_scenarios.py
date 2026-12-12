"""Runs the five required demonstration scenarios against a RUNNING stack
(backend + specialist + n8n + mailpit + a real LLM) and writes reports/scenarios.md.

The script plays the *teacher client* through the public API (the same endpoints the Streamlit UI uses).

  python scripts/run_scenarios.py            # all scenarios, generation triggered through n8n
  python scripts/run_scenarios.py 1 4        # only scenarios 1 and 4
  python scripts/run_scenarios.py --direct   # bypass the n8n generate-webhook
"""
import json
import os
import sys
import time
from pathlib import Path

import httpx
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")
BACKEND = os.getenv("BACKEND_URL", "http://localhost:8000").rstrip("/")
H = {"X-API-Key": os.getenv("API_KEY", "change-me-please")}
N8N = f"{os.getenv('N8N_WEBHOOK_BASE', 'http://localhost:5678/webhook').rstrip('/')}/{os.getenv('N8N_GENERATE_PATH', 'study-generate')}"
SPEC = os.getenv("A2A_SPECIALIST_URL", "http://localhost:9100").rstrip("/")
SAMPLES = ROOT / "sample_materials"
DIRECT = "--direct" in sys.argv
OUT: list[str] = []


def say(s=""):
    print(s)
    OUT.append(s)


def api(method, path, **kw):
    r = httpx.request(method, BACKEND + path, headers=H, timeout=kw.pop("timeout", 120), **kw)
    r.raise_for_status()
    return r.json()


def new_job(files, options, title, syllabus=()):
    fs = [("files", (f, (SAMPLES / f).read_bytes())) for f in files] + [("syllabus", (f, (SAMPLES / f).read_bytes())) for f in syllabus]
    jid = api("POST", "/api/jobs", files=fs, data={"title": title, "options": json.dumps(options)}, timeout=600)["job_id"]
    if DIRECT:
        api("POST", f"/api/jobs/{jid}/run")
    else:
        httpx.post(N8N, json={"job_id": jid}, timeout=60).raise_for_status()   # n8n -> backend /run
    say(f"- job `{jid}` created ({', '.join(files)}), generation triggered {'directly' if DIRECT else 'via n8n webhook'}")
    return jid


def wait(jid, statuses, timeout=1500):
    t0 = time.time()
    while time.time() - t0 < timeout:
        s = api("GET", f"/api/jobs/{jid}")
        if s["status"] in statuses:
            return s
        if s["status"] == "failed":
            raise RuntimeError(f"job failed: {s['error']}")
        time.sleep(4)
    raise TimeoutError(f"job {jid} stuck")


def summary(jid):
    rv = api("GET", f"/api/jobs/{jid}/review")
    say(f"- content v{rv['version']}: {sum(len(s['key_points']) + len(s['definitions']) for s in rv['notes']['sections'])} note items, "
        f"{len(rv['quiz']['questions'])} questions; pending gate: **{(rv['pending'] or {}).get('kind')}** ({(rv['pending'] or {}).get('reason')})")
    say(f"- flagged items: {sorted(rv['flagged']) or 'none'}; revisions: {len(rv['revisions'])}; conflicts: {[(c['kind'], c['status']) for c in rv['conflicts']]}")
    say(f"- A2A calls: {[(c['status'], 'pid ' + str(c['specialist_pid'])) for c in rv['a2a_calls']]}")
    return rv


def s1():
    say("## Scenario 1 - successful generation, approval, storage, e-mail, verified receipt")
    jid = new_job(["os_lecture_notes.pdf", "os_supplement.md"], {}, "OS Unit 1")
    wait(jid, {"awaiting_teacher"})
    rv = summary(jid)
    ok = all(q["citations"] for q in rv["quiz"]["questions"])
    say(f"- every question carries citations: **{ok}**; example: `{list(rv['citations'].values())[0]['citation']}`")
    try:
        httpx.get(f"{BACKEND}/api/jobs/{jid}/approved-output", headers=H).raise_for_status()
        say("- !! approved-output served BEFORE approval (BUG)")
    except httpx.HTTPStatusError as e:
        say(f"- approved-output before approval -> HTTP {e.response.status_code} (enforced)")
    api("POST", f"/api/jobs/{jid}/decision", json={"decision": "approved", "reviewer": "Demo Teacher", "comments": "looks good", "remove_flagged": bool(rv["flagged"])})
    s = wait(jid, {"delivered", "delivery_unverified", "delivery_failed"}, 300)
    d = s["delivery"]
    say(f"- n8n stored the approved JSON at `data/n8n_files/approved/{jid}.json` (path also recorded in table final_outputs)")
    say(f"- n8n send-node reported: `{d['n8n_status']}`; **independent mailbox check verified={bool(d['verified'])}** -> {d['verification_detail']}")
    say(f"- final job status: **{s['status']}**\n")


def s2():
    say("## Scenario 2 - unsupported question: detection, revision, and escalation")
    say("### 2a. auto-revision (max_revisions=2)")
    jid = new_job(["os_lecture_notes.pdf", "os_supplement.md"], {"inject_faults": ["unsupported", "wrong_answer"]}, "OS faults")
    wait(jid, {"awaiting_teacher"})
    rv = summary(jid)
    fnd = [f for f in rv["findings"] if f["source"] in ("programmatic", "reviewer") and f["verdict"] != "supported"][:4]
    say(f"- first detections: {[(f['item_id'], f['source'], f['detail'][:90]) for f in fnd]}")
    api("POST", f"/api/jobs/{jid}/decision", json={"decision": "rejected", "comments": "demo only", "reviewer": "Demo Teacher"})
    say("### 2b. escalation (max_revisions=0)")
    jid = new_job(["os_lecture_notes.pdf"], {"inject_faults": ["unsupported"], "max_revisions": 0}, "OS escalation")
    wait(jid, {"awaiting_teacher"})
    rv = summary(jid)
    say(f"- escalated: **{(rv['pending'] or {}).get('kind') == 'escalation'}**; flagged: {sorted(rv['flagged'])}")
    api("POST", f"/api/jobs/{jid}/decision", json={"decision": "rejected", "comments": "demo only", "reviewer": "Demo Teacher"})
    say()


def s3():
    say("## Scenario 3 - agent disagreement / source conflict -> resolution attempt -> human escalation")
    jid = new_job(["os_lecture_notes.pdf", "os_handout_conflicting.txt"], {"inject_faults": ["contested_fact"]}, "OS conflicting sources")
    wait(jid, {"awaiting_teacher"})
    rv = summary(jid)
    for c in rv["conflicts"]:
        say(f"  - conflict `{c['kind']}` status **{c['status']}**: {json.dumps(c['detail'])[:220]} | resolution attempt: {c['resolution'][:160]}")
    ev = [e for e in api("GET", f"/api/jobs/{jid}/events") if e["node"] == "review"]
    say(f"- review log: {[e['message'] for e in ev][:6]}")
    api("POST", f"/api/jobs/{jid}/decision", json={"decision": "rejected", "comments": "teacher resolves conflict offline", "reviewer": "Demo Teacher"})
    say()


def s4():
    say("## Scenario 4 - human rejection: nothing finalized, stored or e-mailed")
    jid = new_job(["os_lecture_notes.pdf"], {}, "OS rejection")
    wait(jid, {"awaiting_teacher"})
    api("POST", f"/api/jobs/{jid}/decision", json={"decision": "rejected", "comments": "not accurate enough", "reviewer": "Demo Teacher"})
    s = wait(jid, {"rejected"}, 120)
    say(f"- status **{s['status']}**; final_output={s['final_output']}; delivery={s['delivery']}")
    for path in (f"/api/jobs/{jid}/approved-output",):
        try:
            httpx.get(BACKEND + path, headers=H).raise_for_status()
            say("- !! output served (BUG)")
        except httpx.HTTPStatusError as e:
            say(f"- approved-output -> HTTP {e.response.status_code} (refused)")
    say()


def s5():
    say("## Scenario 5 - A2A communication with the independently running specialist")
    card = httpx.get(f"{SPEC}/.well-known/agent-card.json", timeout=10).json()
    health = httpx.get(f"{SPEC}/health", timeout=10).json()
    say(f"- Agent Card: `{card['name']}` v{card['version']}, skills {[x['id'] for x in card['skills']]}, protocol {card['protocolVersion']}")
    say(f"- specialist process pid **{health['pid']}** (backend/demo pid {os.getpid()}), model `{health['model']}`")
    item = {"item_id": "demo1", "type": "mcq", "question": "How many conditions must hold for deadlock?", "options": ["Two", "Three", "Four", "Five"],
            "answer": "Three", "explanation": "Three conditions.", "evidence": [{"sid": "S1", "citation": "demo", "text":
            "Four conditions must hold simultaneously for a deadlock to occur: mutual exclusion, hold and wait, no preemption, and circular wait."}]}
    body = {"jsonrpc": "2.0", "id": "demo", "method": "message/send", "params": {"message": {"role": "user", "messageId": "m1", "kind": "message",
            "parts": [{"kind": "data", "data": {"skill": "review_qa", "items": [item]}}]}}}
    hdr = {"Authorization": f"Bearer {os.getenv('A2A_TOKEN')}"} if os.getenv("A2A_TOKEN") else {}
    r = httpx.post(card["url"], json=body, headers=hdr, timeout=300).json()["result"]
    data = r["artifacts"][0]["parts"][0]["data"]
    say(f"- direct `message/send` -> task `{r['id']}` state **{r['status']['state']}**, served_by pid {data['served_by']['pid']}")
    say(f"- verdict on a deliberately WRONG answer: `{json.dumps(data['reviews'][0])[:300]}`")
    say("- logs of the specialist process: `specialist/logs/specialist.log`; per-job calls are stored in table `a2a_calls` and shown in the UI.\n")


def s6():
    say("## Scenario 6 - personalised study assistant: syllabus topics, study plan, missing evidence -> limitation + teacher review")
    learner = {"level": "beginner", "days": 5, "minutes_per_day": 45, "goal": "pass the unit test", "weak_topics": "Deadlocks"}
    jid = new_job(["os_lecture_notes.pdf", "os_supplement.md"], {"learner": learner}, "OS study package", syllabus=["os_syllabus.txt"])
    wait(jid, {"awaiting_teacher"})
    rv = summary(jid)
    say("- topics identified by the Planning Agent (from the syllabus) and evidence coverage:")
    for t in rv["plan"]["topics"]:
        say(f"  - {t['id']} {t['title']}: {'covered' if t['covered'] else '**NOT COVERED**'} (similarity {t.get('score')})")
    say("- stated limitations:")
    for l in rv["limitations"]:
        say(f"  - {l}")
    say(f"- study plan: {len(rv['plan']['days'])} day(s) for a {learner['level']} learner; weak topic first: "
        f"{rv['plan']['days'][0]['title'] if rv['plan']['days'] else '-'}")
    say(f"- escalation gate: **{(rv['pending'] or {}).get('kind')}** - the teacher must acknowledge the missing topic before approval")
    say("- teacher revises the package (modification request) ...")
    api("POST", f"/api/jobs/{jid}/decision", json={"decision": "modifications_requested", "reviewer": "Demo Teacher",
        "comments": "Put Deadlocks on day 1 and keep each day under 40 minutes."})
    time.sleep(5)
    wait(jid, {"awaiting_teacher"})
    rv = api("GET", f"/api/jobs/{jid}/review")
    say(f"- revised package v{rv['version']} (versions: {[v['created_by'] for v in rv['versions']]}); first day now: {rv['plan']['days'][0]['title']}")
    api("POST", f"/api/jobs/{jid}/decision", json={"decision": "approved", "reviewer": "Demo Teacher", "comments": "OK; networking topic covered in another unit"})
    s = wait(jid, {"delivered", "delivery_unverified", "delivery_failed"}, 300)
    d = s["delivery"]
    say(f"- approved package e-mailed (plan + limitations included); mailbox verified={bool(d['verified'])}; status **{s['status']}**\n")


if __name__ == "__main__":
    wanted = [a for a in sys.argv[1:] if a.isdigit()] or ["1", "2", "3", "4", "5", "6"]
    say(f"# Scenario report ({time.strftime('%Y-%m-%d %H:%M')})\n")
    for k in wanted:
        {"1": s1, "2": s2, "3": s3, "4": s4, "5": s5, "6": s6}[k]()
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "scenarios.md").write_text("\n".join(OUT))
    print("\nreport written to reports/scenarios.md")
