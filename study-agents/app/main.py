"""FastAPI backend."""
from __future__ import annotations

import json
import logging
import shutil
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from pydantic import BaseModel

from app import content as C
from app import db, delivery
from app.config import get_settings
from app.rag import store
from app.rag.ingest import SUPPORTED
from app.util import sha256_bytes
from app.workflow import runner

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("studygen.api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    db.init_db()
    runner.get_graph()
    yield


app = FastAPI(title="Agentic Study Material & Quiz Generator", lifespan=lifespan)


def auth(x_api_key: str = Header(default="")):
    if x_api_key != get_settings().api_key:
        raise HTTPException(401, "invalid or missing X-API-Key")


def _job(job_id: str) -> dict:
    j = db.get_job(job_id)
    if not j:
        raise HTTPException(404, "job not found")
    return j


@app.get("/health")
def health():
    return {"status": "ok"}


# ------------------------------------------------------------------ upload / start
@app.post("/api/jobs", dependencies=[Depends(auth)])
async def create_job(files: list[UploadFile] = File(...), syllabus: list[UploadFile] = File(default=[]),
                     title: str = Form("Study material"), options: str = Form("{}")):
    try:
        opts = json.loads(options or "{}")
    except json.JSONDecodeError:
        raise HTTPException(400, "options must be JSON")
    for f in list(files) + list(syllabus):
        if Path(f.filename).suffix.lower() not in SUPPORTED:
            raise HTTPException(400, f"unsupported file type: {f.filename} (supported: {sorted(SUPPORTED)})")
    jid = db.create_job(title, opts)
    folder = get_settings().uploads_path / jid
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for f in files:
        dest = folder / Path(f.filename).name
        with dest.open("wb") as out:
            shutil.copyfileobj(f.file, out)
        paths.append(dest)
    try:
        for f in syllabus:                         # syllabus: parsed for topics, NOT indexed as evidence
            sdir = folder / "syllabus"
            sdir.mkdir(exist_ok=True)
            dest = sdir / Path(f.filename).name
            with dest.open("wb") as out:
                shutil.copyfileobj(f.file, out)
            if not store.syllabus_text_of(dest).strip():
                raise ValueError(f"{f.filename}: no extractable text")
            db.add_document(jid, dest.name, sha256_bytes(dest.read_bytes()), None, 0, role="syllabus")
        meta = store.ingest_job(jid, paths)       # extract -> chunk -> embed -> FAISS
    except Exception as e:  # noqa
        db.set_job_status(jid, "failed", str(e))
        raise HTTPException(400, f"ingestion failed: {e}")
    db.log_event(jid, "upload", f"ingested {len(meta)} document(s)", data=meta)
    return {"job_id": jid, "documents": meta, "syllabus": [Path(f.filename).name for f in syllabus]}


@app.post("/api/jobs/{job_id}/run", dependencies=[Depends(auth)])
def run_job(job_id: str):
    """Called by n8n (workflow 1) - or directly - to start the LangGraph pipeline."""
    j = _job(job_id)
    if j["status"] not in ("uploaded", "failed"):
        raise HTTPException(409, f"job is '{j['status']}', cannot start")
    runner.start(job_id)
    return {"job_id": job_id, "status": "running"}


@app.get("/api/jobs", dependencies=[Depends(auth)])
def jobs():
    return db.list_jobs()


@app.get("/api/jobs/{job_id}", dependencies=[Depends(auth)])
def job_status(job_id: str):
    j = _job(job_id)
    return {**j, "documents": db.documents(job_id), "approval": db.latest_approval(job_id),
            "delivery": db.latest_delivery(job_id), "final_output": bool(db.final_output(job_id))}


@app.get("/api/jobs/{job_id}/events", dependencies=[Depends(auth)])
def job_events(job_id: str, after: int = 0):
    _job(job_id)
    return db.events(job_id, after)


# ------------------------------------------------------------------ teacher review
def _flags(job_id: str) -> dict[str, dict]:
    fs = db.findings(job_id)
    if not fs:
        return {}
    rnd = max(f["round"] for f in fs)
    return {f["item_id"]: f for f in fs if f["source"] == "final" and f["round"] == rnd and f["verdict"] != "supported"}


def _limitations(job_id: str, ver: dict) -> list[str]:
    """Stated limitations of the package: topics without evidence + conflicts the agents could not settle."""
    out = list(ver["plan"].get("limitations", []))
    for c in db.conflicts(job_id, ver["version"]):
        if c["status"] == "unresolved":
            out.append(f"Unresolved {c['kind'].replace('_', ' ')}: {c['detail'].get('description') or c['resolution'] or 'needs teacher review'}")
    return out


@app.get("/api/jobs/{job_id}/review", dependencies=[Depends(auth)])
def review_payload(job_id: str):
    j = _job(job_id)
    ver = db.latest_version(job_id)
    if not ver:
        raise HTTPException(404, "no generated content yet")
    chunks = db.chunks_by_sid(job_id)
    cited = {c for s in ver["notes"]["sections"] for it in s["key_points"] + s["definitions"] for c in it["citations"]}
    cited |= {c for q in ver["quiz"]["questions"] for c in q["citations"]}
    cited |= {c for d in ver["plan"].get("days", []) for c in d.get("citations", [])}
    citations = {sid: {"citation": store.citation(chunks[sid]), "text": chunks[sid]["text"]} for sid in sorted(cited) if sid in chunks}
    pending = next((e for e in reversed(db.events(job_id)) if e["node"] in ("human_approval", "human_escalation") and "awaiting" in e["message"]), None)
    return {"job": j, "version": ver["version"], "content_hash": ver["content_hash"], "created_by": ver["created_by"],
            "notes": ver["notes"], "quiz": ver["quiz"], "plan": ver["plan"], "limitations": _limitations(job_id, ver),
            "citations": citations,
            "findings": db.findings(job_id), "flagged": _flags(job_id),
            "conflicts": db.conflicts(job_id, ver["version"]), "a2a_calls": db.a2a_calls(job_id),
            "revisions": db.revisions(job_id), "versions": db.versions(job_id), "approvals": db.approvals(job_id),
            "pending": json.loads(pending["data_json"]) if pending and pending["data_json"] else None}


class Decision(BaseModel):
    decision: str            # approved | rejected | modifications_requested
    reviewer: str = "teacher"
    comments: str = ""
    remove_flagged: bool = False


@app.post("/api/jobs/{job_id}/decision", dependencies=[Depends(auth)])
def decide(job_id: str, d: Decision):
    j = _job(job_id)
    if j["status"] != "awaiting_teacher":
        raise HTTPException(409, f"job is '{j['status']}', not awaiting a teacher decision")
    if d.decision not in ("approved", "rejected", "modifications_requested"):
        raise HTTPException(400, "decision must be approved | rejected | modifications_requested")
    if d.decision == "modifications_requested" and not d.comments.strip():
        raise HTTPException(400, "comments are required when requesting modifications")
    ver = db.latest_version(job_id)
    removed: list[str] = []
    if d.decision == "approved" and d.remove_flagged:
        removed = sorted(_flags(job_id))
        if removed:
            notes, quiz = C.drop_items(ver["notes"], ver["quiz"], set(removed))
            plan = C.drop_plan_days(ver["plan"], set(removed))
            nv = db.save_version(job_id, notes, quiz, "teacher_removal", f"removed flagged items {removed}", plan=plan)
            ver = db.get_version(job_id, nv["version"])
    db.add_approval(job_id, d.decision, d.reviewer, d.comments, ver["version"], ver["content_hash"], bool(removed))
    db.log_event(job_id, "api", f"teacher decision recorded: {d.decision}", data={"reviewer": d.reviewer, "removed": removed})
    runner.resume(job_id, {"decision": d.decision, "reviewer": d.reviewer, "comments": d.comments})
    return {"job_id": job_id, "decision": d.decision, "removed_items": removed}


# ------------------------------------------------------------------ n8n-facing endpoints
@app.get("/api/jobs/{job_id}/approved-output", dependencies=[Depends(auth)])
def approved_output(job_id: str):
    """Only returns content that is teacher-approved AND unchanged since approval."""
    j = _job(job_id)
    appr, fo = db.latest_approval(job_id), db.final_output(job_id)
    if not appr or appr["status"] != "approved" or not fo or fo["content_hash"] != appr["content_hash"]:
        raise HTTPException(403, "no teacher-approved output available for this job")
    rendered = C.render_final(fo["notes"], fo["quiz"], db.chunks_by_sid(job_id), fo["plan"])
    limitations = _limitations(job_id, {"plan": fo["plan"], "version": fo["version"]})
    return {"approved": True, "job_id": job_id, "title": j["title"], "content_hash": fo["content_hash"],
            "approval": {"status": appr["status"], "reviewer": appr["reviewer"], "decided_at": appr["decided_at"], "comments": appr["comments"]},
            "finalized_at": fo["finalized_at"], "limitations": limitations, **rendered}


class Stored(BaseModel):
    path: str


@app.post("/api/jobs/{job_id}/store-result", dependencies=[Depends(auth)])
def store_result(job_id: str, body: Stored):
    if not db.final_output(job_id):
        raise HTTPException(403, "nothing finalized for this job")
    db.mark_stored(job_id, body.path)
    db.log_event(job_id, "n8n", f"n8n stored approved output at {body.path}")
    return {"ok": True}


class EmailSent(BaseModel):
    token: str
    status: str = "sent"
    execution_id: str | None = None


@app.post("/api/jobs/{job_id}/email-sent", dependencies=[Depends(auth)])
def email_sent(job_id: str, body: EmailSent):
    """n8n reports its send-node result. Recorded for audit ONLY - receipt is verified separately."""
    db.update_delivery_n8n(body.token, body.status, body.execution_id)
    db.log_event(job_id, "n8n", f"n8n reports email {body.status} (UNVERIFIED until mailbox check)", data=body.model_dump())
    return {"ok": True, "note": "receipt is verified independently via the mailbox API"}


@app.post("/api/jobs/{job_id}/verify-email", dependencies=[Depends(auth)])
def verify_email(job_id: str):
    _job(job_id)
    d = db.latest_delivery(job_id)
    if not d:
        raise HTTPException(404, "no delivery for this job")
    res = delivery.verify_once(job_id, d["token"])
    db.update_delivery_verified(d["token"], res["verified"], res.get("message_id"), res["detail"])
    if res["verified"]:
        db.set_job_status(job_id, "delivered")
    return res


@app.post("/api/jobs/{job_id}/redeliver", dependencies=[Depends(auth)])
def redeliver(job_id: str):
    _job(job_id)
    if not db.final_output(job_id):
        raise HTTPException(403, "nothing finalized for this job")
    return delivery.trigger_delivery(job_id)
