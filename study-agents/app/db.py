"""SQLite access layer. One short-lived connection per call (thread-safe, WAL mode)."""
from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from app.config import get_settings
from app.util import content_hash, now

SCHEMA = Path(__file__).with_name("schema.sql")


@contextmanager
def conn():
    c = sqlite3.connect(get_settings().db_path, timeout=30)
    c.row_factory = sqlite3.Row
    c.execute("PRAGMA foreign_keys=ON")
    try:
        yield c
        c.commit()
    except Exception:
        c.rollback()
        raise
    finally:
        c.close()


def init_db() -> None:
    with conn() as c:
        c.execute("PRAGMA journal_mode=WAL")
        c.executescript(SCHEMA.read_text())
        # lightweight migration for databases created before the study-plan feature
        for table, col, ddl in [("documents", "role", "TEXT NOT NULL DEFAULT 'notes'"),
                                ("content_versions", "plan_json", "TEXT NOT NULL DEFAULT '{}'"),
                                ("final_outputs", "plan_json", "TEXT NOT NULL DEFAULT '{}'")]:
            cols = {r["name"] for r in c.execute(f"PRAGMA table_info({table})")}
            if col not in cols:
                c.execute(f"ALTER TABLE {table} ADD COLUMN {col} {ddl}")


def q(sql: str, args: tuple = ()) -> list[dict]:
    with conn() as c:
        return [dict(r) for r in c.execute(sql, args).fetchall()]


def q1(sql: str, args: tuple = ()) -> dict | None:
    rows = q(sql, args)
    return rows[0] if rows else None


def x(sql: str, args: tuple = ()) -> int:
    with conn() as c:
        return c.execute(sql, args).lastrowid


# ----------------------------------------------------------------- jobs
def create_job(title: str, options: dict) -> str:
    jid = uuid.uuid4().hex[:12]
    ts = now()
    x("INSERT INTO jobs(id,title,status,options_json,created_at,updated_at) VALUES(?,?,?,?,?,?)",
      (jid, title, "uploaded", json.dumps(options), ts, ts))
    return jid


def get_job(job_id: str) -> dict | None:
    j = q1("SELECT * FROM jobs WHERE id=?", (job_id,))
    if j:
        j["options"] = json.loads(j.pop("options_json") or "{}")
    return j


def list_jobs() -> list[dict]:
    rows = q("SELECT id,title,status,created_at,updated_at,error FROM jobs ORDER BY created_at DESC")
    return rows


def set_job_status(job_id: str, status: str, error: str | None = None) -> None:
    x("UPDATE jobs SET status=?, error=?, updated_at=? WHERE id=?", (status, error, now(), job_id))


def log_event(job_id: str, node: str, message: str, level: str = "info", data: Any = None) -> None:
    x("INSERT INTO job_events(job_id,ts,node,level,message,data_json) VALUES(?,?,?,?,?,?)",
      (job_id, now(), node, level, message, json.dumps(data, default=str) if data is not None else None))


def events(job_id: str, after_id: int = 0) -> list[dict]:
    return q("SELECT * FROM job_events WHERE job_id=? AND id>? ORDER BY id", (job_id, after_id))


# ------------------------------------------------------ documents / chunks
def add_document(job_id: str, filename: str, sha: str, pages: int | None, n_chunks: int, role: str = "notes") -> None:
    x("INSERT INTO documents(job_id,filename,sha256,pages,n_chunks,role,uploaded_at) VALUES(?,?,?,?,?,?,?)",
      (job_id, filename, sha, pages, n_chunks, role, now()))


def documents(job_id: str) -> list[dict]:
    return q("SELECT filename,sha256,pages,n_chunks,role,uploaded_at FROM documents WHERE job_id=?", (job_id,))


def add_chunks(job_id: str, chunks: list[dict]) -> None:
    with conn() as c:
        c.executemany(
            "INSERT OR REPLACE INTO chunks(job_id,sid,doc,page,section,text) VALUES(?,?,?,?,?,?)",
            [(job_id, ch["sid"], ch["doc"], ch["page"], ch["section"], ch["text"]) for ch in chunks])


def chunks_by_sid(job_id: str) -> dict[str, dict]:
    return {r["sid"]: r for r in q("SELECT sid,doc,page,section,text FROM chunks WHERE job_id=?", (job_id,))}


# ------------------------------------------------------ content versions
def save_version(job_id: str, notes: dict, quiz: dict, created_by: str, note: str = "", plan: dict | None = None) -> dict:
    row = q1("SELECT COALESCE(MAX(version),0)+1 AS v FROM content_versions WHERE job_id=?", (job_id,))
    v = row["v"]
    h = content_hash(notes, quiz, plan)
    x("""INSERT INTO content_versions(job_id,version,notes_json,quiz_json,plan_json,created_by,note,content_hash,created_at)
         VALUES(?,?,?,?,?,?,?,?,?)""",
      (job_id, v, json.dumps(notes), json.dumps(quiz), json.dumps(plan or {}), created_by, note, h, now()))
    return {"version": v, "content_hash": h}


def _ver(r: dict | None) -> dict | None:
    if not r:
        return None
    r["notes"] = json.loads(r.pop("notes_json"))
    r["quiz"] = json.loads(r.pop("quiz_json"))
    r["plan"] = json.loads(r.pop("plan_json", None) or "{}")
    return r


def latest_version(job_id: str) -> dict | None:
    return _ver(q1("SELECT * FROM content_versions WHERE job_id=? ORDER BY version DESC LIMIT 1", (job_id,)))


def get_version(job_id: str, version: int) -> dict | None:
    return _ver(q1("SELECT * FROM content_versions WHERE job_id=? AND version=?", (job_id, version)))


def versions(job_id: str) -> list[dict]:
    return q("SELECT version,created_by,note,content_hash,created_at FROM content_versions WHERE job_id=? ORDER BY version", (job_id,))


# ------------------------------------------------------ findings etc.
def add_findings(job_id: str, version: int, rnd: int, findings: list[dict]) -> None:
    with conn() as c:
        c.executemany(
            """INSERT INTO review_findings(job_id,version,round,item_id,source,verdict,severity,detail,created_at)
               VALUES(?,?,?,?,?,?,?,?,?)""",
            [(job_id, version, rnd, f["item_id"], f["source"], f["verdict"], f.get("severity", "info"),
              f.get("detail", ""), now()) for f in findings])


def findings(job_id: str, version: int | None = None) -> list[dict]:
    if version is None:
        l = latest_version(job_id)
        version = l["version"] if l else 0
    return q("SELECT * FROM review_findings WHERE job_id=? AND version=? ORDER BY id", (job_id, version))


def add_conflict(job_id: str, version: int, kind: str, detail: dict, status: str, resolution: str = "") -> None:
    x("INSERT INTO conflicts(job_id,version,kind,detail_json,status,resolution,created_at) VALUES(?,?,?,?,?,?,?)",
      (job_id, version, kind, json.dumps(detail), status, resolution, now()))


def conflicts(job_id: str, version: int | None = None) -> list[dict]:
    if version is None:
        rows = q("SELECT * FROM conflicts WHERE job_id=? ORDER BY id", (job_id,))
    else:
        rows = q("SELECT * FROM conflicts WHERE job_id=? AND version=? ORDER BY id", (job_id, version))
    for r in rows:
        r["detail"] = json.loads(r.pop("detail_json"))
    return rows


def add_a2a_call(job_id: str, url: str, task_id: str | None, req: dict, resp: dict | None,
                 status: str, latency_ms: int, pid: int | None) -> None:
    x("""INSERT INTO a2a_calls(job_id,agent_url,task_id,request_json,response_json,status,latency_ms,specialist_pid,created_at)
         VALUES(?,?,?,?,?,?,?,?,?)""",
      (job_id, url, task_id, json.dumps(req, default=str), json.dumps(resp, default=str) if resp else None,
       status, latency_ms, pid, now()))


def a2a_calls(job_id: str) -> list[dict]:
    rows = q("SELECT * FROM a2a_calls WHERE job_id=? ORDER BY id", (job_id,))
    for r in rows:
        r["request"] = json.loads(r.pop("request_json") or "null")
        r["response"] = json.loads(r.pop("response_json") or "null")
    return rows


def add_revision(job_id: str, rnd: int, kind: str, summary: str) -> None:
    x("INSERT INTO revisions(job_id,round,kind,summary,created_at) VALUES(?,?,?,?,?)", (job_id, rnd, kind, summary, now()))


def revisions(job_id: str) -> list[dict]:
    return q("SELECT * FROM revisions WHERE job_id=? ORDER BY id", (job_id,))


# ------------------------------------------------------ approvals / final
def add_approval(job_id: str, status: str, reviewer: str, comments: str, version: int, chash: str,
                 remove_flagged: bool) -> int:
    return x("""INSERT INTO approvals(job_id,status,reviewer,comments,content_version,content_hash,remove_flagged,decided_at)
                VALUES(?,?,?,?,?,?,?,?)""",
             (job_id, status, reviewer, comments, version, chash, int(remove_flagged), now()))


def latest_approval(job_id: str) -> dict | None:
    return q1("SELECT * FROM approvals WHERE job_id=? ORDER BY id DESC LIMIT 1", (job_id,))


def approvals(job_id: str) -> list[dict]:
    return q("SELECT * FROM approvals WHERE job_id=? ORDER BY id", (job_id,))


def insert_final_output(job_id: str, version: int, chash: str, notes: dict, quiz: dict, plan: dict | None = None) -> None:
    # The SQL trigger raises sqlite3.IntegrityError if the latest approval doesn't match.
    x("""INSERT INTO final_outputs(job_id,content_version,content_hash,notes_json,quiz_json,plan_json,finalized_at)
         VALUES(?,?,?,?,?,?,?)""", (job_id, version, chash, json.dumps(notes), json.dumps(quiz), json.dumps(plan or {}), now()))


def final_output(job_id: str) -> dict | None:
    return _ver(q1("SELECT *, content_version AS version FROM final_outputs WHERE job_id=?", (job_id,)))


def mark_stored(job_id: str, path: str) -> None:
    x("UPDATE final_outputs SET stored_path=?, stored_at=? WHERE job_id=?", (path, now(), job_id))


# ------------------------------------------------------ deliveries
def add_delivery(job_id: str, recipient: str, token: str) -> None:
    x("INSERT INTO deliveries(job_id,recipient,token,triggered_at) VALUES(?,?,?,?)", (job_id, recipient, token, now()))


def deliveries(job_id: str) -> list[dict]:
    return q("SELECT * FROM deliveries WHERE job_id=? ORDER BY id", (job_id,))


def latest_delivery(job_id: str) -> dict | None:
    return q1("SELECT * FROM deliveries WHERE job_id=? ORDER BY id DESC LIMIT 1", (job_id,))


def update_delivery_n8n(token: str, status: str, execution_id: str | None) -> None:
    x("UPDATE deliveries SET n8n_status=?, n8n_execution_id=? WHERE token=?", (status, execution_id, token))


def update_delivery_verified(token: str, verified: bool, message_id: str | None, detail: str) -> None:
    x("""UPDATE deliveries SET verified=?, verified_at=?, mailbox_message_id=?, verification_detail=? WHERE token=?""",
      (int(verified), now() if verified else None, message_id, detail, token))
