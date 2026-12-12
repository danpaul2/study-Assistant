"""Runs / resumes the LangGraph workflow in background threads; the checkpoint DB makes pauses durable."""
from __future__ import annotations

import logging
import sqlite3
import threading
import traceback

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from app import db
from app.config import get_settings
from app.workflow.graph import build_graph

log = logging.getLogger("studygen.runner")
_graph = None
_lock = threading.Lock()
_job_locks: dict[str, threading.Lock] = {}


def get_graph():
    global _graph
    with _lock:
        if _graph is None:
            conn = sqlite3.connect(get_settings().checkpoint_path, check_same_thread=False)
            _graph = build_graph(SqliteSaver(conn))
        return _graph


def reset_graph():  # tests
    global _graph
    _graph = None


def _cfg(job_id: str) -> dict:
    # one LangGraph thread per run attempt, so a failed job can be re-run cleanly
    attempt = sum(1 for e in db.events(job_id) if e["message"] == "workflow started")
    return {"configurable": {"thread_id": f"{job_id}-{attempt}"}, "recursion_limit": 80}


def _run(job_id: str, payload) -> None:
    lock = _job_locks.setdefault(job_id, threading.Lock())
    with lock:
        try:
            get_graph().invoke(payload, _cfg(job_id))
        except Exception as e:  # noqa
            log.error("workflow failed for %s: %s\n%s", job_id, e, traceback.format_exc())
            db.set_job_status(job_id, "failed", str(e)[:1000])
            db.log_event(job_id, "runner", f"workflow failed: {e}", level="error")


def start(job_id: str, background: bool = True) -> None:
    job = db.get_job(job_id)
    payload = {"job_id": job_id, "options": job["options"]}
    db.set_job_status(job_id, "running")
    db.log_event(job_id, "runner", "workflow started")
    if background:
        threading.Thread(target=_run, args=(job_id, payload), daemon=True).start()
    else:
        _run(job_id, payload)


def resume(job_id: str, decision: dict, background: bool = True) -> None:
    payload = Command(resume=decision)
    if background:
        threading.Thread(target=_run, args=(job_id, payload), daemon=True).start()
    else:
        _run(job_id, payload)
