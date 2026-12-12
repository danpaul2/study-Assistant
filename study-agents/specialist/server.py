"""Independent external specialist agent speaking the A2A protocol (JSON-RPC 2.0 over HTTP).

Run as its own process:   uvicorn specialist.server:app --port 9100

Endpoints
  GET  /.well-known/agent-card.json   (also /.well-known/agent.json)   -> Agent Card
  POST /                                JSON-RPC: message/send, tasks/get, tasks/cancel(not supported)
"""
from __future__ import annotations

import json
import logging
import os
import socket
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from specialist import llm
from specialist.llm import model_name

LOG_DIR = Path(__file__).parent / "logs"
LOG_DIR.mkdir(exist_ok=True)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                    handlers=[logging.StreamHandler(), logging.FileHandler(LOG_DIR / "specialist.log")])
log = logging.getLogger("specialist")

PORT = int(os.getenv("SPECIALIST_PORT", "9100"))
TOKEN = os.getenv("A2A_TOKEN", "")
TASKS: dict[str, dict] = {}

app = FastAPI(title="Study QA Specialist (A2A)")

SYSTEM = (
    "You are an independent subject-matter examiner. You receive quiz items, each with EVIDENCE passages taken "
    "from the course material. Judge every item ONLY against its evidence (not general knowledge).\n"
    "Verdicts: correct (evidence clearly supports question, answer and explanation) | incorrect (evidence contradicts "
    "the stated answer) | unsupported (evidence does not contain the needed information) | ambiguous (more than one "
    "defensible answer, or unclear wording).\n"
    "Reply ONLY with JSON: {\"reviews\": [{\"item_id\": str, \"verdict\": \"correct|incorrect|unsupported|ambiguous\", "
    "\"confidence\": number 0-1, \"rationale\": str, \"suggested_answer\": str|null}]}")


def card() -> dict:
    return {
        "protocolVersion": "0.3.0",
        "name": "Independent QA Specialist",
        "description": "Independently reviews quiz questions and answers against supplied source evidence.",
        "url": f"http://localhost:{PORT}/",
        "preferredTransport": "JSONRPC",
        "version": "1.0.0",
        "capabilities": {"streaming": False, "pushNotifications": False, "stateTransitionHistory": False},
        "defaultInputModes": ["application/json", "text/plain"],
        "defaultOutputModes": ["application/json"],
        "skills": [{
            "id": "review_qa", "name": "Review questions & answers",
            "description": "Given quiz items + evidence passages, returns correct/incorrect/unsupported/ambiguous verdicts.",
            "tags": ["quiz", "verification", "education"],
            "examples": ["Review these 5 MCQs against the evidence"],
        }],
    }


@app.get("/health")
def health():
    return {"status": "ok", "pid": os.getpid(), "model": model_name()}


@app.get("/.well-known/agent-card.json")
@app.get("/.well-known/agent.json")
def agent_card():
    return card()


def _rpc_error(rid, code, message):
    return JSONResponse({"jsonrpc": "2.0", "id": rid, "error": {"code": code, "message": message}})


def _extract_items(message: dict) -> list[dict]:
    for part in message.get("parts", []):
        if part.get("kind") == "data" and part["data"].get("skill") == "review_qa":
            return part["data"].get("items", [])
    return []


def _parse_json(text: str):
    t = text.strip()
    if t.startswith("```"):
        t = t.strip("`")
        t = t[t.find("{"):]
    s, e = t.find("{"), t.rfind("}")
    return json.loads(t[s:e + 1])


def run_review(items: list[dict]) -> list[dict]:
    blocks = []
    for it in items:
        ev = "\n".join(f"[{e['sid']}] ({e.get('citation', '')}) {e['text']}" for e in it.get("evidence", []))
        view = {k: it.get(k) for k in ("item_id", "type", "question", "options", "answer", "explanation")}
        blocks.append(f"### {it['item_id']}\n{json.dumps(view)}\nEVIDENCE:\n{ev}")
    user = "Review these items:\n\n" + "\n\n".join(blocks)
    last_err = None
    for attempt in range(3):
        try:
            raw = llm.call_llm(SYSTEM, user + ("\n\nReturn ONLY valid JSON." if attempt else ""))
            data = _parse_json(raw)
            reviews = data["reviews"]
            allowed = {"correct", "incorrect", "unsupported", "ambiguous"}
            for r in reviews:
                r["verdict"] = r.get("verdict") if r.get("verdict") in allowed else "ambiguous"
                r["confidence"] = float(r.get("confidence", 0.5))
            return reviews
        except Exception as e:  # noqa
            last_err = e
            log.warning("specialist LLM attempt %s failed: %s", attempt + 1, e)
    raise RuntimeError(f"specialist could not produce a review: {last_err}")


@app.post("/")
async def rpc(request: Request):
    if TOKEN and request.headers.get("authorization", "") != f"Bearer {TOKEN}":
        return JSONResponse({"jsonrpc": "2.0", "id": None, "error": {"code": -32001, "message": "unauthorized"}}, status_code=401)
    try:
        body = await request.json()
    except Exception:
        return _rpc_error(None, -32700, "parse error")
    rid, method, params = body.get("id"), body.get("method"), body.get("params", {}) or {}
    log.info("A2A request id=%s method=%s from=%s", rid, method, request.client.host if request.client else "?")

    if method == "message/send":
        msg = params.get("message", {})
        items = _extract_items(msg)
        task_id, ctx = uuid.uuid4().hex, msg.get("contextId") or uuid.uuid4().hex
        if not items:
            return _rpc_error(rid, -32602, "no review_qa data part with items")
        t0 = time.time()
        try:
            reviews = run_review(items)
            state, parts = "completed", [{"kind": "data", "data": {
                "reviews": reviews,
                "served_by": {"pid": os.getpid(), "host": socket.gethostname(), "model": model_name(),
                              "items_reviewed": len(items), "seconds": round(time.time() - t0, 2)}}}]
            status_msg = None
        except Exception as e:  # noqa
            state, parts, status_msg = "failed", [], str(e)
        task = {
            "kind": "task", "id": task_id, "contextId": ctx,
            "status": {"state": state, "timestamp": datetime.now(timezone.utc).isoformat(),
                       **({"message": {"kind": "message", "role": "agent", "messageId": uuid.uuid4().hex,
                                       "parts": [{"kind": "text", "text": status_msg}]}} if status_msg else {})},
            "artifacts": [{"artifactId": uuid.uuid4().hex, "name": "qa_review", "parts": parts}] if parts else [],
            "history": [msg],
        }
        TASKS[task_id] = task
        log.info("A2A task %s -> %s (%s items)", task_id, state, len(items))
        return JSONResponse({"jsonrpc": "2.0", "id": rid, "result": task})

    if method == "tasks/get":
        t = TASKS.get(params.get("id"))
        return JSONResponse({"jsonrpc": "2.0", "id": rid, "result": t}) if t else _rpc_error(rid, -32001, "task not found")
    if method == "tasks/cancel":
        return _rpc_error(rid, -32002, "task not cancelable")
    return _rpc_error(rid, -32601, f"method not found: {method}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("specialist.server:app", host="0.0.0.0", port=PORT)
