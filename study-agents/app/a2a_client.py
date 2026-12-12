"""Minimal A2A (Agent2Agent) JSON-RPC 2.0 client: discovers the Agent Card, sends `message/send`,
and polls `tasks/get` if the remote task is not finished."""
from __future__ import annotations

import time
import uuid

import httpx
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from app.config import get_settings


class A2AError(RuntimeError):
    pass


def _headers() -> dict:
    t = get_settings().a2a_token
    return {"Authorization": f"Bearer {t}"} if t else {}


@retry(retry=retry_if_exception_type((httpx.ConnectError, httpx.ReadTimeout, httpx.RemoteProtocolError)),
       stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=8), reraise=True)
def fetch_agent_card(base: str | None = None) -> dict:
    base = (base or get_settings().a2a_specialist_url).rstrip("/")
    last = None
    for path in ("/.well-known/agent-card.json", "/.well-known/agent.json"):
        r = httpx.get(base + path, timeout=10)
        if r.status_code == 200:
            return r.json()
        last = r.status_code
    raise A2AError(f"agent card not found at {base} (last status {last})")


def _rpc(url: str, method: str, params: dict, timeout: float) -> dict:
    body = {"jsonrpc": "2.0", "id": uuid.uuid4().hex, "method": method, "params": params}
    r = httpx.post(url, json=body, headers=_headers(), timeout=timeout)
    r.raise_for_status()
    data = r.json()
    if "error" in data:
        raise A2AError(f"{method} failed: {data['error']}")
    return data["result"]


@retry(retry=retry_if_exception_type((httpx.ConnectError, httpx.ReadTimeout, httpx.RemoteProtocolError)),
       stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=8), reraise=True)
def send_review_request(items: list[dict], context_id: str | None = None, timeout: float = 600) -> dict:
    """Returns {"reviews": [...], "served_by": {...}, "task_id": str, "agent": card, "raw": task}."""
    card = fetch_agent_card()
    msg = {
        "role": "user", "messageId": uuid.uuid4().hex, "kind": "message",
        **({"contextId": context_id} if context_id else {}),
        "parts": [
            {"kind": "text", "text": "Independently review these quiz questions and answers against the evidence."},
            {"kind": "data", "data": {"skill": "review_qa", "items": items}},
        ],
    }
    result = _rpc(card["url"], "message/send", {"message": msg, "configuration": {"blocking": True}}, timeout)
    deadline = time.time() + timeout
    while result.get("kind") == "task" and result["status"]["state"] in ("submitted", "working"):
        if time.time() > deadline:
            raise A2AError("specialist task timed out")
        time.sleep(2)
        result = _rpc(card["url"], "tasks/get", {"id": result["id"]}, 30)
    if result.get("kind") != "task" or result["status"]["state"] != "completed":
        raise A2AError(f"specialist task not completed: {result.get('status')}")
    data = {}
    for art in result.get("artifacts", []):
        for part in art.get("parts", []):
            if part.get("kind") == "data":
                data = part["data"]
    return {"reviews": data.get("reviews", []), "served_by": data.get("served_by", {}),
            "task_id": result["id"], "agent": {"name": card.get("name"), "url": card["url"]}, "raw": result}
