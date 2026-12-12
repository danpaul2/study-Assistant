import os

import httpx

from tests.conftest import SPEC_PORT


def test_agent_card_and_jsonrpc_roundtrip(specialist_proc):
    base = f"http://127.0.0.1:{SPEC_PORT}"
    card = httpx.get(f"{base}/.well-known/agent-card.json").json()
    assert card["skills"][0]["id"] == "review_qa" and card["protocolVersion"]
    item = {"item_id": "q1", "type": "short_answer", "question": "What is a PCB?", "options": [], "answer": "process control block",
            "explanation": "", "evidence": [{"sid": "S1", "citation": "x", "text": "The PCB (process control block) stores process state."}]}
    body = {"jsonrpc": "2.0", "id": 1, "method": "message/send",
            "params": {"message": {"role": "user", "messageId": "m", "parts": [{"kind": "data", "data": {"skill": "review_qa", "items": [item]}}]}}}
    assert httpx.post(base + "/", json=body).status_code == 401          # token required
    r = httpx.post(base + "/", json=body, headers={"Authorization": "Bearer tok"}).json()["result"]
    assert r["status"]["state"] == "completed"
    assert r["artifacts"][0]["parts"][0]["data"]["served_by"]["pid"] != os.getpid()
    got = httpx.post(base + "/", json={"jsonrpc": "2.0", "id": 2, "method": "tasks/get", "params": {"id": r["id"]}},
                     headers={"Authorization": "Bearer tok"}).json()["result"]
    assert got["id"] == r["id"]


def test_client_reports_unreachable_specialist(monkeypatch):
    from app import a2a_client
    from app.config import get_settings
    monkeypatch.setattr(get_settings(), "a2a_specialist_url", "http://127.0.0.1:9")
    monkeypatch.setattr("tenacity.nap.time.sleep", lambda s: None)
    try:
        a2a_client.send_review_request([{"item_id": "q1"}])
        assert False
    except Exception as e:
        assert isinstance(e, (httpx.ConnectError, httpx.TransportError))
