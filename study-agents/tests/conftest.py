import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import httpx
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


_TMP = tempfile.mkdtemp(prefix="studygen_test_")
SPEC_PORT, FAKE_PORT = free_port(), free_port()
os.environ.update({
    "DATA_DIR": _TMP, "EMBEDDING_PROVIDER": "hash", "MIN_RELEVANCE": "0.12", "API_KEY": "test-key",
    "A2A_SPECIALIST_URL": f"http://127.0.0.1:{SPEC_PORT}", "A2A_TOKEN": "tok", "SPECIALIST_PORT": str(SPEC_PORT),
    "N8N_WEBHOOK_BASE": f"http://127.0.0.1:{FAKE_PORT}/webhook", "MAILPIT_URL": f"http://127.0.0.1:{FAKE_PORT}",
    "VERIFY_TIMEOUT_SECONDS": "20", "TEST_INBOX": "inbox@example.test", "MAX_RESOLUTION_ATTEMPTS": "1",
    "LLM_MODEL": "ollama/stub", "MAX_REVISIONS": "2", "TOPIC_MIN_RELEVANCE": "0.15",
})

SPECIALIST_LAUNCHER = """
import json, re, sys, uvicorn
import specialist.llm as l
def fake(system, user):
    out = []
    for m in re.finditer(r"### (q\\d+)\\n(\\{.*?\\})\\nEVIDENCE:\\n(.*?)(?=\\n\\n### |\\Z)", user, re.S):
        qid, item, ev = m.group(1), json.loads(m.group(2)), m.group(3).lower()
        ans = [w for w in re.findall(r"[a-z0-9]+", item["answer"].lower()) if len(w) > 3]
        ok = ans and sum(w in ev for w in ans) / len(ans) >= 0.5
        out.append({"item_id": qid, "verdict": "correct" if ok else "unsupported", "confidence": 0.9, "rationale": "stub specialist", "suggested_answer": None})
    return json.dumps({"reviews": out})
l.call_llm = fake
uvicorn.run("specialist.server:app", host="127.0.0.1", port=int(sys.argv[1]), log_level="warning")
"""


@pytest.fixture(scope="session")
def specialist_proc():
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    p = subprocess.Popen([sys.executable, "-c", SPECIALIST_LAUNCHER, str(SPEC_PORT)], cwd=ROOT, env=env)
    for _ in range(60):
        try:
            if httpx.get(f"http://127.0.0.1:{SPEC_PORT}/health", timeout=1).status_code == 200:
                break
        except Exception:
            time.sleep(0.25)
    yield p
    p.terminate()


@pytest.fixture(scope="session")
def fake_n8n_mailpit():
    """TEST DOUBLE for n8n + Mailpit: accepts the deliver webhook and 'delivers' a message
    that Mailpit-style search API can then find. (Real n8n/Mailpit are used outside the unit tests.)"""
    import uvicorn
    from fastapi import FastAPI, Request
    from app import db

    app = FastAPI()
    mailbox: list[dict] = []
    app.state.mailbox = mailbox

    @app.post("/webhook/study-deliver")
    async def deliver(req: Request):
        body = await req.json()
        fo = db.final_output(body["job_id"])
        mailbox.append({"ID": f"m{len(mailbox)}", "Subject": f"[StudyGen] {body['title']} {body['token']}",
                        "To": [{"Address": body["recipient"]}], "Text": f"hash: {fo['content_hash']}", "HTML": ""})
        return {"ok": True}

    @app.get("/api/v1/search")
    def search(query: str):
        tok = query.split('"')[1]
        return {"messages": [m for m in mailbox if tok in m["Subject"]]}

    @app.get("/api/v1/message/{mid}")
    def msg(mid: str):
        return next(m for m in mailbox if m["ID"] == mid)

    srv = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=FAKE_PORT, log_level="warning"))
    t = threading.Thread(target=srv.run, daemon=True)
    t.start()
    time.sleep(1)
    yield app
    srv.should_exit = True
