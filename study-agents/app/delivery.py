"""n8n hand-off + INDEPENDENT email-receipt verification.

Proof of receipt comes from querying the destination mailbox (Mailpit REST API or IMAP) for the
unique token we put in the subject; the n8n send-node status is recorded but never trusted."""
from __future__ import annotations

import email
import imaplib
import logging
import threading
import time
import uuid
from email import policy

import httpx

from app import db
from app.config import get_settings

log = logging.getLogger("studygen.delivery")


def trigger_delivery(job_id: str) -> dict:
    s = get_settings()
    job = db.get_job(job_id)
    recipient = (job["options"].get("recipient") or s.test_inbox).strip()
    token = f"SG-{job_id}-{uuid.uuid4().hex[:6]}"
    db.add_delivery(job_id, recipient, token)
    payload = {"job_id": job_id, "token": token, "recipient": recipient, "title": job["title"]}
    url = f"{s.n8n_webhook_base.rstrip('/')}/{s.n8n_deliver_path}"
    try:
        r = httpx.post(url, json=payload, timeout=30)
        r.raise_for_status()
        db.log_event(job_id, "delivery", f"n8n delivery workflow triggered ({r.status_code})", data=payload)
    except Exception as e:  # noqa
        db.update_delivery_n8n(token, "trigger_failed", None)
        db.set_job_status(job_id, "delivery_failed", f"n8n trigger failed: {e}")
        db.log_event(job_id, "delivery", f"n8n trigger failed: {e}", level="error")
        return {"token": token, "triggered": False, "error": str(e)}
    threading.Thread(target=verify_receipt, args=(job_id, token), daemon=True).start()
    return {"token": token, "triggered": True}


# ------------------------------------------------------------------ mailbox checks
def _check_mailpit(token: str, recipient: str, chash: str) -> tuple[bool, str | None, str]:
    base = get_settings().mailpit_url.rstrip("/")
    r = httpx.get(f"{base}/api/v1/search", params={"query": f'subject:"{token}"'}, timeout=15)
    r.raise_for_status()
    msgs = r.json().get("messages", []) or []
    for m in msgs:
        tos = [t.get("Address", "").lower() for t in m.get("To", [])]
        if recipient.lower() not in tos:
            continue
        full = httpx.get(f"{base}/api/v1/message/{m['ID']}", timeout=15).json()
        body = (full.get("Text") or "") + (full.get("HTML") or "")
        if token in full.get("Subject", "") and chash in body:
            return True, m["ID"], f"found in Mailpit, to={recipient}, subject={full.get('Subject')!r}, content-hash matches approved output"
        return False, m["ID"], "message found but approved content hash missing from body"
    return False, None, f"no message with token in mailbox ({len(msgs)} candidates)"


def _check_imap(token: str, recipient: str, chash: str) -> tuple[bool, str | None, str]:
    s = get_settings()
    M = imaplib.IMAP4_SSL(s.imap_host)
    try:
        M.login(s.imap_user, s.imap_password)
        M.select(s.imap_folder, readonly=True)
        typ, data = M.search(None, "SUBJECT", f'"{token}"')
        ids = data[0].split() if typ == "OK" and data and data[0] else []
        for mid in ids:
            typ, md = M.fetch(mid, "(RFC822)")
            msg = email.message_from_bytes(md[0][1], policy=policy.default)
            body_part = msg.get_body(preferencelist=("html", "plain"))
            body = body_part.get_content() if body_part else ""
            if token in (msg["Subject"] or "") and chash in body:
                return True, mid.decode(), f"found via IMAP, to={msg['To']}, content-hash matches"
            return False, mid.decode(), "message found via IMAP but content hash missing"
        return False, None, "no message with token via IMAP"
    finally:
        try:
            M.logout()
        except Exception:  # noqa
            pass


def verify_once(job_id: str, token: str | None = None) -> dict:
    d = db.latest_delivery(job_id) if token is None else next(x for x in db.deliveries(job_id) if x["token"] == token)
    if not d:
        return {"verified": False, "detail": "no delivery recorded"}
    fo = db.final_output(job_id)
    chash = fo["content_hash"]
    fn = _check_imap if get_settings().mailbox_provider.lower() == "imap" else _check_mailpit
    ok, mid, detail = fn(d["token"], d["recipient"], chash)
    return {"verified": ok, "message_id": mid, "detail": detail, "token": d["token"]}


def verify_receipt(job_id: str, token: str) -> dict:
    """Poll the mailbox until the mail shows up or the timeout expires; record the result."""
    s = get_settings()
    deadline, res = time.time() + s.verify_timeout_seconds, {}
    while time.time() < deadline:
        try:
            res = verify_once(job_id, token)
            if res["verified"]:
                break
        except Exception as e:  # noqa
            res = {"verified": False, "detail": f"mailbox check error: {e}", "message_id": None}
        time.sleep(3)
    db.update_delivery_verified(token, bool(res.get("verified")), res.get("message_id"), res.get("detail", ""))
    if res.get("verified"):
        db.set_job_status(job_id, "delivered")
        db.log_event(job_id, "delivery", "EMAIL RECEIPT VERIFIED via mailbox API", data=res)
    else:
        db.set_job_status(job_id, "delivery_unverified", res.get("detail"))
        db.log_event(job_id, "delivery", "email NOT found in mailbox before timeout", level="error", data=res)
    return res
