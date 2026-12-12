from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def content_hash(notes: dict, quiz: dict, plan: dict | None = None) -> str:
    payload = {"notes": notes, "quiz": quiz}
    if plan:                       # packages without a plan keep their original hash
        payload["plan"] = plan
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def extract_json(text: str):
    """Pull the first JSON object/array out of an LLM reply (handles ``` fences and chatter)."""
    if text is None:
        raise ValueError("empty LLM output")
    t = text.strip()
    t = re.sub(r"^```(?:json)?\s*", "", t)
    t = re.sub(r"\s*```$", "", t)
    try:
        return json.loads(t)
    except Exception:
        pass
    for opener, closer in (("{", "}"), ("[", "]")):
        start = t.find(opener)
        while start != -1:
            depth, in_str, esc = 0, False, False
            for i in range(start, len(t)):
                c = t[i]
                if in_str:
                    if esc:
                        esc = False
                    elif c == "\\":
                        esc = True
                    elif c == '"':
                        in_str = False
                    continue
                if c == '"':
                    in_str = True
                elif c == opener:
                    depth += 1
                elif c == closer:
                    depth -= 1
                    if depth == 0:
                        try:
                            return json.loads(t[start : i + 1])
                        except Exception:
                            break
            start = t.find(opener, start + 1)
    raise ValueError(f"no valid JSON found in LLM output: {t[:200]!r}")


_WORD = re.compile(r"[a-z0-9]+")


def tokens(s: str) -> list[str]:
    return _WORD.findall((s or "").lower())


def normalize(s: str) -> str:
    return " ".join(tokens(s))
