"""LLM access for the specialist. Deliberately independent from app/ (own env vars, own model)."""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / ".env")


def call_llm(system: str, user: str) -> str:
    import litellm
    model = os.getenv("SPECIALIST_MODEL") or os.getenv("LLM_MODEL", "ollama/llama3.1:8b")
    base = os.getenv("SPECIALIST_API_BASE") or (os.getenv("LLM_BASE_URL") if model.startswith("ollama") else None) or None
    key = os.getenv("SPECIALIST_API_KEY") or os.getenv("LLM_API_KEY") or None
    resp = litellm.completion(
        model=model, api_base=base, api_key=key, temperature=0.0, timeout=300,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
    return resp.choices[0].message.content


def model_name() -> str:
    return os.getenv("SPECIALIST_MODEL") or os.getenv("LLM_MODEL", "ollama/llama3.1:8b")
