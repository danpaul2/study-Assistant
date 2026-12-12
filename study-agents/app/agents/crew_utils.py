"""Shared CrewAI helpers: LLM construction, kickoff with retries, JSON-enforcing runner."""
from __future__ import annotations

import logging

from crewai import LLM, Crew
from tenacity import retry, stop_after_attempt, wait_exponential

from app.config import get_settings
from app.util import extract_json

log = logging.getLogger("studygen.crew")


def build_llm() -> LLM:
    s = get_settings()
    kw = {"model": s.llm_model, "temperature": s.llm_temperature}
    if s.llm_base_url and s.llm_model.startswith(("ollama", "openai_compatible", "hosted_vllm")):
        kw["base_url"] = s.llm_base_url
    if s.llm_api_key:
        kw["api_key"] = s.llm_api_key
    return LLM(**kw)


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=2, min=2, max=20), reraise=True)
def kickoff_text(crew: Crew) -> str:
    """Run a crew and return the raw text of its LAST task. Retries on transient LLM/API errors.
    (Tests monkeypatch this function.)"""
    out = crew.kickoff()
    return getattr(out, "raw", None) or str(out)


def run_json(make_crew, parse_retries: int = 2):
    """make_crew(extra_instruction: str) -> Crew. Re-runs with a stricter instruction on invalid JSON."""
    extra, last = "", None
    for attempt in range(parse_retries + 1):
        raw = kickoff_text(make_crew(extra))
        try:
            return extract_json(raw)
        except ValueError as e:
            last = e
            log.warning("invalid JSON from crew (attempt %s): %s", attempt + 1, e)
            extra = ("\n\nYOUR PREVIOUS ANSWER WAS NOT VALID JSON. Reply with ONLY one valid JSON "
                     "object, no markdown fences, no commentary.")
    raise RuntimeError(f"crew did not return valid JSON after {parse_retries + 1} attempts: {last}")
