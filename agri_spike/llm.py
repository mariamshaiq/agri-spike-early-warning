"""Optional LLM backend for the agent layer, with an on-disk response cache (Sec 7)."""
from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Protocol

log = logging.getLogger(__name__)

DEFAULT_MODEL = "claude-opus-5-5"

VERDICT_SCHEMA = {
    "type": "object",
    "properties": {
        "risk_score": {"type": "number", "description": "Spike risk from 0 (none) to 1 (very high)"},
        "confidence": {"type": "number", "description": "Confidence in the assessment from 0 to 1"},
        "rationale": {"type": "string", "description": "Two sentences at most, citing the evidence used"},
        "discounted_claims": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["risk_score", "confidence", "rationale", "discounted_claims"],
    "additionalProperties": False,
}


class LLMBackend(Protocol):
    def complete_json(self, system: str, user: str, schema: dict) -> dict | None:
        """Return the parsed JSON object, or None if no usable answer came back."""


class AnthropicBackend:
    """Claude through the official SDK, asking for schema-constrained JSON.

    Server-side refusal fallbacks are on. The rule-based result is used whenever
    this returns None, so a failed call never stops a run.
    """

    def __init__(self, model: str = DEFAULT_MODEL, effort: str = "low", max_tokens: int = 4000):
        import anthropic  # optional dependency

        self._anthropic = anthropic
        self.client = anthropic.Anthropic()
        self.model, self.effort, self.max_tokens = model, effort, max_tokens

    def complete_json(self, system: str, user: str, schema: dict) -> dict | None:
        api = self._anthropic
        try:
            response = self.client.beta.messages.create(
                model=self.model,
                max_tokens=self.max_tokens,
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
                output_config={"effort": self.effort, "format": {"type": "json_schema", "schema": schema}},
                system=system,
                messages=[{"role": "user", "content": user}],
            )
        except api.AuthenticationError:
            raise  # every later call would fail the same way
        except api.RateLimitError as exc:
            log.warning("LLM rate limited after SDK retries: %s", exc)
            return None
        except api.APIStatusError as exc:
            log.warning("LLM API error %s: %s", exc.status_code, exc.message)
            return None
        except api.APIConnectionError as exc:
            log.warning("LLM connection failed: %s", exc)
            return None
        if response.stop_reason != "end_turn":
            log.warning("LLM stopped with %s", response.stop_reason)
            return None
        text = next((b.text for b in response.content if b.type == "text"), None)
        return json.loads(text) if text else None


OLLAMA_DEFAULT_MODEL = "qwen2.5:3b"
OLLAMA_URL = "http://127.0.0.1:11434"


class OllamaBackend:
    """A free local model served by Ollama (https://ollama.com), asked for schema-constrained JSON.

    Runs on the user's own machine, so results are reproducible and nothing leaves
    the computer. Temperature 0 and a fixed seed keep answers stable between runs.
    """

    def __init__(self, model: str = OLLAMA_DEFAULT_MODEL, url: str = OLLAMA_URL, timeout: int = 600,
                 seed: int = 42):
        import requests

        self._requests = requests
        self.model, self.url, self.timeout, self.seed = model, url.rstrip("/"), timeout, seed
        try:
            requests.get(f"{self.url}/api/version", timeout=5).raise_for_status()
        except requests.RequestException as exc:
            raise RuntimeError(f"Ollama is not reachable at {self.url}. Start the Ollama app, "
                               f"then run: ollama pull {model}") from exc

    def complete_json(self, system: str, user: str, schema: dict) -> dict | None:
        requests = self._requests
        try:
            r = requests.post(f"{self.url}/api/chat", timeout=self.timeout, json={
                "model": self.model, "stream": False, "format": schema,
                "options": {"temperature": 0, "seed": self.seed},
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            })
        except requests.RequestException as exc:
            log.warning("Ollama request failed: %s", exc)
            return None
        if r.status_code == 404:
            raise RuntimeError(f"Ollama has no model '{self.model}'. Run: ollama pull {self.model}")
        if not r.ok:
            log.warning("Ollama error %s: %s", r.status_code, r.text[:200])
            return None
        try:
            result = json.loads(r.json()["message"]["content"])
        except (KeyError, ValueError) as exc:
            log.warning("Ollama returned unreadable JSON: %s", exc)
            return None
        return _validated(result, schema)


def _validated(result, schema: dict) -> dict | None:
    """Small models occasionally drift from the schema: check keys and clamp scores to [0, 1]."""
    if not isinstance(result, dict) or not all(k in result for k in schema.get("required", [])):
        log.warning("LLM answer is missing required fields")
        return None
    for key in ("risk_score", "confidence"):
        try:
            result[key] = min(1.0, max(0.0, float(result[key])))
        except (TypeError, ValueError):
            log.warning("LLM answer has a non-numeric %s", key)
            return None
    if not isinstance(result.get("discounted_claims"), list):
        result["discounted_claims"] = []
    return result


class CachedBackend:
    """Replays earlier answers, keeping reruns stable and free (Sec 6, Sec 7)."""

    def __init__(self, backend: LLMBackend, cache_dir, model_tag: str = DEFAULT_MODEL):
        self.backend, self.model_tag = backend, model_tag
        self.dir = Path(cache_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.hits = self.misses = self.failures = 0

    def complete_json(self, system: str, user: str, schema: dict) -> dict | None:
        key = hashlib.sha256(json.dumps([self.model_tag, system, user, schema]).encode()).hexdigest()
        path = self.dir / f"{key}.json"
        if path.exists():
            self.hits += 1
            return json.loads(path.read_text(encoding="utf-8"))
        self.misses += 1
        result = self.backend.complete_json(system, user, schema)
        if result is None:
            self.failures += 1  # failures are not cached, so a rerun retries them
            return None
        path.write_text(json.dumps(result), encoding="utf-8")
        return result
