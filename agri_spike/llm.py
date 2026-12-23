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


GROQ_DEFAULT_MODEL = "openai/gpt-oss-120b"
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"


class GroqBackend:
    """Open-weight models hosted by Groq (https://console.groq.com), with strict JSON-schema output.

    Has a free tier with no card (limits per minute and per day; see your account's
    limits page). Reads the key from the GROQ_API_KEY environment variable. Rate-limit
    replies (429) are waited out using the server's retry-after hint.
    """

    NAME, KEY_ENV, KEY_PAGE = "Groq", "GROQ_API_KEY", "https://console.groq.com/keys"
    MAX_ATTEMPTS = 6

    def __init__(self, model: str = GROQ_DEFAULT_MODEL, url: str = GROQ_URL, timeout: int = 120, seed: int = 42,
                 reasoning_effort: str = "low", max_wait: float = 120.0, min_interval: float = 0.0):
        import os

        import requests

        self._requests = requests
        import re

        # Keys copied from a web page can carry invisible characters (e.g. zero-width spaces).
        self.key = re.sub(r"[^\x21-\x7E]", "", os.environ.get(self.KEY_ENV, "")).strip('"')
        if not self.key:
            raise RuntimeError(f"{self.KEY_ENV} is not set. Create a key at {self.KEY_PAGE}, then in "
                               f"PowerShell run:  $env:{self.KEY_ENV} = \"<your key>\"")
        self.model, self.url, self.timeout, self.seed = model, url, timeout, seed
        self.reasoning_effort, self.max_wait = reasoning_effort, max_wait
        self.min_interval, self._last_call = min_interval, 0.0

    def _body(self, system: str, user: str, schema: dict) -> dict:
        return {"model": self.model, "temperature": 0, "seed": self.seed, "max_completion_tokens": 4000,
                "reasoning_effort": self.reasoning_effort, "include_reasoning": False,
                "response_format": {"type": "json_schema",
                                    "json_schema": {"name": "verdict", "strict": True, "schema": schema}},
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}

    def _is_daily_limit(self, text: str) -> bool:
        text = text.lower()
        return "per day" in text or "tpd" in text or "rpd" in text

    def _endpoint(self) -> str:
        return self.url

    def _headers(self) -> dict:
        return {"Authorization": f"Bearer {self.key}", "Content-Type": "application/json"}

    def _content(self, reply: dict) -> str:
        return reply["choices"][0]["message"]["content"]

    def _retry_after(self, r, attempt: int) -> float:
        return float(r.headers.get("retry-after", 10 * (attempt + 1)))

    def complete_json(self, system: str, user: str, schema: dict) -> dict | None:
        """One answer. At temperature 0 a fixed seed repeats the same broken output, so an
        unreadable answer is retried once with the next seed. The seed is not part of the
        cache key, so answers cached before this retry existed stay valid."""
        result = self._complete_once(system, user, schema)
        if result is _UNREADABLE:
            base = self.seed
            self.seed = base + 1
            try:
                result = self._complete_once(system, user, schema)
            finally:
                self.seed = base
        return None if result is _UNREADABLE else result

    def _complete_once(self, system: str, user: str, schema: dict):
        import time

        requests, name = self._requests, self.NAME
        body, headers, url = self._body(system, user, schema), self._headers(), self._endpoint()
        for attempt in range(self.MAX_ATTEMPTS):
            pause = self._last_call + self.min_interval - time.monotonic()
            if pause > 0:  # stay under a requests-per-minute limit instead of hitting 429s
                time.sleep(pause)
            self._last_call = time.monotonic()
            try:
                r = requests.post(url, json=body, headers=headers, timeout=self.timeout)
            except requests.RequestException as exc:
                log.warning("%s request failed: %s", name, exc)
                return None
            if r.status_code == 429:
                if self._is_daily_limit(r.text):
                    raise RuntimeError(f"{name} usage limit reached; answers so far are cached. Rerun later "
                                       f"with the same --out. ({r.text[:200]})")
                wait = min(self._retry_after(r, attempt), self.max_wait)
                log.info("%s rate limit; waiting %.0f s", name, wait)
                time.sleep(wait)
                continue
            if r.status_code in (500, 502, 503, 504) and attempt < self.MAX_ATTEMPTS - 1:
                # The service is busy ("high demand"): wait and try again instead of skipping the week.
                wait = min(self._retry_after(r, attempt), self.max_wait)
                log.info("%s busy (%s); waiting %.0f s", name, r.status_code, wait)
                time.sleep(wait)
                continue
            break
        if r.status_code in (401, 403):
            raise RuntimeError(f"{name} rejected the API key ({r.status_code}). Check {self.KEY_ENV}.")
        if r.status_code == 404:
            raise RuntimeError(f"{name} has no model '{self.model}'.")
        if not r.ok:
            log.warning("%s error %s: %s", name, r.status_code, r.text[:200])
            return None
        try:
            result = json.loads(self._content(r.json()))
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            log.warning("%s returned unreadable JSON (seed %s): %s", name, self.seed, exc)
            return _UNREADABLE
        return _validated(result, schema)


_UNREADABLE = object()  # marker: the service answered, but not with parseable JSON


class OfflineBackend:
    """Makes no calls: behind a CachedBackend it replays saved answers only (--llm-offline)."""

    def complete_json(self, system: str, user: str, schema: dict) -> dict | None:
        return None

GEMINI_DEFAULT_MODEL = "gemini-3.1-flash-lite"
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"


class GeminiBackend(GroqBackend):
    """Google Gemini models (https://aistudio.google.com), with JSON-schema output.

    The free tier needs no card; limits are per minute and per day and are shown on
    AI Studio's Rate Limit page. Calls are spaced ``min_interval`` seconds apart to stay
    under the per-minute limit; the daily limit stops the run cleanly. Reads the key
    from GEMINI_API_KEY.
    """

    NAME, KEY_ENV, KEY_PAGE = "Gemini", "GEMINI_API_KEY", "https://aistudio.google.com/api-keys"
    MAX_ATTEMPTS = 8

    def __init__(self, model: str = GEMINI_DEFAULT_MODEL, url: str = GEMINI_URL, timeout: int = 120,
                 seed: int = 42, max_wait: float = 120.0, min_interval: float = 5.0):
        super().__init__(model=model, url=url, timeout=timeout, seed=seed, max_wait=max_wait,
                         min_interval=min_interval)

    def _endpoint(self) -> str:
        return self.url.format(model=self.model)

    def _headers(self) -> dict:
        return {"x-goog-api-key": self.key, "Content-Type": "application/json"}

    def _body(self, system: str, user: str, schema: dict) -> dict:
        return {"systemInstruction": {"parts": [{"text": system}]},
                "contents": [{"role": "user", "parts": [{"text": user}]}],
                "generationConfig": {"temperature": 0, "seed": self.seed, "maxOutputTokens": 2000,
                                     "responseMimeType": "application/json", "responseJsonSchema": schema}}

    def _content(self, reply: dict) -> str:
        parts = reply["candidates"][0]["content"]["parts"]
        return "".join(p.get("text", "") for p in parts if not p.get("thought"))

    def _is_daily_limit(self, text: str) -> bool:
        return "perday" in text.lower().replace(" ", "").replace("_", "")

    def _retry_after(self, r, attempt: int) -> float:
        import re

        match = re.search(r'"retryDelay":\s*"(\d+(?:\.\d+)?)s"', r.text)
        return float(match.group(1)) + 1 if match else 10.0 * (attempt + 1)


MISTRAL_DEFAULT_MODEL = "mistral-large-latest"
MISTRAL_URL = "https://api.mistral.ai/v1/chat/completions"


class MistralBackend(GroqBackend):
    """Mistral models (https://console.mistral.ai), with strict JSON-schema output.

    The free "Experiment" plan needs no card (phone check only). Its main limit is
    requests per minute, so calls are spaced ``min_interval`` seconds apart (31 s fits
    2 a minute). Reads the key from the MISTRAL_API_KEY environment variable.
    """

    NAME, KEY_ENV, KEY_PAGE = "Mistral", "MISTRAL_API_KEY", "https://console.mistral.ai/api-keys"
    MAX_ATTEMPTS = 10

    def __init__(self, model: str = MISTRAL_DEFAULT_MODEL, url: str = MISTRAL_URL, timeout: int = 120,
                 seed: int = 42, max_wait: float = 120.0, min_interval: float = 31.0):
        super().__init__(model=model, url=url, timeout=timeout, seed=seed, max_wait=max_wait,
                         min_interval=min_interval)

    def _body(self, system: str, user: str, schema: dict) -> dict:
        return {"model": self.model, "temperature": 0, "random_seed": self.seed, "max_tokens": 2000,
                "response_format": {"type": "json_schema",
                                    "json_schema": {"name": "verdict", "strict": True, "schema": schema}},
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}

    def _is_daily_limit(self, text: str) -> bool:
        text = text.lower()
        return "month" in text or "quota" in text


def _validated(result, schema: dict) -> dict | None:
    """Small models occasionally drift from the schema: check keys and clamp scores to [0, 1]."""
    if not isinstance(result, dict) or not all(k in result for k in schema.get("required", [])):
        log.warning("LLM answer is missing required fields")
        return None
    for key in ("risk_score", "confidence"):
        if key not in result:
            continue  # schemas without these fields (e.g. the ReAct step schema)
        try:
            result[key] = min(1.0, max(0.0, float(result[key])))
        except (TypeError, ValueError):
            log.warning("LLM answer has a non-numeric %s", key)
            return None
    if "discounted_claims" in schema.get("properties", {}) and not isinstance(result.get("discounted_claims"), list):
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
