"""llm_backends.py -- thin LLM adapters so extract_event.py is provider-independent.

    from llm_backends import make_backend
    backend = make_backend()            # provider from env LLM_PROVIDER (default: groq)

Providers
  groq       Groq Cloud chat-completions API (POST https://api.groq.com/openai/v1/chat/completions)
             in JSON mode (response_format json_object); stdlib only (urllib).
             Env: GROQ_API_KEY, optional GROQ_MODEL.  Free-tier TPM/TPD limits are tight:
             HTTP 429 is surfaced as LLMRateLimitError (with retry_after) and retried by extract_event.
  xai        Grok via the xAI Responses API (POST https://api.x.ai/v1/responses).
             Uses only the Python standard library (urllib) -> no extra package needed,
             which matters on PCs where application-control blocks compiled wheels.
             Env: XAI_API_KEY, optional GROK_MODEL.
  anthropic  Claude via the `anthropic` package (optional install).
             Env: ANTHROPIC_API_KEY, optional CLAUDE_MODEL.

Every backend exposes   backend.model   and
    backend.call(system: str, messages: list[{"role","content"}], tool: dict) -> LLMReply
where `tool` = {"name", "description", "input_schema"} and the model is forced to call it.
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Callable, Optional

DEFAULT_MODELS = {"groq": "openai/gpt-oss-20b", "xai": "grok-4.3", "anthropic": "claude-haiku-5-5"}
XAI_URL = "https://api.x.ai/v1/responses"
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"


@dataclass
class LLMReply:
    tool_input: Optional[dict]       # parsed arguments of the forced tool call (None if absent/invalid JSON)
    input_tokens: int = 0
    output_tokens: int = 0
    note: str = ""                   # why tool_input is None (shown back to the model on retry)


class LLMError(Exception):
    """Transient / request-level failure: extract_event retries."""


class LLMConfigError(LLMError):
    """Setup problem (missing or rejected key, missing package): retrying cannot help."""


class LLMRateLimitError(LLMError):
    """HTTP 429. `retry_after` = seconds the server asked us to wait (None if not given)."""

    def __init__(self, message: str, retry_after: Optional[float] = None) -> None:
        super().__init__(message)
        self.retry_after = retry_after


class LLMDailyLimitError(LLMRateLimitError):
    """HTTP 429 caused by a DAILY quota (Groq TPD / RPD). Waiting a few seconds cannot help:
    run_extraction stops cleanly and the next run resumes where it stopped."""


_DAILY_MARKERS = ("per day", "(tpd)", "(rpd)", "tokens per day", "requests per day")


def is_daily_limit(exc: "LLMRateLimitError") -> bool:
    """True if a 429 looks like a daily quota (message mentions per-day limits, or a long retry-after)."""
    if isinstance(exc, LLMDailyLimitError):
        return True
    msg = str(exc).lower()
    return any(m in msg for m in _DAILY_MARKERS) or (exc.retry_after is not None and exc.retry_after > 600)


def _retry_after(exc: "urllib.error.HTTPError") -> Optional[float]:
    try:
        value = exc.headers.get("retry-after") if exc.headers else None
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


# ----------------------------------------------------------------------------- xAI (Grok)
def _http_post_json(url: str, headers: dict, payload: dict, timeout: float = 90) -> dict:
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")[:500]
        if exc.code in (401, 403):
            raise LLMConfigError(f"HTTP {exc.code} (check the API key / account access): {body}") from exc
        if exc.code == 429:
            raise LLMRateLimitError(f"HTTP 429 rate limited: {body}", _retry_after(exc)) from exc
        raise LLMError(f"HTTP {exc.code}: {body}") from exc
    except urllib.error.URLError as exc:
        raise LLMError(f"network error: {exc.reason}") from exc


class XaiBackend:
    provider = "xai"

    def __init__(self, model: Optional[str] = None, api_key: Optional[str] = None,
                 post: Callable[..., dict] = _http_post_json) -> None:
        self.model = model or os.environ.get("GROK_MODEL") or DEFAULT_MODELS["xai"]
        self.api_key = api_key or os.environ.get("XAI_API_KEY")
        self._post = post

    def build_payload(self, system: str, messages: list[dict], tool: dict) -> dict:
        return {
            "model": self.model,
            "input": [{"role": "system", "content": system}, *messages],
            "tools": [{
                "type": "function",
                "name": tool["name"],
                "description": tool["description"],
                "parameters": tool["input_schema"],
            }],
            # "required" = must call a tool; with exactly one tool defined this forces it.
            "tool_choice": "required",
        }

    def call(self, system: str, messages: list[dict], tool: dict) -> LLMReply:
        if not self.api_key:
            raise LLMConfigError("XAI_API_KEY is not set")
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "User-Agent": "option5-extractor/1.0",
        }
        data = self._post(XAI_URL, headers, self.build_payload(system, messages, tool))
        if isinstance(data, dict) and data.get("error"):
            raise LLMError(f"API error: {data['error']}")

        usage = data.get("usage") or {}
        in_tok = usage.get("input_tokens", usage.get("prompt_tokens", 0)) or 0
        out_tok = usage.get("output_tokens", usage.get("completion_tokens", 0)) or 0

        for item in data.get("output") or []:
            if item.get("type") == "function_call" and item.get("name") == tool["name"]:
                args = item.get("arguments")
                if isinstance(args, dict):
                    return LLMReply(args, in_tok, out_tok)
                try:
                    parsed = json.loads(args or "")
                except json.JSONDecodeError as exc:
                    return LLMReply(None, in_tok, out_tok, note=f"tool arguments were not valid JSON: {exc}")
                if not isinstance(parsed, dict):
                    return LLMReply(None, in_tok, out_tok, note="tool arguments were not a JSON object")
                return LLMReply(parsed, in_tok, out_tok)
        return LLMReply(None, in_tok, out_tok, note=f"no call to {tool['name']} found in the response")


# ----------------------------------------------------------------------------- Groq Cloud
# Groq's documented, model-independent structured mode is JSON Object Mode (guarantees valid JSON,
# NOT schema compliance) -> we describe the keys in the prompt and validate with pydantic in
# extract_event (invalid -> error fed back -> retry). So no forced tool call is used here.
GROQ_JSON_SUFFIX = """

## Output channel for this deployment (overrides the "Output" section above)
Tool calling is NOT used here. Instead of calling `record_extraction`, reply with ONE JSON object
and nothing else (no markdown fences, no explanation) whose keys are exactly the tool arguments:
{
  "in_scope": true or false,
  "events": [
    {
      "supplier_id": string or null,
      "affected_skus": [string, ...],
      "delay_days": integer or null,
      "capacity_drop_pct": number between 0 and 1, or null,
      "cause": "port_congestion" | "weather" | "supplier_shutdown" | "strike" | "other" | null,
      "original_delivery_date": "YYYY-MM-DD" or null,
      "revised_delivery_date": "YYYY-MM-DD" or null
    }
  ],
  "evidence_doc_ids": [string, ...]
}
Out of scope -> {"in_scope": false, "events": [], "evidence_doc_ids": []}
If a later message says to "call the tool again" / fix the arguments, reply again with the corrected JSON object only.

Example (illustration only):
Alert: "Supplier S09 says a strike halts 40% of output, shipment of P2000 about 10 days late."
Output: {"in_scope": true, "events": [{"supplier_id": "S09", "affected_skus": ["P2000"], "delay_days": 10, "capacity_drop_pct": 0.4, "cause": "strike"}], "evidence_doc_ids": []}
"""


def _parse_json_object(text: str) -> tuple[Optional[dict], str]:
    """Parse a model reply into a dict. Tolerates ```json fences and text around the object."""
    text = (text or "").strip()
    if not text:
        return None, "the reply was empty (output may have been cut off by the token limit)"
    candidates = [text]
    if text.startswith("```"):
        candidates.append(text.strip("`").removeprefix("json").strip())
    if "{" in text and "}" in text:
        candidates.append(text[text.index("{"): text.rindex("}") + 1])
    last_err = ""
    for cand in candidates:
        try:
            parsed = json.loads(cand)
        except json.JSONDecodeError as exc:
            last_err = str(exc)
            continue
        if isinstance(parsed, dict):
            return parsed, ""
        last_err = "top-level JSON value was not an object"
    return None, f"the reply was not a valid JSON object: {last_err}"


class GroqBackend:
    provider = "groq"

    def __init__(self, model: Optional[str] = None, api_key: Optional[str] = None,
                 post: Callable[..., dict] = _http_post_json, max_tokens: int = 1500) -> None:
        self.model = model or os.environ.get("GROQ_MODEL") or DEFAULT_MODELS["groq"]
        self.api_key = api_key or os.environ.get("GROQ_API_KEY")
        self.max_tokens = max_tokens
        self._post = post

    def build_payload(self, system: str, messages: list[dict]) -> dict:
        return {
            "model": self.model,
            "messages": [{"role": "system", "content": system + GROQ_JSON_SUFFIX}, *messages],
            "temperature": 0,
            "max_completion_tokens": self.max_tokens,
            "response_format": {"type": "json_object"},
        }

    def call(self, system: str, messages: list[dict], tool: dict) -> LLMReply:
        if not self.api_key:
            raise LLMConfigError("GROQ_API_KEY is not set")
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "User-Agent": "option5-extractor/1.0",   # urllib's default UA is often blocked by Cloudflare
        }
        data = self._post(GROQ_URL, headers, self.build_payload(system, messages))
        if isinstance(data, dict) and data.get("error"):
            raise LLMError(f"API error: {data['error']}")

        usage = data.get("usage") or {}
        in_tok = usage.get("prompt_tokens", 0) or 0
        out_tok = usage.get("completion_tokens", 0) or 0

        choices = data.get("choices") or []
        content = ((choices[0].get("message") or {}).get("content")) if choices else None
        parsed, note = _parse_json_object(content or "")
        return LLMReply(parsed, in_tok, out_tok, note=note)


# ----------------------------------------------------------------------------- Claude (optional)
class AnthropicBackend:
    provider = "anthropic"

    def __init__(self, model: Optional[str] = None, client=None, max_tokens: int = 1024) -> None:
        self.model = model or os.environ.get("CLAUDE_MODEL") or DEFAULT_MODELS["anthropic"]
        self.max_tokens = max_tokens
        self._client = client

    def _get_client(self):
        if self._client is None:
            try:
                import anthropic
            except ImportError as exc:
                raise LLMConfigError("pip install anthropic (optional, Claude provider only)") from exc
            self._client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY
        return self._client

    def call(self, system: str, messages: list[dict], tool: dict) -> LLMReply:
        resp = self._get_client().messages.create(
            model=self.model, max_tokens=self.max_tokens, temperature=0, system=system,
            tools=[tool], tool_choice={"type": "tool", "name": tool["name"]}, messages=messages)
        usage = getattr(resp, "usage", None)
        in_tok = getattr(usage, "input_tokens", 0) or 0
        out_tok = getattr(usage, "output_tokens", 0) or 0
        for block in resp.content:
            if getattr(block, "type", None) == "tool_use":
                return LLMReply(dict(block.input), in_tok, out_tok)
        return LLMReply(None, in_tok, out_tok, note=f"no call to {tool['name']} found in the response")


def make_backend(provider: Optional[str] = None, model: Optional[str] = None):
    provider = (provider or os.environ.get("LLM_PROVIDER") or "groq").lower()
    if provider == "groq":
        return GroqBackend(model=model)
    if provider == "xai":
        return XaiBackend(model=model)
    if provider == "anthropic":
        return AnthropicBackend(model=model)
    raise ValueError(f"unknown provider {provider!r} (use 'groq', 'xai' or 'anthropic')")
