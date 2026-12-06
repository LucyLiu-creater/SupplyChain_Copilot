"""extract_event.py -- LLM extraction route (member 4).

    from extract_event import extract_event
    res = extract_event("A001", alert_text, use_rag=True)   # -> schema.ExtractionResult

Design (explained in report Ch. 3):
  1. (optional) RAG: retrieve top-k docs with member 3's Retriever.
  2. The LLM (Groq by default; Grok / Claude optional; see llm_backends.py) must return one
     `record_extraction` object whose schema is generated from schema.py: a forced tool call
     (xAI, Claude) or JSON mode (Groq) -> the reply is parsed JSON, then validated (step 3).
  3. Output is validated with pydantic (schema.py). If validation fails, the error message
     is fed back to the model and it retries (max_retries times).
  4. Still failing / transient API error -> failure_result() (parse_error=True), pipeline continues.
     Setup errors (missing/rejected API key) raise LLMConfigError immediately instead.
     HTTP 429 (rate limit) waits for the server's retry-after and retries WITHOUT using up
     max_retries (separate budget: max_rate_limit_retries). A DAILY-quota 429 (Groq TPD/RPD)
     raises LLMDailyLimitError instead, so run_extraction can stop and resume the next day.
  5. Post-checks: evidence_doc_ids restricted to docs actually retrieved ([] if no RAG);
     SKUs / supplier ids that appear nowhere in the inputs are dropped (anti-hallucination).
  6. RAG only (p1.1): an event with a supplier but no SKUs gets ALL SKUs of a retrieved supplier-profile
     document (deterministic SKU fill; rag_sku_fill=False turns it off for ablation).
"""
from __future__ import annotations

import datetime
import json
import re
import sys
import time
from typing import Optional

from pydantic import BaseModel, Field, ValidationError

from llm_backends import (LLMConfigError, LLMDailyLimitError, LLMError, LLMRateLimitError,
                          is_daily_limit, make_backend)
from prompts import SYSTEM_PROMPT, build_user_message
from schema import DisruptionEvent, ExtractionResult, failure_result

TOOL_NAME = "record_extraction"
# Bump when the post-processing changes (recorded in run meta so runs are never mixed).
PIPELINE_VERSION = "p1.1"   # p1.1 (2026-12-01): deterministic RAG SKU fill from supplier profiles


class _LLMEvent(DisruptionEvent):
    """DisruptionEvent + the two delivery dates the model may quote. Dates are only used to compute
    delay_days in code (LLMs are unreliable at date arithmetic); they are NOT part of schema.py."""
    original_delivery_date: Optional[str] = None   # "YYYY-MM-DD"
    revised_delivery_date: Optional[str] = None    # "YYYY-MM-DD"


class _LLMOutput(BaseModel):
    """What the LLM is asked to produce (alert_id / run info are added by us)."""
    in_scope: bool
    events: list[_LLMEvent] = Field(default_factory=list)
    evidence_doc_ids: list[str] = Field(default_factory=list)


def _days_between(original: Optional[str], revised: Optional[str]) -> Optional[int]:
    """Calendar days from original to revised delivery date; None if unparsable or negative."""
    try:
        d = (datetime.date.fromisoformat((revised or "").strip()[:10])
             - datetime.date.fromisoformat((original or "").strip()[:10])).days
    except ValueError:
        return None
    return d if d >= 0 else None


def _finalize_events(out: "_LLMOutput") -> list[DisruptionEvent]:
    """When both dates are quoted, delay_days = revised - original computed here, overriding the model."""
    events = []
    for e in out.events:
        data = e.model_dump(exclude={"original_delivery_date", "revised_delivery_date"})
        d = _days_between(e.original_delivery_date, e.revised_delivery_date)
        if d is not None:
            data["delay_days"] = d
        events.append(DisruptionEvent(**data))
    return events


TOOL = {
    "name": TOOL_NAME,
    "description": "Record the structured disruption events extracted from the alert.",
    "input_schema": _LLMOutput.model_json_schema(),
}

_retrievers: dict = {}


def get_retriever(mode: str = "tfidf"):
    """Build the Retriever once per mode (embedding model load is slow)."""
    if mode not in _retrievers:
        try:
            from rag_retriever import Retriever
        except ImportError as exc:  # e.g. scipy DLL blocked by Windows policy
            if mode != "tfidf":
                raise
            print(f"[extract_event] sklearn unavailable ({type(exc).__name__}); "
                  "using numpy-only fallback retriever (tfidf)", file=sys.stderr)
            from rag_fallback import FallbackRetriever as Retriever
        _retrievers[mode] = Retriever(mode=mode)
    return _retrievers[mode]


def _apply_guards(out, alert_text: str, retrieved: list[dict], use_rag: bool,
                  grounding_guard: bool) -> _LLMOutput:
    # in_scope=False -> no events (schema convention)
    if not out.in_scope:
        out.events = []

    # evidence ids: only really-retrieved ones, [] without RAG, de-duplicated in order
    allowed = {d["doc_id"] for d in retrieved} if use_rag else set()
    seen, ev = set(), []
    for d in out.evidence_doc_ids:
        if d in allowed and d not in seen:
            seen.add(d)
            ev.append(d)
    out.evidence_doc_ids = ev

    if grounding_guard:
        haystack = alert_text.upper() + " " + " ".join(d["text"].upper() for d in retrieved)
        alert_up = alert_text.upper()
        for e in out.events:
            e.affected_skus = [s for s in e.affected_skus if s in haystack]
            if e.supplier_id and e.supplier_id.strip().upper() not in alert_up:
                e.supplier_id = None
    return out


_SUPPLIER_RE = re.compile(r"\bS\d{2}\b")

_SKU_RE = re.compile(r"\bP\d{4}\b")


# Every deterministic SKU fill is recorded here (alert_id, supplier_id, skus, doc_id) so the report can
# state how many RAG events were completed by code rather than by the LLM. run_extraction.py drains it
# into fill_log_rag.jsonl. Logging only: it does not change any prediction.
FILL_LOG: list[dict] = []


def _fill_skus_from_profiles(out, alert_text: str, retrieved: list[dict], alert_id: Optional[str] = None):
    """RAG only. If an event names a supplier but has no SKUs, the alert lists none of that supplier's
    SKUs, and a retrieved supplier-profile document maps that supplier to SKUs, fill in ALL of them and
    cite the document. Deterministic: the LLM follows this rule most of the time but not always
    (identical alerts gave different answers in dev), so code enforces the annotation rule
    "alert names only the supplier -> all SKUs of that supplier"."""
    alert_up = alert_text.upper()
    for e in out.events:
        sid = (e.supplier_id or "").strip().upper()
        if not sid or e.affected_skus:
            continue
        for d in retrieved:
            doc_sid = str(d.get("supplier_id") or "").strip().upper()
            if d.get("source_type") != "supplier" or (doc_sid and doc_sid != sid) \
                    or (not doc_sid and sid not in d["text"].upper()):
                continue
            skus = list(dict.fromkeys(_SKU_RE.findall(d["text"].upper())))
            if not skus or any(k in alert_up for k in skus):   # alert already names one of them
                continue
            e.affected_skus = skus
            FILL_LOG.append({"alert_id": alert_id, "supplier_id": sid, "filled_skus": skus,
                             "doc_id": d["doc_id"]})
            if d["doc_id"] not in out.evidence_doc_ids:
                out.evidence_doc_ids.append(d["doc_id"])
            break
    return out



def _add_supplier_profiles(retriever, alert_text: str, retrieved: list[dict]) -> list[dict]:
    """Make sure the supplier-profile document of every supplier named in the alert is present.
    Plain similarity search can rank a short ID like S02 below other documents, so the supplier->SKU
    mapping may be missing; one extra targeted query per supplier ID fixes that."""
    out = list(retrieved)
    for sid in dict.fromkeys(_SUPPLIER_RE.findall(alert_text.upper())):
        if any(d.get("source_type") == "supplier" and sid in d["text"].upper() for d in out):
            continue
        for d in retriever.retrieve(f"供應商 {sid} 對應商品 SKU", top_k=1):
            if d.get("source_type") == "supplier" and sid in d["text"].upper() \
                    and d["doc_id"] not in {x["doc_id"] for x in out}:
                out.append(d)
    return out


def extract_event(
    alert_id: str,
    alert_text: str,
    use_rag: bool = False,
    *,
    retriever=None,
    rag_mode: str = "tfidf",
    top_k: int = 5,
    backend=None,
    provider: Optional[str] = None,
    model: Optional[str] = None,
    max_retries: int = 2,
    max_rate_limit_retries: int = 6,
    grounding_guard: bool = True,
    supplier_lookup: bool = True,
    rag_sku_fill: bool = True,
) -> ExtractionResult:
    """Extract structured disruption events from one alert.

    Never raises on LLM output problems or transient API errors (returns failure_result()).
    Raises LLMConfigError for setup problems (missing / rejected API key) and
    LLMDailyLimitError when the provider's daily quota is used up.
    """
    t0 = time.time()
    in_tok = out_tok = 0

    retrieved: list[dict] = []
    if use_rag:
        retriever = retriever or get_retriever(rag_mode)
        retrieved = retriever.retrieve(alert_text, top_k=top_k)
        if supplier_lookup:
            retrieved = _add_supplier_profiles(retriever, alert_text, retrieved)

    backend = backend or make_backend(provider, model)
    messages = [{"role": "user", "content": build_user_message(alert_text, retrieved if use_rag else None)}]

    attempt = rate_waits = 0
    while attempt <= max_retries:
        try:
            reply = backend.call(SYSTEM_PROMPT, messages, TOOL)
        except LLMConfigError:
            raise
        except LLMRateLimitError as exc:  # HTTP 429: wait as told, does not use up an attempt
            if is_daily_limit(exc):       # daily quota used up -> stop the run (it resumes next time)
                raise LLMDailyLimitError(str(exc), exc.retry_after) from exc
            rate_waits += 1
            if rate_waits > max_rate_limit_retries:
                print(f"[extract_event] {alert_id} rate limit: giving up after "
                      f"{max_rate_limit_retries} waits", file=sys.stderr)
                break
            wait = min(exc.retry_after if exc.retry_after else 5 * rate_waits, 90)
            print(f"[extract_event] {alert_id} rate limited; waiting {wait:.0f}s "
                  f"({rate_waits}/{max_rate_limit_retries})", file=sys.stderr)
            time.sleep(wait)
            continue
        except LLMError as exc:  # network / API error
            print(f"[extract_event] {alert_id} API error (attempt {attempt}): {exc}", file=sys.stderr)
            time.sleep(min(2 ** attempt, 8))
            attempt += 1
            continue

        in_tok += reply.input_tokens
        out_tok += reply.output_tokens

        if reply.tool_input is None:
            error = f"{reply.note or 'No tool call found.'} Call {TOOL_NAME} with valid arguments."
            previous = "(no valid tool call)"
        else:
            previous = json.dumps(reply.tool_input, ensure_ascii=False)
            try:
                out = _LLMOutput.model_validate(reply.tool_input)
            except ValidationError as exc:
                error = f"Validation failed, fix and call the tool again:\n{exc}"
            else:
                out.events = _finalize_events(out)
                out = _apply_guards(out, alert_text, retrieved, use_rag, grounding_guard)
                if use_rag and rag_sku_fill and out.in_scope:
                    out = _fill_skus_from_profiles(out, alert_text, retrieved, alert_id)
                return ExtractionResult(
                    alert_id=alert_id,
                    in_scope=out.in_scope,
                    events=out.events,
                    evidence_doc_ids=out.evidence_doc_ids,
                    parse_error=False,
                    latency_sec=round(time.time() - t0, 3),
                    input_tokens=in_tok,
                    output_tokens=out_tok,
                    model_name=backend.model,
                )

        # feed the error back and retry (plain text turns -> works for every provider)
        messages.append({"role": "assistant", "content": f"Previous tool arguments: {previous}"})
        messages.append({"role": "user", "content": error})
        attempt += 1

    res = failure_result(alert_id, backend.model)
    res.latency_sec = round(time.time() - t0, 3)
    res.input_tokens, res.output_tokens = in_tok, out_tok
    return res
