"""
schema.py  --  v1.0 FINAL (owner: member 4)  [2026-11-23]

Shared data contract for the whole pipeline. Baseline (extract_rules) and AI
(extract_event) must BOTH return ExtractionResult so one evaluation script
can score them.

Rules:
  * Missing information -> None (null). Never guess.
  * Do not copy this file; everyone should `from schema import ...`.
  * Changing a field after v1.0 must be announced to the whole group.

Conventions fixed in v1.0 (marked [v1.0] below):
  * cause: closed vocabulary (new causes -> tell member 2 for gold + member 6)
  * capacity_drop_pct: fraction in [0, 1] (30% -> 0.3)
  * delay_days: integer days
  * extraction failure -> failure_result() (parse_error=True)
"""

from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator

# ---------------------------------------------------------------------------
# [v1.0] Closed vocabulary for `cause`.
# Member 2's gold_labels.jsonl must use exactly these strings.
# ---------------------------------------------------------------------------
Cause = Literal[
    "port_congestion",
    "weather",
    "supplier_shutdown",
    "strike",
    "other",
]

# Synonyms the LLM / rule baseline might produce -> canonical value.
_CAUSE_ALIASES = {
    "port congestion": "port_congestion",
    "port_congestion": "port_congestion",
    "congestion": "port_congestion",
    "港口塞船": "port_congestion",
    "港口壅塞": "port_congestion",
    "weather": "weather",
    "typhoon": "weather",
    "storm": "weather",
    "天氣": "weather",
    "颱風": "weather",
    "supplier shutdown": "supplier_shutdown",
    "supplier_shutdown": "supplier_shutdown",
    "factory shutdown": "supplier_shutdown",
    "停工": "supplier_shutdown",
    "strike": "strike",
    "罷工": "strike",
}


class DisruptionEvent(BaseModel):
    supplier_id: Optional[str] = None            # "S01", "S02", ...
    affected_skus: list[str] = Field(default_factory=list)  # ["P1014", ...]

    # [v1.0] integer days. Fuzzy text ("about a week" -> 7,
    # "3-5 days" -> 5 (upper bound), "delayed" with no number -> None).
    delay_days: Optional[int] = Field(None, ge=0)

    # [v1.0] a FRACTION in [0, 1]: 30% -> 0.3 (not 30).
    capacity_drop_pct: Optional[float] = Field(None, ge=0, le=1)

    cause: Optional[Cause] = None

    @field_validator("cause", mode="before")
    @classmethod
    def _normalize_cause(cls, v):
        """Map free-text causes to the closed vocabulary; unknown -> 'other'."""
        if v is None:
            return None
        key = str(v).strip().lower()
        if key == "":
            return None
        return _CAUSE_ALIASES.get(key, "other")

    @field_validator("affected_skus", mode="before")
    @classmethod
    def _dedupe_skus(cls, v):
        """Uppercase, strip and de-duplicate so SKU-set comparison is stable."""
        if v is None:
            return []
        return sorted({str(s).strip().upper() for s in v if str(s).strip()})


class ExtractionResult(BaseModel):
    alert_id: str
    in_scope: bool
    events: list[DisruptionEvent] = Field(default_factory=list)

    # [v1.0] Only doc_ids actually returned by retrieve_context()
    # may appear here. Must be [] when use_rag=False.
    evidence_doc_ids: list[str] = Field(default_factory=list)

    # [v1.0] Failure handling: if the model output cannot be
    # parsed/validated after retries, return failure_result() below
    # (in_scope=False, events=[], parse_error=True) and keep going.
    parse_error: bool = False

    # Optional run info so evaluate.py can report runtime / cost per route.
    # Baseline may leave these as None.
    latency_sec: Optional[float] = None
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    model_name: Optional[str] = None


def failure_result(alert_id: str, model_name: Optional[str] = None) -> ExtractionResult:
    """Standard fallback when extraction fails. Evaluate can count parse_error."""
    return ExtractionResult(
        alert_id=alert_id,
        in_scope=False,
        events=[],
        evidence_doc_ids=[],
        parse_error=True,
        model_name=model_name,
    )


if __name__ == "__main__":
    # Quick self-test: python schema.py
    ok = ExtractionResult.model_validate(
        {
            "alert_id": "A001",
            "in_scope": True,
            "events": [
                {
                    "supplier_id": "S03",
                    "affected_skus": ["p1014"],
                    "delay_days": 5,
                    "capacity_drop_pct": None,
                    "cause": "port congestion",
                }
            ],
            "evidence_doc_ids": ["D012"],
        }
    )
    print(ok.model_dump_json(indent=2))

    try:
        DisruptionEvent(capacity_drop_pct=30)  # should fail: use 0.3
    except Exception as e:
        print("expected validation error:", type(e).__name__)
