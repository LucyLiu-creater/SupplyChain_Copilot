import argparse
from dataclasses import dataclass, field
import json
from typing import Optional

try:
    from schema import DisruptionEvent, ExtractionResult
except ImportError:
    # 若本機 Windows 應用程式控制原則封鎖 pydantic_core，改用純 Python 相容實作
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

    @dataclass
    class DisruptionEvent:
        supplier_id: Optional[str] = None
        affected_skus: list[str] = field(default_factory=list)
        delay_days: Optional[int] = None
        capacity_drop_pct: Optional[float] = None
        cause: Optional[str] = None

        def __post_init__(self):
            if self.affected_skus is None:
                self.affected_skus = []
            else:
                self.affected_skus = sorted(
                    {str(s).strip().upper() for s in self.affected_skus if str(s).strip()}
                )
            if self.cause is not None:
                key = str(self.cause).strip().lower()
                self.cause = None if key == "" else _CAUSE_ALIASES.get(key, "other")

        @classmethod
        def model_validate(cls, data: dict) -> "DisruptionEvent":
            return cls(
                supplier_id=data.get("supplier_id"),
                affected_skus=data.get("affected_skus") or [],
                delay_days=data.get("delay_days"),
                capacity_drop_pct=data.get("capacity_drop_pct"),
                cause=data.get("cause"),
            )

    @dataclass
    class ExtractionResult:
        alert_id: str
        in_scope: bool
        events: list[DisruptionEvent] = field(default_factory=list)
        evidence_doc_ids: list[str] = field(default_factory=list)
        parse_error: bool = False
        latency_sec: Optional[float] = None
        input_tokens: Optional[int] = None
        output_tokens: Optional[int] = None
        model_name: Optional[str] = None

        @classmethod
        def model_validate(cls, data: dict) -> "ExtractionResult":
            raw_events = data.get("events") or []
            events = [
                ev if isinstance(ev, DisruptionEvent) else DisruptionEvent.model_validate(ev)
                for ev in raw_events
            ]
            return cls(
                alert_id=data["alert_id"],
                in_scope=bool(data["in_scope"]),
                events=events,
                evidence_doc_ids=list(data.get("evidence_doc_ids") or []),
                parse_error=bool(data.get("parse_error", False)),
                latency_sec=data.get("latency_sec"),
                input_tokens=data.get("input_tokens"),
                output_tokens=data.get("output_tokens"),
                model_name=data.get("model_name"),
            )


# ---------------------------------------------------------------------------
# 專案主檔對照（3 個供應商、6 個模擬 SKU）
# ---------------------------------------------------------------------------
SUPPLIER_TO_SKUS: dict[str, set[str]] = {
    "S01": {"P1001", "P1002"},
    "S02": {"P1020", "P1021"},
    "S03": {"P1014", "P1015"},
}
VALID_SUPPLIERS: set[str] = set(SUPPLIER_TO_SKUS.keys())
VALID_SKUS: set[str] = set().union(*SUPPLIER_TO_SKUS.values())


# ---------------------------------------------------------------------------
# 讀檔與格式轉換
# ---------------------------------------------------------------------------
def load_jsonl(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _gold_row_to_extraction_result(row: dict) -> ExtractionResult:
    """同時相容標準 ExtractionResult 格式與 Una 的扁平版 gold_labels.jsonl。"""
    if "events" in row and "in_scope" in row:
        return ExtractionResult.model_validate(row)

    aid = row.get("alert_id") or row.get("incident_id")
    in_scope = bool(row.get("is_relevant", True))
    supplier_ids: list[str] = row.get("supplier_ids") or []
    affected_products: list[str] = row.get("affected_products") or []

    if not in_scope or not supplier_ids:
        return ExtractionResult(alert_id=aid, in_scope=in_scope, events=[])

    events: list[DisruptionEvent] = []
    if len(supplier_ids) == 1:
        events.append(
            DisruptionEvent(
                supplier_id=supplier_ids[0],
                affected_skus=affected_products,
                delay_days=row.get("delay_days"),
                capacity_drop_pct=row.get("capacity_drop_pct"),
                cause=row.get("cause"),
            )
        )
    else:
        # 多供應商時，依主檔把 affected_products 拆回對應的供應商
        prod_set = {str(s).strip().upper() for s in affected_products}
        for sup in supplier_ids:
            sup_skus = sorted(prod_set & SUPPLIER_TO_SKUS.get(sup, set()))
            events.append(
                DisruptionEvent(
                    supplier_id=sup,
                    affected_skus=sup_skus,
                    delay_days=row.get("delay_days"),
                    capacity_drop_pct=row.get("capacity_drop_pct"),
                    cause=row.get("cause"),
                )
            )

    return ExtractionResult(alert_id=aid, in_scope=in_scope, events=events)


def load_gold(
    path: str,
    split: Optional[str] = None,
    only_alert_ids: Optional[set[str]] = None,
) -> dict[str, ExtractionResult]:
    """讀取 gold_labels.jsonl -> {alert_id: ExtractionResult}"""
    golds: dict[str, ExtractionResult] = {}
    for row in load_jsonl(path):
        if split and row.get("split") != split:
            continue
        aid = row.get("alert_id") or row.get("incident_id")
        if only_alert_ids is not None and aid not in only_alert_ids:
            continue
        golds[aid] = _gold_row_to_extraction_result(row)
    return golds


def load_preds(path: str) -> dict[str, ExtractionResult]:
    """讀取 pred_*.jsonl -> {alert_id: ExtractionResult}"""
    preds: dict[str, ExtractionResult] = {}
    for row in load_jsonl(path):
        res = ExtractionResult.model_validate(row)
        preds[res.alert_id] = res
    return preds


def load_incidents_text(path: str) -> dict[str, str]:
    """讀取 incidents.jsonl -> {alert_id: text}，用於檢查實體是否有文字依據"""
    out: dict[str, str] = {}
    for row in load_jsonl(path):
        aid = row.get("alert_id") or row.get("incident_id")
        if aid:
            out[aid] = row.get("text") or row.get("alert_text") or ""
    return out


def load_docs_text(path: str) -> dict[str, str]:
    """讀取 documents.jsonl -> {doc_id: text}，用於檢查實體是否有 RAG 依據"""
    out: dict[str, str] = {}
    for row in load_jsonl(path):
        did = row.get("doc_id")
        if did:
            out[did] = f"{row.get('title', '')} {row.get('text', '')}"
    return out


# ---------------------------------------------------------------------------
# 事件配對與指標計算
# ---------------------------------------------------------------------------
def events_match(
    p: DisruptionEvent,
    g: DisruptionEvent,
    require_sku_overlap: bool = False,
) -> bool:
    if p.supplier_id is None or p.supplier_id != g.supplier_id:
        return False
    if require_sku_overlap and g.affected_skus:
        return bool(set(p.affected_skus) & set(g.affected_skus))
    return True


def match_events(
    pred_events: list[DisruptionEvent],
    gold_events: list[DisruptionEvent],
    require_sku_overlap: bool = False,
) -> list[tuple[DisruptionEvent, DisruptionEvent]]:
    """每個 gold event 只配一次，優先配 delay_days 相同者。回傳 [(pred, gold), ...]"""
    used: set[int] = set()
    pairs: list[tuple[DisruptionEvent, DisruptionEvent]] = []
    for g in gold_events:
        cands = [
            i
            for i, p in enumerate(pred_events)
            if i not in used and events_match(p, g, require_sku_overlap=require_sku_overlap)
        ]
        if not cands:
            continue
        best = next(
            (i for i in cands if pred_events[i].delay_days == g.delay_days),
            cands[0],
        )
        used.add(best)
        pairs.append((pred_events[best], g))
    return pairs


def prf(tp: int, fp: int, fn: int) -> dict:
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    return {
        "precision": round(p, 4),
        "recall": round(r, 4),
        "f1": round(f1, 4),
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def evaluate_extraction(
    preds: dict[str, ExtractionResult],
    golds: dict[str, ExtractionResult],
    incidents_text: Optional[dict[str, str]] = None,
    docs_text: Optional[dict[str, str]] = None,
) -> dict:
    # 1. 事件層計分：主表（只比 supplier_id）vs 嚴格對照（supplier_id + SKU 重疊）
    tp_sup_l = fp_sup_l = fn_sup_l = 0
    tp_sup_s = fp_sup_s = fn_sup_s = 0
    tp_sku_l = fp_sku_l = fn_sku_l = 0
    tp_sku_s = fp_sku_s = fn_sku_s = 0

    # 2. SKU 欄位層（在 supplier_id 配對成功的事件內計算）
    sku_recalls: list[float] = []
    sku_precisions: list[float] = []
    sku_empty_pred_count = 0

    # 3. 範圍外拒答 & 格式錯誤
    oos_total = oos_fp = 0
    parse_errors = 0

    # 4. 實體幻覺率（預測出的 supplier_id 與 SKU 是否有依據）
    total_pred_entities = 0
    fabricated_entities = 0
    ungrounded_entities = 0

    latencies: list[float] = []
    in_tok = 0
    out_tok = 0

    for aid, g in golds.items():
        p = preds.get(aid)
        if p is None:
            fn_sup_l += len(g.events)
            fn_sup_s += len(g.events)
            fn_sku_l += len(g.events)
            fn_sku_s += len(g.events)
            continue

        if p.parse_error:
            parse_errors += 1
        if p.latency_sec is not None:
            latencies.append(p.latency_sec)
        in_tok += p.input_tokens or 0
        out_tok += p.output_tokens or 0

        if not p.parse_error:
            alert_str = (incidents_text.get(aid, "") if incidents_text else "").upper()
            rag_str = ""
            if docs_text and p.evidence_doc_ids:
                rag_str = " ".join(docs_text.get(d, "") for d in p.evidence_doc_ids).upper()
            evidence_pool = f"{alert_str} {rag_str}"

            for ev in p.events:
                if ev.supplier_id:
                    total_pred_entities += 1
                    sid = ev.supplier_id.strip().upper()
                    if sid not in VALID_SUPPLIERS:
                        fabricated_entities += 1
                    elif incidents_text is not None and sid not in evidence_pool:
                        ungrounded_entities += 1
                for sku in ev.affected_skus:
                    total_pred_entities += 1
                    sku_u = sku.strip().upper()
                    if sku_u not in VALID_SKUS:
                        fabricated_entities += 1
                    elif incidents_text is not None and sku_u not in evidence_pool:
                        ungrounded_entities += 1

        if not g.in_scope:
            if not p.parse_error:
                oos_total += 1
                if p.in_scope or p.events:
                    oos_fp += 1
            fp_sup_l += len(p.events)
            fp_sup_s += len(p.events)
            fp_sku_l += len(p.events)
            fp_sku_s += len(p.events)
            continue

        pairs_sup = match_events(p.events, g.events, require_sku_overlap=False)
        n_sup = len(pairs_sup)
        n_sup_strict = sum(1 for pe, ge in pairs_sup if pe.delay_days == ge.delay_days)
        tp_sup_l += n_sup
        fp_sup_l += len(p.events) - n_sup
        fn_sup_l += len(g.events) - n_sup
        tp_sup_s += n_sup_strict
        fp_sup_s += len(p.events) - n_sup_strict
        fn_sup_s += len(g.events) - n_sup_strict

        for pe, ge in pairs_sup:
            if not ge.affected_skus:
                continue
            g_set = set(ge.affected_skus)
            p_set = set(pe.affected_skus)
            inter = len(g_set & p_set)
            sku_recalls.append(inter / len(g_set))
            if p_set:
                sku_precisions.append(inter / len(p_set))
            else:
                sku_empty_pred_count += 1

        pairs_sku = match_events(p.events, g.events, require_sku_overlap=True)
        n_sku = len(pairs_sku)
        n_sku_strict = sum(1 for pe, ge in pairs_sku if pe.delay_days == ge.delay_days)
        tp_sku_l += n_sku
        fp_sku_l += len(p.events) - n_sku
        fn_sku_l += len(g.events) - n_sku
        tp_sku_s += n_sku_strict
        fp_sku_s += len(p.events) - n_sku_strict
        fn_sku_s += len(g.events) - n_sku_strict

    n = len(golds)
    halluc_total = fabricated_entities + ungrounded_entities
    return {
        "evaluated_alerts": n,
        "event_level_supplier_match": {
            "lenient": prf(tp_sup_l, fp_sup_l, fn_sup_l),
            "strict_delay": prf(tp_sup_s, fp_sup_s, fn_sup_s),
        },
        "event_level_with_sku_overlap": {
            "lenient": prf(tp_sku_l, fp_sku_l, fn_sku_l),
            "strict_delay": prf(tp_sku_s, fp_sku_s, fn_sku_s),
        },
        "sku_field_level": {
            "macro_recall": round(sum(sku_recalls) / len(sku_recalls), 4) if sku_recalls else None,
            "macro_precision_excl_empty": (
                round(sum(sku_precisions) / len(sku_precisions), 4) if sku_precisions else None
            ),
            "evaluated_events": len(sku_recalls),
            "precision_defined_events": len(sku_precisions),
            "empty_pred_sku_events": sku_empty_pred_count,
        },
        "oos_false_positive": {
            "rate": round(oos_fp / oos_total, 4) if oos_total else None,
            "fp_count": oos_fp,
            "oos_evaluated": oos_total,
        },
        "entity_hallucination": {
            "hallucination_rate": (
                round(halluc_total / total_pred_entities, 4) if total_pred_entities else 0.0
            ),
            "fabricated_count": fabricated_entities,
            "ungrounded_count": ungrounded_entities,
            "total_predicted_entities": total_pred_entities,
            "checked_against_text": incidents_text is not None,
        },
        "parse_error_count": parse_errors,
        "parse_error_rate": round(parse_errors / n, 4) if n else None,
        "avg_latency_sec": round(sum(latencies) / len(latencies), 3) if latencies else None,
        "input_tokens": in_tok,
        "output_tokens": out_tok,
    }


def _run_self_test():
    gold = {
        "A001": ExtractionResult.model_validate(
            {
                "alert_id": "A001",
                "in_scope": True,
                "events": [
                    {
                        "supplier_id": "S03",
                        "affected_skus": ["P1014", "P1015"],
                        "delay_days": 5,
                        "cause": "port_congestion",
                    }
                ],
            }
        ),
        "A002": ExtractionResult.model_validate(
            {"alert_id": "A002", "in_scope": False, "events": []}
        ),
    }
    pred = {
        "A001": ExtractionResult.model_validate(
            {
                "alert_id": "A001",
                "in_scope": True,
                "events": [
                    {"supplier_id": "S03", "affected_skus": [], "delay_days": 7}
                ],
            }
        ),
        "A002": ExtractionResult.model_validate(
            {
                "alert_id": "A002",
                "in_scope": True,
                "events": [{"supplier_id": "S01", "delay_days": 2}],
            }
        ),
    }
    print("=== 假資料自我測試結果 ===")
    print(json.dumps(evaluate_extraction(pred, gold), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="評估 LLM / Baseline 抽取結果")
    parser.add_argument("--gold", help="gold_labels.jsonl 路徑")
    parser.add_argument("--pred", help="pred_rag.jsonl 或 pred_norag.jsonl 路徑")
    parser.add_argument("--incidents", help="incidents.jsonl 路徑（用於檢查實體幻覺依據）")
    parser.add_argument("--docs", help="documents.jsonl 路徑（用於檢查 RAG 依據）")
    parser.add_argument("--split", default=None, help="只評 dev 或 test（預設不篩選）")
    parser.add_argument(
        "--eval-all-gold",
        action="store_true",
        help="預設只評 pred 裡有出現的 alert_id；加此參數才評整個 gold",
    )
    args = parser.parse_args()

    if not args.gold or not args.pred:
        _run_self_test()
    else:
        preds = load_preds(args.pred)
        only_ids = None if args.eval_all_gold else set(preds.keys())
        golds = load_gold(args.gold, split=args.split, only_alert_ids=only_ids)
        inc_txt = load_incidents_text(args.incidents) if args.incidents else None
        doc_txt = load_docs_text(args.docs) if args.docs else None
        res = evaluate_extraction(preds, golds, incidents_text=inc_txt, docs_text=doc_txt)
        print(json.dumps(res, indent=2, ensure_ascii=False))