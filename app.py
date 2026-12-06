import json
import os
import re
import time

import gradio as gr
import pandas as pd

# ------------------------------------------------------------------
# Switch: Set to False once Lynn's decision_engine.py is ready
# ------------------------------------------------------------------
USE_MOCK = True

DOCS_PATH = os.path.join("data", "documents.jsonl")
ORDERS_PATH = os.path.join("data", "orders.csv")
COST_CONFIG_PATH = "cost_config.json"


def load_documents_map(path: str) -> dict[str, dict]:
    if not os.path.exists(path):
        return {}
    docs = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                docs[row["doc_id"]] = row
    return docs


DOCS_MAP = load_documents_map(DOCS_PATH)

if not USE_MOCK:
    from baseline import extract_rules
    from decision_engine import decide
    from extract_event import extract_event

    ORDERS = pd.read_csv(ORDERS_PATH)
    with open(COST_CONFIG_PATH, encoding="utf-8") as f:
        COST_CONFIG = json.load(f)
else:
    ORDERS, COST_CONFIG = None, {}

    # ---------------- MOCK: Follows shared interface spec ----------------
    def _parse(text: str) -> dict:
        sup = re.search(r"S\d+", text)
        skus = re.findall(r"P\d+", text)
        days = re.search(r"(\d+)\s*(?:天|days?)", text, flags=re.IGNORECASE)
        return {
            "supplier_id": sup.group(0) if sup else None,
            "affected_skus": skus,
            "delay_days": int(days.group(1)) if days else None,
            "capacity_drop_pct": None,
            "cause": "port_congestion" if ("港口" in text or "port" in text.lower()) else None,
        }

    def extract_rules(alert_id: str, text: str) -> dict:
        ev = _parse(text)
        has_ev = ev["supplier_id"] is not None or ev["delay_days"] is not None
        return {
            "alert_id": alert_id,
            "in_scope": has_ev,
            "events": [ev] if has_ev else [],
            "evidence_doc_ids": [],
            "parse_error": False,
            "latency_sec": 0.01,
            "input_tokens": 0,
            "output_tokens": 0,
        }

    def extract_event(alert_id: str, text: str, use_rag: bool = True) -> dict:
        r = extract_rules(alert_id, text)
        if use_rag and r["events"]:
            sup = r["events"][0].get("supplier_id")
            sup_doc = {"S03": "D001", "S02": "D002", "S01": "D003"}.get(sup)
            r["evidence_doc_ids"] = [d for d in [sup_doc, "D004", "D005"] if d]
            if sup and not r["events"][0]["affected_skus"]:
                r["events"][0]["affected_skus"] = {
                    "S01": ["P1001", "P1002"],
                    "S02": ["P1020", "P1021"],
                    "S03": ["P1014", "P1015"],
                }.get(sup, [])
        else:
            r["evidence_doc_ids"] = []
        r["latency_sec"] = 1.2 if use_rag else 0.8
        return r

    def decide(
        result,
        orders_df,
        cost_config,
        strategy="optimize",
        incident_timestamp=None,
        scope_type=None,
        target_order_ids=None,
        target_order_item_ids=None,
    ) -> dict:
        events = result["events"] if isinstance(result, dict) else result.events
        in_scope = result.get("in_scope", True) if isinstance(result, dict) else result.in_scope
        parse_err = result.get("parse_error", False) if isinstance(result, dict) else result.parse_error

        if parse_err or not in_scope or not events or scope_type == "none":
            return {
                "alert_id": "DEMO",
                "chosen_action": "human_review",
                "total_cost": 0.0,
                "late_orders": 0,
                "late_days_total": 0,
                "options": [],
                "human_review_required": True,
            }

        days = 0
        for e in events:
            d = e["delay_days"] if isinstance(e, dict) else e.delay_days
            if d is not None:
                days = max(days, d)

        if days == 0:
            return {
                "alert_id": "DEMO",
                "chosen_action": "human_review",
                "total_cost": 0.0,
                "late_orders": 0,
                "late_days_total": 0,
                "options": [],
                "human_review_required": True,
            }

        keep = {"action": "keep", "total_cost": 1200.0 * days, "late_orders": 3}
        expedite = {
            "action": "expedite",
            "total_cost": 1500.0 + 1200.0 * max(0, days - 2),
            "late_orders": 3 if days > 2 else 0,
        }
        options = [keep] if strategy == "no_reaction" else [keep, expedite]
        best = keep if strategy == "no_reaction" else min(options, key=lambda o: o["total_cost"])
        return {
            "alert_id": "DEMO",
            "chosen_action": best["action"],
            "total_cost": best["total_cost"],
            "late_orders": best["late_orders"],
            "late_days_total": days if best["action"] == "keep" else max(0, days - 2),
            "options": options,
            "human_review_required": best["total_cost"] >= 5000,
        }


# ------------------------------------------------------------------
# Pipeline Logic
# ------------------------------------------------------------------
def as_dict(r) -> dict:
    return r if isinstance(r, dict) else r.model_dump()


def lookup_evidence_docs(doc_ids: list[str]) -> pd.DataFrame:
    cols = ["doc_id", "source_type", "title", "text"]
    if not doc_ids:
        return pd.DataFrame(columns=cols)
    rows = []
    for did in doc_ids:
        doc = DOCS_MAP.get(did)
        if doc:
            rows.append(
                {
                    "doc_id": did,
                    "source_type": doc.get("source_type", ""),
                    "title": doc.get("title", ""),
                    "text": doc.get("text", ""),
                }
            )
        else:
            rows.append({"doc_id": did, "source_type": "", "title": "(Document not found)", "text": ""})
    return pd.DataFrame(rows, columns=cols)


def run_route(
    route: str,
    alert_text: str,
    incident_timestamp: str | None,
    scope_type: str,
    target_order_ids: list[str],
):
    """route: 'ai' or 'baseline'"""
    t0 = time.time()
    if route == "ai":
        result = extract_event("DEMO", alert_text, use_rag=True)
    else:
        result = extract_rules("DEMO", alert_text)

    ts = incident_timestamp.strip() if incident_timestamp and incident_timestamp.strip() else None
    kwargs = {
        "incident_timestamp": ts,
        "scope_type": scope_type,
        "target_order_ids": target_order_ids or None,
        "target_order_item_ids": None,
    }
    decision = decide(result, ORDERS, COST_CONFIG, strategy="optimize", **kwargs)
    no_react = decide(result, ORDERS, COST_CONFIG, strategy="no_reaction", **kwargs)

    res_dict = as_dict(result)
    docs_df = lookup_evidence_docs(res_dict.get("evidence_doc_ids", []))
    return res_dict, docs_df, decision, no_react, time.time() - t0


def analyze(
    alert_text: str,
    route_label: str,
    incident_timestamp: str,
    scope_type: str,
    target_orders_str: str,
):
    if not alert_text or not alert_text.strip():
        raise gr.Error("Please enter an alert message first.")

    order_ids = [x.strip() for x in (target_orders_str or "").split(",") if x.strip()]
    runs = {
        "ai": run_route("ai", alert_text, incident_timestamp, scope_type, order_ids),
        "baseline": run_route("baseline", alert_text, incident_timestamp, scope_type, order_ids),
    }
    chosen = "ai" if route_label == "AI Copilot" else "baseline"
    result, docs_df, decision, no_react, _ = runs[chosen]

    options_df = (
        pd.DataFrame(decision["options"])
        if decision.get("options")
        else pd.DataFrame(columns=["action", "total_cost", "late_orders"])
    )

    saving = no_react["total_cost"] - decision["total_cost"]
    lines = [
        f"### Recommended Action: **{decision['chosen_action']}**",
        f"- Total Cost: {decision['total_cost']:,.2f}",
        f"- Cost Savings vs. No-Reaction: {saving:,.2f}",
        f"- Estimated Late Orders: {decision['late_orders']}",
    ]
    if decision.get("human_review_required"):
        lines.append("- ⚠️ Human review required before execution.")
    if result.get("parse_error"):
        lines.append("- ⚠️ Parse error detected; this extraction result is invalid.")
    if not result.get("in_scope", True):
        lines.append("- Out-of-scope alert: no automated decision generated.")
    summary_md = "\n".join(lines)

    rows = []
    for name, key in [("Classical Baseline", "baseline"), ("AI Copilot", "ai")]:
        _, _, dec, nr, sec = runs[key]
        rows.append(
            {
                "Route": name,
                "Chosen Action": dec["chosen_action"],
                "Total Cost": round(dec["total_cost"], 2),
                "Late Orders": dec["late_orders"],
                "Savings vs. No-Reaction": round(nr["total_cost"] - dec["total_cost"], 2),
                "Latency (s)": round(sec, 2),
            }
        )
    compare_df = pd.DataFrame(rows)

    return result, docs_df, options_df, summary_md, compare_df


def load_results(path: str):
    try:
        return pd.read_csv(path)
    except Exception as e:
        raise gr.Error(f"Failed to load {path}: {e}")


# ------------------------------------------------------------------
# Gradio UI
# ------------------------------------------------------------------
EXAMPLES = [
    [
        "Notice from Supplier S03: Due to port congestion, delivery will be delayed by 5 days.",
        "AI Copilot",
        "2016-02-25T18:00:00",
        "supplier_sku",
        "",
    ],
    [
        "Heads-up, supplier S01: order 28744, SKU P1001, original expected delivery was 2016-02-26, now revised to 2016-03-01.",
        "AI Copilot",
        "2016-02-25T13:57:00",
        "explicit_orders",
        "28744",
    ],
    [
        "What is the weather like in Taipei today?",
        "AI Copilot",
        "",
        "none",
        "",
    ],
]

with gr.Blocks(title="Supply Chain Risk Copilot") as demo:
    gr.Markdown("# LLM-Driven Supply Chain Disruption & Risk Copilot")

    with gr.Tab("Live Demo"):
        alert_in = gr.Textbox(
            label="Disruption Alert (Paste supplier email or notice)",
            lines=4,
        )
        with gr.Row():
            route_in = gr.Radio(
                ["AI Copilot", "Classical Baseline"],
                value="AI Copilot",
                label="Display Route",
            )
            scope_in = gr.Radio(
                ["supplier_sku", "explicit_orders", "none"],
                value="supplier_sku",
                label="Scope Type",
            )
        with gr.Row():
            ts_in = gr.Textbox(
                label="Incident Timestamp (Optional, YYYY-MM-DDTHH:MM:SS)",
                placeholder="e.g., 2016-02-25T18:00:00",
            )
            orders_in = gr.Textbox(
                label="Target Order IDs (Optional, for explicit_orders, comma-separated)",
                placeholder="e.g., 28744, 31115",
            )
        run_btn = gr.Button("Analyze", variant="primary")

        with gr.Row():
            json_out = gr.JSON(label="Extracted Risk Parameters (JSON)")
            docs_out = gr.Dataframe(label="Retrieved RAG Evidence Documents (evidence_doc_ids)")
        options_out = gr.Dataframe(label="Cost Comparison by Action")
        summary_out = gr.Markdown()
        compare_out = gr.Dataframe(label="Baseline vs. AI Copilot Comparison")

        gr.Examples(
            EXAMPLES,
            inputs=[alert_in, route_in, ts_in, scope_in, orders_in],
        )
        run_btn.click(
            analyze,
            [alert_in, route_in, ts_in, scope_in, orders_in],
            [json_out, docs_out, options_out, summary_out, compare_out],
        )

    with gr.Tab("Evaluation Results"):
        path_in = gr.Textbox(value="results/extraction_summary.csv", label="Results CSV Path")
        load_btn = gr.Button("Load")
        table_out = gr.Dataframe()
        load_btn.click(load_results, path_in, table_out)

if __name__ == "__main__":
    demo.launch()  # For Colab, use demo.launch(share=True)