import json
import os
import time

import gradio as gr
import pandas as pd


def load_env_file(path: str = ".env") -> None:
    """Load key=value pairs from .env if present (without extra dependencies)."""
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


load_env_file()

from baseline import extract_rules
from decision_engine import decide
from extract_event import extract_event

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
ORDERS = pd.read_csv(ORDERS_PATH)
with open(COST_CONFIG_PATH, encoding="utf-8") as f:
    COST_CONFIG = json.load(f)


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


def build_options_df(dec: dict) -> pd.DataFrame:
    cols = ["Action", "Total Cost", "Selected"]
    keep_t = dec.get("keep_total")
    exp_t = dec.get("expedite_total")
    chosen = dec.get("decision")
    if keep_t is None and exp_t is None:
        return pd.DataFrame(columns=cols)
    rows = [
        {"Action": "Keep", "Total Cost": round(float(keep_t), 2) if keep_t is not None else None, "Selected": chosen == "Keep"},
        {"Action": "Expedite", "Total Cost": round(float(exp_t), 2) if exp_t is not None else None, "Selected": chosen == "Expedite"},
    ]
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
    dec = decide(
        result,
        ORDERS,
        COST_CONFIG,
        strategy="optimize",
        incident_timestamp=ts,
        scope_type=scope_type,
        target_order_ids=target_order_ids or None,
        target_order_item_ids=None,
    )

    res_dict = as_dict(result)
    docs_df = lookup_evidence_docs(res_dict.get("evidence_doc_ids", []))
    return res_dict, docs_df, dec, time.time() - t0


def _fmt_cost(val) -> str:
    if val is None or pd.isna(val):
        return "N/A (Human Review / Out-of-Scope)"
    return f"{float(val):,.2f}"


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
    try:
        runs = {
            "ai": run_route("ai", alert_text, incident_timestamp, scope_type, order_ids),
            "baseline": run_route("baseline", alert_text, incident_timestamp, scope_type, order_ids),
        }
    except Exception as e:
        raise gr.Error(f"Execution failed: {e}")

    chosen_key = "ai" if route_label == "AI Copilot" else "baseline"
    result, docs_df, dec, _ = runs[chosen_key]
    options_df = build_options_df(dec)

    action = dec.get("decision", "unknown")
    sel_cost = dec.get("selected_cost")
    keep_cost = dec.get("keep_total")
    saving_str = (
        f"{float(keep_cost) - float(sel_cost):,.2f}"
        if sel_cost is not None and keep_cost is not None and not pd.isna(sel_cost)
        else "N/A"
    )

    lines = [
        f"### Recommended Action: **{action}**",
        f"- Selected Cost: {_fmt_cost(sel_cost)}",
        f"- Cost Savings vs. Keep (No-Reaction): {saving_str}",
        f"- Matched Order Items: {dec.get('matched_order_items', 0)}",
        f"- Reason: `{dec.get('review_reason', '')}`",
    ]
    if action == "human_review" or dec.get("human_review_required"):
        lines.append("- ⚠️ Human review required before execution.")
    if result.get("parse_error"):
        lines.append("- ⚠️ Parse error detected; this extraction result is invalid.")
    if not result.get("in_scope", True):
        lines.append("- Out-of-scope alert: no automated decision generated.")
    summary_md = "\n".join(lines)

    rows = []
    for name, key in [("Classical Baseline", "baseline"), ("AI Copilot", "ai")]:
        _, _, d, sec = runs[key]
        sc = d.get("selected_cost")
        kt = d.get("keep_total")
        sav = round(float(kt) - float(sc), 2) if sc is not None and kt is not None and not pd.isna(sc) else None
        rows.append(
            {
                "Route": name,
                "Decision": d.get("decision"),
                "Matched Items": d.get("matched_order_items", 0),
                "Selected Cost": round(float(sc), 2) if sc is not None and not pd.isna(sc) else None,
                "Keep Cost": round(float(kt), 2) if kt is not None and not pd.isna(kt) else None,
                "Savings vs. Keep": sav,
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