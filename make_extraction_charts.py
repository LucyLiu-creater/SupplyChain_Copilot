import os
import matplotlib.pyplot as plt
import pandas as pd

from evaluate_extraction import (
    evaluate_extraction,
    load_docs_text,
    load_gold,
    load_incidents_text,
    load_preds,
)

os.makedirs("results", exist_ok=True)

DOCS = load_docs_text("data/documents.jsonl")

RUNS = [
    (
        "Standard Test (N=150)",
        "Baseline (Regex)",
        "data/sample210_gold_labels.jsonl",
        "data/sample210_incidents.jsonl",
        "data/pred_baseline_main_test150.jsonl",
    ),
    (
        "Standard Test (N=150)",
        "LLM (no-RAG)",
        "data/sample210_gold_labels.jsonl",
        "data/sample210_incidents.jsonl",
        "data/pred_norag.jsonl",
    ),
    (
        "Standard Test (N=150)",
        "LLM + RAG",
        "data/sample210_gold_labels.jsonl",
        "data/sample210_incidents.jsonl",
        "data/pred_rag.jsonl",
    ),
    (
        "Hard Stress Test (N=150)",
        "Baseline (Regex)",
        "data/hard_gold_labels.jsonl",
        "data/hard_incidents.jsonl",
        "data/pred_baseline_hard150.jsonl",
    ),
    (
        "Hard Stress Test (N=150)",
        "LLM (no-RAG)",
        "data/hard_gold_labels.jsonl",
        "data/hard_incidents.jsonl",
        "data/pred_hard_norag.jsonl",
    ),
    (
        "Hard Stress Test (N=150)",
        "LLM + RAG",
        "data/hard_gold_labels.jsonl",
        "data/hard_incidents.jsonl",
        "data/pred_hard_rag.jsonl",
    ),
]

rows = []
for dataset_name, method, gold_path, inc_path, pred_path in RUNS:
    preds = load_preds(pred_path)
    golds = load_gold(gold_path, split="test", only_alert_ids=set(preds.keys()))
    inc_txt = load_incidents_text(inc_path)
    res = evaluate_extraction(preds, golds, incidents_text=inc_txt, docs_text=DOCS)

    rows.append(
        {
            "Dataset": dataset_name,
            "Method": method,
            "Alerts": res["evaluated_alerts"],
            "Supplier_F1": res["event_level_supplier_match"]["lenient"]["f1"],
            "Strict_Delay_F1": res["event_level_supplier_match"]["strict_delay"]["f1"],
            "SKU_Overlap_F1": res["event_level_with_sku_overlap"]["lenient"]["f1"],
            "SKU_Macro_Recall": res["sku_field_level"]["macro_recall"],
            "OOS_FP_Rate": res["oos_false_positive"]["rate"],
            "Hallucination_Rate": res["entity_hallucination"]["hallucination_rate"],
            "Parse_Error_Rate": res["parse_error_rate"],
            "Median_Latency_Sec": res["median_latency_sec"],
            "Input_Tokens": res["input_tokens"],
            "Output_Tokens": res["output_tokens"],
        }
    )

df = pd.DataFrame(rows)
csv_path = os.path.join("results", "extraction_summary.csv")
df.to_csv(csv_path, index=False, encoding="utf-8-sig")
print(f"Saved CSV: {csv_path}")
print(df.to_string(index=False))

# ---------------------------------------------------------------------------
# Plot Unified English Comparison Chart (300 DPI)
# ---------------------------------------------------------------------------
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]
fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)

datasets = [
    ("Standard Test (N=150)", "Standard Test Set (N=150)"),
    ("Hard Stress Test (N=150)", "Hard Stress-Test Set (N=150)"),
]

bar_w = 0.34
x = [0, 1, 2]
colors = ["#4C72B0", "#DD8452"]

for ax, (ds_key, title) in zip(axes, datasets):
    sub = df[df["Dataset"] == ds_key]
    v1 = sub["SKU_Overlap_F1"].tolist()
    v2 = sub["Strict_Delay_F1"].tolist()
    methods = sub["Method"].tolist()

    b1 = ax.bar(
        [i - bar_w / 2 for i in x],
        v1,
        width=bar_w,
        label="Supplier + SKU F1",
        color=colors[0],
        edgecolor="white",
    )
    b2 = ax.bar(
        [i + bar_w / 2 for i in x],
        v2,
        width=bar_w,
        label="Strict Delay F1",
        color=colors[1],
        edgecolor="white",
    )

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.015,
                f"{h:.3f}" if h < 1.0 and h != 0.84 else f"{h:.2f}",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )

    ax.set_title(title, fontsize=12, fontweight="bold", pad=10)
    ax.set_xticks(x)
    ax.set_xticklabels(methods, fontsize=10)
    ax.set_ylim(0, 1.15)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", frameon=True, fontsize=9)

axes[0].set_ylabel("F1 Score", fontsize=11, fontweight="bold")
fig.suptitle(
    "Extraction Performance: Classical Baseline vs. LLM (no-RAG vs. RAG)",
    fontsize=13,
    fontweight="bold",
    y=0.98,
)
plt.tight_layout()

png_path = os.path.join("results", "extraction_comparison.png")
plt.savefig(png_path, dpi=300, bbox_inches="tight")
print(f"Saved Chart: {png_path}")