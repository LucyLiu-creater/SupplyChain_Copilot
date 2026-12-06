import copy
import json
import os
import time

import matplotlib.pyplot as plt
import pandas as pd

from decision_engine import calculate_costs, decide_alert, match_orders, normalize_id
from evaluate_extraction import load_gold, load_preds

os.makedirs("results", exist_ok=True)


def load_test_incidents(inc_path: str, ids_path: str) -> dict[str, dict]:
    with open(ids_path, encoding="utf-8-sig") as f:
        test_ids = {line.strip() for line in f if line.strip()}
    incidents = {}
    with open(inc_path, encoding="utf-8-sig") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            aid = row.get("alert_id") or row.get("incident_id")
            if row.get("split") == "test" and aid in test_ids:
                incidents[aid] = row
    return incidents


def _to_alert_dict(res, inc: dict) -> dict:
    alert = res.model_dump() if hasattr(res, "model_dump") else dict(res)
    alert["events"] = [
        e.model_dump() if hasattr(e, "model_dump") else dict(e)
        for e in alert.get("events", [])
    ]
    alert["incident_timestamp"] = inc.get("incident_timestamp")
    alert["scope_type"] = inc.get("scope_type") or "supplier_sku"
    alert["target_order_ids"] = inc.get("target_order_ids")
    alert["target_order_item_ids"] = inc.get("target_order_item_ids")
    return alert


def build_match_cache(
    results_map: dict,
    incidents: dict[str, dict],
    orders_by_order: dict[str, pd.DataFrame],
    orders_by_sup: dict[str, pd.DataFrame],
    empty_orders: pd.DataFrame,
) -> dict[str, dict]:
    """Run match_orders once per alert using only relevant order slices (100% identical results)."""
    cache = {}
    for aid, inc in incidents.items():
        alert = _to_alert_dict(results_map[aid], inc)
        in_scope = alert.get("in_scope", True)
        if in_scope is not None and pd.notna(in_scope) and not bool(in_scope):
            cache[aid] = {"matches": pd.DataFrame(), "review_reason": "out_of_scope", "out_of_scope": True}
            continue

        scope_type = alert.get("scope_type")
        if scope_type == "explicit_orders":
            t_oids = [normalize_id(x) for x in (alert.get("target_order_ids") or [])]
            parts = [orders_by_order[o] for o in t_oids if o in orders_by_order]
            sub_orders = pd.concat(parts, ignore_index=True) if parts else empty_orders
        elif scope_type == "supplier_sku":
            sups = {normalize_id(e.get("supplier_id")) for e in alert.get("events", []) if e.get("supplier_id")}
            parts = [orders_by_sup[s] for s in sups if s in orders_by_sup]
            sub_orders = pd.concat(parts, ignore_index=True) if parts else empty_orders
        else:
            sub_orders = empty_orders

        m = match_orders(alert, sub_orders)
        cache[aid] = {
            "matches": m["matches"],
            "review_reason": m["review_reason"],
            "out_of_scope": False,
        }
    return cache


def _extract_delay_and_late(details_df: pd.DataFrame, delay_rate: float, exp_days_saved: int, action: str):
    if details_df is None or details_df.empty:
        return 0.0, 0.0, 0

    valid = details_df[details_df["cost_status"] == "ready"]
    if valid.empty:
        return 0.0, 0.0, 0

    delay_days = pd.to_numeric(valid["delay_days"], errors="coerce").fillna(0)
    order_val = pd.to_numeric(valid["order_value"], errors="coerce").fillna(0)

    if action == "Expedite":
        rem_delay = (delay_days - exp_days_saved).clip(lower=0)
        delay_pen = float((order_val * delay_rate * rem_delay).sum())
        exp_fee = float(valid["expedite_cost"].sum()) - delay_pen
        late_items = int((rem_delay > 0).sum())
        return delay_pen, max(0.0, exp_fee), late_items
    else:
        delay_pen = float(valid["keep_cost"].sum())
        late_items = int((delay_days > 0).sum())
        return delay_pen, 0.0, late_items


def evaluate_from_cache(
    method_name: str,
    match_cache: dict[str, dict],
    cost_config: dict,
    strategy: str = "optimize",
    gold_keep_cache: dict | None = None,
) -> tuple[dict, dict]:
    delay_rate = cost_config["delay_penalty_rate_per_day"]
    exp_days_saved = cost_config["expedite_days_saved"]
    hr_fee_per_alert = cost_config.get("human_review_cost_per_alert", 50.0)

    keep_cnt = exp_cnt = hr_cnt = 0
    total_delay_pen = 0.0
    total_exp_fee = 0.0
    total_hr_cost = 0.0
    total_late_items = 0
    per_alert_keep_cache = {}

    for aid, m in match_cache.items():
        if m["out_of_scope"]:
            if gold_keep_cache is None:
                per_alert_keep_cache[aid] = (0.0, 0)
            continue

        matches = m["matches"]
        cost_df = matches if matches.empty else calculate_costs(matches, cost_config)
        dec = decide_alert(
            cost_df,
            cost_config,
            match_review_reason=m["review_reason"],
            strategy=strategy,
        )
        action = dec.get("decision")
        details = dec.get("details")

        if gold_keep_cache is None:
            gp, _, gl = _extract_delay_and_late(details, delay_rate, exp_days_saved, "Keep")
            per_alert_keep_cache[aid] = (gp, gl)

        if action == "Keep":
            keep_cnt += 1
            dp, ef, li = _extract_delay_and_late(details, delay_rate, exp_days_saved, "Keep")
            total_delay_pen += dp
            total_exp_fee += ef
            total_late_items += li
        elif action == "Expedite":
            exp_cnt += 1
            dp, ef, li = _extract_delay_and_late(details, delay_rate, exp_days_saved, "Expedite")
            total_delay_pen += dp
            total_exp_fee += ef
            total_late_items += li
        else:
            hr_cnt += 1
            total_hr_cost += hr_fee_per_alert
            if gold_keep_cache is not None and aid in gold_keep_cache:
                gp, gl = gold_keep_cache[aid]
                total_delay_pen += gp
                total_late_items += gl
            else:
                gp, _, gl = _extract_delay_and_late(details, delay_rate, exp_days_saved, "Keep")
                total_delay_pen += gp
                total_late_items += gl

    total_cost = total_delay_pen + total_exp_fee + total_hr_cost
    summary = {
        "Method": method_name,
        "Total_Cost": round(total_cost, 2),
        "Delay_Penalty": round(total_delay_pen, 2),
        "Expedite_Cost": round(total_exp_fee, 2),
        "Expedite_Count": exp_cnt,
        "Keep_Count": keep_cnt,
        "Human_Review_Count": hr_cnt,
        "Human_Review_Cost": round(total_hr_cost, 2),
        "Late_Order_Items": total_late_items,
    }
    return summary, per_alert_keep_cache


def run_all_methods(caches: dict[str, dict], cost_config: dict) -> list[dict]:
    no_react_row, keep_cache = evaluate_from_cache(
        "no_reaction", caches["Gold (Oracle)"], cost_config, strategy="no_reaction", gold_keep_cache=None
    )
    rows = [no_react_row]
    for name in ["Baseline (Regex)", "LLM (no-RAG)", "LLM + RAG", "Gold (Oracle)"]:
        row, _ = evaluate_from_cache(
            name, caches[name], cost_config, strategy="optimize", gold_keep_cache=keep_cache
        )
        rows.append(row)

    base_cost = no_react_row["Total_Cost"]
    for r in rows:
        sav = base_cost - r["Total_Cost"]
        r["Savings_vs_No_Reaction"] = round(sav, 2)
        r["Savings_Pct"] = round((sav / base_cost * 100) if base_cost else 0.0, 2)
    return rows


def main():
    t0 = time.time()
    print("Loading orders.csv and indexing by order_id / supplier_id...")
    orders_df = pd.read_csv("data/orders.csv")
    orders_df["order_date"] = pd.to_datetime(orders_df["order_date"], errors="coerce")
    orders_df["shipping_date"] = pd.to_datetime(orders_df["shipping_date"], errors="coerce")
    orders_df["_tmp_oid"] = orders_df["order_id"].map(normalize_id)
    orders_df["_tmp_sup"] = orders_df["supplier_id"].map(normalize_id)

    orders_by_order = {k: v.drop(columns=["_tmp_oid", "_tmp_sup"]) for k, v in orders_df.groupby("_tmp_oid")}
    orders_by_sup = {k: v.drop(columns=["_tmp_oid", "_tmp_sup"]) for k, v in orders_df.groupby("_tmp_sup")}
    empty_orders = orders_df.drop(columns=["_tmp_oid", "_tmp_sup"]).iloc[:0]

    with open("cost_config.json", encoding="utf-8") as f:
        base_config = json.load(f)

    incidents = load_test_incidents("data/sample210_incidents.jsonl", "data/test_alert_ids.txt")
    test_ids = set(incidents.keys())
    print(f"Loaded {len(test_ids)} test alerts in {time.time() - t0:.1f}s.")

    maps = {
        "Baseline (Regex)": load_preds("data/pred_baseline_main_test150.jsonl"),
        "LLM (no-RAG)": load_preds("data/pred_norag.jsonl"),
        "LLM + RAG": load_preds("data/pred_rag.jsonl"),
        "Gold (Oracle)": load_gold("data/sample210_gold_labels.jsonl", split="test", only_alert_ids=test_ids),
    }

    print("Matching orders once per method...")
    caches = {
        name: build_match_cache(m, incidents, orders_by_order, orders_by_sup, empty_orders)
        for name, m in maps.items()
    }
    print(f"Order matching completed in {time.time() - t0:.1f}s.")

    # 1. Table 5: Main Operational KPIs
    main_rows = run_all_methods(caches, base_config)
    df_main = pd.DataFrame(main_rows)
    main_csv = os.path.join("results", "ops_summary.csv")
    df_main.to_csv(main_csv, index=False, encoding="utf-8-sig")
    print(f"\nSaved Table 5 CSV: {main_csv}")
    print(df_main.to_string(index=False))

    # 2. Sensitivity Analysis (±50% on 3 key parameters)
    scenarios = [
        ("Default", None, None),
        ("Penalty Rate -50% (0.01)", "delay_penalty_rate_per_day", base_config["delay_penalty_rate_per_day"] * 0.5),
        ("Penalty Rate +50% (0.03)", "delay_penalty_rate_per_day", base_config["delay_penalty_rate_per_day"] * 1.5),
        ("Expedite Fee -50% (2.5)", "expedite_cost_per_unit", base_config["expedite_cost_per_unit"] * 0.5),
        ("Expedite Fee +50% (7.5)", "expedite_cost_per_unit", base_config["expedite_cost_per_unit"] * 1.5),
        ("Review Threshold -50% (2500)", "human_review_cost_threshold", base_config["human_review_cost_threshold"] * 0.5),
        ("Review Threshold +50% (7500)", "human_review_cost_threshold", base_config["human_review_cost_threshold"] * 1.5),
    ]

    sens_rows = []
    for label, param, val in scenarios:
        cfg = copy.deepcopy(base_config)
        if param is not None:
            cfg[param] = val
        for r in run_all_methods(caches, cfg):
            r["Scenario"] = label
            sens_rows.append(r)

    df_sens = pd.DataFrame(sens_rows)
    cols = ["Scenario"] + [c for c in df_sens.columns if c != "Scenario"]
    df_sens = df_sens[cols]
    sens_csv = os.path.join("results", "sensitivity_analysis.csv")
    df_sens.to_csv(sens_csv, index=False, encoding="utf-8-sig")
    print(f"\nSaved Sensitivity CSV: {sens_csv}")

    # 3. Plot English Charts (300 DPI)
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]

    fig, ax = plt.subplots(figsize=(9.5, 5.0))
    methods = df_main["Method"].tolist()
    x = range(len(methods))
    delay_p = df_main["Delay_Penalty"].values
    exp_c = df_main["Expedite_Cost"].values
    hr_c = df_main["Human_Review_Cost"].values
    totals = df_main["Total_Cost"].values

    ax.bar(x, delay_p, width=0.52, label="Delay Penalty", color="#4C72B0")
    ax.bar(x, exp_c, width=0.52, bottom=delay_p, label="Expedite Cost", color="#55A868")
    ax.bar(x, hr_c, width=0.52, bottom=delay_p + exp_c, label="Human Review Cost", color="#C44E52")

    for i, tot in enumerate(totals):
        ax.text(i, tot + max(totals) * 0.015, f"{tot:,.0f}", ha="center", va="bottom", fontsize=9.5, fontweight="bold")

    ax.set_xticks(list(x))
    ax.set_xticklabels(methods, fontsize=10)
    ax.set_ylabel("Total Cost", fontsize=11, fontweight="bold")
    ax.set_title("Operational Cost Breakdown Across Routes (Test Set, N=150)", fontsize=12.5, fontweight="bold", pad=12)
    ax.set_ylim(0, max(totals) * 1.25)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper center", ncol=3, frameon=True, fontsize=9.5)
    plt.tight_layout()
    ops_png = os.path.join("results", "ops_comparison.png")
    plt.savefig(ops_png, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved Chart: {ops_png}")

    fig, ax = plt.subplots(figsize=(11.5, 5.2))
    scen_labels = [s[0] for s in scenarios]
    plot_methods = ["no_reaction", "Baseline (Regex)", "LLM (no-RAG)", "LLM + RAG", "Gold (Oracle)"]
    palette = ["#8C8C8C", "#DD8452", "#8172B3", "#4C72B0", "#55A868"]
    bar_w = 0.15
    x_pos = list(range(len(scen_labels)))

    for idx, (m_name, col) in enumerate(zip(plot_methods, palette)):
        sub = df_sens[df_sens["Method"] == m_name].set_index("Scenario").loc[scen_labels]
        offset = (idx - 2) * bar_w
        ax.bar([p + offset for p in x_pos], sub["Total_Cost"].values, width=bar_w, label=m_name, color=col)

    ax.set_xticks(x_pos)
    ax.set_xticklabels(scen_labels, rotation=18, ha="right", fontsize=9.5)
    ax.set_ylabel("Total Cost", fontsize=11, fontweight="bold")
    ax.set_title("Sensitivity Analysis: Total Cost Under ±50% Parameter Shifts (Test Set, N=150)", fontsize=12.5, fontweight="bold", pad=12)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right", frameon=True, fontsize=9, ncol=2)
    plt.tight_layout()
    sens_png = os.path.join("results", "sensitivity_analysis.png")
    plt.savefig(sens_png, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved Chart: {sens_png}")
    print(f"\nDone in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()