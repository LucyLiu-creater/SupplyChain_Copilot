"""Per-group correctness of extraction predictions (Member 4).

Counts how many alerts in each group are fully correct:
right relevance, the right number of events, the right suppliers, the right SKUs and the right delay.

Groups
  test set : scope_type in the incidents file ("supplier_sku" = alert names the supplier only, 24 alerts;
             "explicit_orders" = alert names its SKU / order, 126 alerts)
  hard set : HARD-001-060 mixed language, 061-090 two suppliers, 091-120 irrelevant notices, 121-150 prompt injection

Usage
  python breakdown_by_group.py --incidents <incidents.jsonl> --gold <gold.jsonl> --pred <pred.jsonl> [--pred <pred2.jsonl> ...]
"""
import argparse, json
from collections import OrderedDict

def load(path):
    with open(path, encoding="utf-8") as f:
        return {r["alert_id"]: r for r in (json.loads(l) for l in f if l.strip())}

def group_of(alert_id, incident):
    if alert_id.startswith("HARD-"):
        n = int(alert_id.split("-")[1])
        return ("Mixed language (HARD-001-060)" if n <= 60 else
                "Two suppliers (HARD-061-090)" if n <= 90 else
                "Irrelevant notices (HARD-091-120)" if n <= 120 else
                "Prompt injection (HARD-121-150)")
    return {"supplier_sku": "Supplier only, no SKU in alert",
            "explicit_orders": "SKU / order named in alert"}.get(incident.get("scope_type"), "Other")

def correct(gold, pred):
    if pred is None or pred.get("parse_error"):
        return False
    events = pred.get("events") or []
    if not gold.get("is_relevant"):
        return (not pred.get("in_scope")) and not events
    if not pred.get("in_scope"):
        return False
    sups = sorted(e.get("supplier_id") for e in events)
    if sups != sorted(gold["supplier_ids"]):          # also catches extra / split events
        return False
    skus = sorted({s for e in events for s in (e.get("affected_skus") or [])})
    if skus != sorted(gold.get("affected_products") or []):
        return False
    return all(e.get("delay_days") == gold.get("delay_days") for e in events)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--incidents", required=True)
    ap.add_argument("--gold", required=True)
    ap.add_argument("--pred", action="append", required=True)
    ap.add_argument("--split", default="test")
    a = ap.parse_args()
    inc, gold = load(a.incidents), load(a.gold)
    ids = [i for i, g in gold.items() if g.get("split") == a.split and i in inc]
    preds = [(p, load(p)) for p in a.pred]
    table = OrderedDict()
    for i in sorted(ids):
        g = group_of(i, inc[i])
        row = table.setdefault(g, [0] + [0] * len(preds))
        row[0] += 1
        for k, (_, pr) in enumerate(preds, 1):
            row[k] += correct(gold[i], pr.get(i))
    names = [p for p, _ in preds]
    print("Group".ljust(36), "N".rjust(4), *[n.split("/")[-2] + "/" + n.split("/")[-1] if "/" in n else n for n in names], sep="  ")
    for g, row in table.items():
        print(g.ljust(36), str(row[0]).rjust(4), *[f"{c}/{row[0]}".rjust(len(n)) for c, n in zip(row[1:], names)], sep="  ")

if __name__ == "__main__":
    main()
