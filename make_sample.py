"""make_sample.py -- draw a small, stratified, reproducible sample from member 2's full dataset.

Why: the full dataset has ~120k alerts, far more than the free LLM tier can process, and ~99% of it is
two near-identical templates. A plain random sample would contain almost none of the rare cases that
make RAG vs no-RAG interesting (supplier-only alerts, irrelevant notices, multi-supplier, capacity).

Strata (per split): date_sku, transit_sku, capacity, date_nosku, transit_nosku, irrelevant, multi,
other_handwritten. Rare strata are taken (almost) in full, capacity is balanced over its causes, the rest
of the budget is split evenly over date_sku and transit_sku. Fixed seed -> everyone can reproduce it.

    python make_sample.py --incidents full_incidents.jsonl --gold full_gold.jsonl \
        --n-dev 60 --n-test 150 --seed 42 --out member2_data/sample
Writes <out>/incidents.jsonl and <out>/gold_labels.jsonl (same formats as the inputs).
"""
import argparse
import json
import random
import re
from collections import defaultdict
from pathlib import Path

RARE_CAP = 15          # max rows per rare stratum per split
CAPACITY_N = 20        # capacity alerts per split (balanced over causes)


def load(path: Path) -> dict:
    rows = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                rows[r.get("alert_id") or r["incident_id"]] = r  # v1.2 data: alert_id only
    return rows


def category(inc: dict, gold: dict) -> str:
    t = inc.get("text") or inc["alert_text"]
    if not gold["is_relevant"]:
        return "irrelevant"
    if len(gold["supplier_ids"]) > 1:
        return "multi"
    if "production-capacity" in t:
        return "capacity"
    two_dates = len(re.findall(r"\d{4}-\d{2}-\d{2}", t)) == 2
    has_sku = bool(re.search(r"P\d{4}", t))
    if not has_sku:
        return "date_nosku" if two_dates else "transit_nosku"
    if two_dates and "item" in t:
        return "date_sku"
    if "total transit" in t and "item" in t:
        return "transit_sku"
    return "other_handwritten"


def capacity_cause(text: str) -> str:
    m = re.search(r"caused by (.+?) was reported", text)
    return m.group(1) if m else "?"


def draw(ids_by_cat: dict, incs: dict, n: int, rng: random.Random) -> list:
    chosen = []
    for cat in ("irrelevant", "multi", "other_handwritten", "date_nosku", "transit_nosku"):
        pool = sorted(ids_by_cat.get(cat, []))
        chosen += rng.sample(pool, min(len(pool), RARE_CAP))
    cap = sorted(ids_by_cat.get("capacity", []))
    if cap:
        by_cause = defaultdict(list)
        for i in cap:
            by_cause[capacity_cause(incs[i].get("text") or incs[i]["alert_text"])].append(i)
        per = max(1, CAPACITY_N // len(by_cause))
        for cause in sorted(by_cause):
            pool = sorted(by_cause[cause])
            chosen += rng.sample(pool, min(len(pool), per))
    rest = max(0, n - len(chosen))
    for cat, share in (("date_sku", (rest + 1) // 2), ("transit_sku", rest // 2)):
        pool = sorted(ids_by_cat.get(cat, []))
        chosen += rng.sample(pool, min(len(pool), share))
    return chosen


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--incidents", required=True, type=Path)
    ap.add_argument("--gold", required=True, type=Path)
    ap.add_argument("--n-dev", type=int, default=60)
    ap.add_argument("--n-test", type=int, default=150)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, default=Path("member2_data/sample"))
    a = ap.parse_args()

    incs, golds = load(a.incidents), load(a.gold)
    assert set(incs) == set(golds), "incidents and gold must contain the same alert_ids"
    groups = {"dev": defaultdict(list), "test": defaultdict(list)}
    for i, g in golds.items():
        if g.get("dataset_role", "order_derived") != "order_derived":
            continue  # 10 pilot rows are for prompt tuning only
        groups[g["split"]][category(incs[i], g)].append(i)

    rng = random.Random(a.seed)
    picked = draw(groups["dev"], incs, a.n_dev, rng) + draw(groups["test"], incs, a.n_test, rng)
    picked = sorted(set(picked))
    a.out.mkdir(parents=True, exist_ok=True)
    with (a.out / "incidents.jsonl").open("w", encoding="utf-8") as fi, \
            (a.out / "gold_labels.jsonl").open("w", encoding="utf-8") as fg:
        for i in picked:
            fi.write(json.dumps(incs[i], ensure_ascii=False) + "\n")
            fg.write(json.dumps(golds[i], ensure_ascii=False) + "\n")
    counts = defaultdict(int)
    for i in picked:
        counts[(golds[i]["split"], category(incs[i], golds[i]))] += 1
    for k in sorted(counts):
        print(k, counts[k])
    print(f"total {len(picked)} -> {a.out}")


if __name__ == "__main__":
    main()
