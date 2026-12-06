"""Evaluate the supplier-document retrieval task for Option 5.

Matches member 4's message-level supplemental-search specification (2026-12-03);
    exact implementation parity still requires comparing extract_event.py::_add_supplier_profiles:

1. Use original Retriever on full alert text for top-k (default: 5).
2. For supplier IDs literally mentioned in the alert but missing from retrieved
   supplier-profile documents, query "供應商 S0X 對應商品 SKU" and append one
   matching supplier-profile document per missing supplier.

The gold supplier-document IDs are inferred from gold.supplier_ids and the
supplier_profile documents in data/documents.jsonl; NEVER infer gold from
retrieval results or use gold supplier IDs to trigger supplemental queries.
This is a retrieval-only evaluation, not an LLM extraction/scope benchmark.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

from rag_retriever import Retriever

ROOT = Path(__file__).resolve().parent


def read_jsonl(path: Path):
    if not path.exists():
        raise FileNotFoundError(path)
    with path.open("r", encoding="utf-8-sig") as f:
        for i, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError("{}:{}: {}".format(path, i, exc)) from exc
            if not isinstance(obj, dict):
                raise ValueError("{}:{}: expected JSON object".format(path, i))
            yield obj


def record_id(obj):
    return str(obj.get("alert_id") or obj.get("incident_id") or "").strip()


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def get_id_list(path):
    """Accept 1 ID per line or one-column .csv or whitespace-separated IDs."""
    if path is None:
        return None
    if not path.exists():
        raise FileNotFoundError(path)
    ids = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip().strip('"').strip("'")
        if not line or line.startswith("#"):
            continue
        cells = [x.strip().strip('"') for x in line.split(",")]
        if cells[0].lower() in {"alert_id", "incident_id", "id"}:
            continue
        item = cells[0].split()[0]
        if item:
            ids.append(item)
    if not ids:
        raise ValueError("Empty IDs file: {}".format(path))
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate alert IDs in {}".format(path))
    return ids


def doc_index(path):
    docs = list(read_jsonl(path))
    profile = {}
    doc_ids = set()
    for doc in docs:
        did = str(doc.get("doc_id") or "")
        if not did or did in doc_ids:
            raise ValueError("Missing or repeated doc_id: {}".format(did))
        doc_ids.add(did)
        sid = doc.get("supplier_id")
        if doc.get("category") == "supplier_profile" and sid:
            sid = str(sid).upper()
            if sid in profile:
                raise ValueError("Multiple supplier profiles for {}: define gold mapping explicitly".format(sid))
            profile[sid] = did
    if not profile:
        raise ValueError("No supplier_profile documents found")
    return profile, doc_ids


def mentioned_supplier_ids(text, supplier_ids):
    """Only use literal supplier IDs in the QUERY, never the gold to supplement."""
    codes = set(m.upper() for m in re.findall(r"(?<![A-Za-z0-9])S\d{2,3}(?![A-Za-z0-9])", text, flags=re.I))
    return sorted(codes & set(supplier_ids))


def load_selected(incidents_path, gold_path, *, selected_ids, split):
    id_filter = set(selected_ids) if selected_ids is not None else None
    cases = {}
    for rec in read_jsonl(incidents_path):
        rid = record_id(rec)
        if not rid:
            raise ValueError("Incident missing ID")
        if (id_filter is not None and rid not in id_filter) or rec.get("split") != split:
            continue
        if rid in cases:
            raise ValueError("Duplicate selected alert ID: {}".format(rid))
        cases[rid] = rec
        if len(cases) > 5000 and id_filter is None:
            raise ValueError("Too many records! Use --ids with a frozen evaluation subset; never silently evaluate the full 03 dataset.")
    if id_filter is not None:
        missing = sorted(id_filter - set(cases))
        if missing:
            raise ValueError("{} requested IDs absent from split={!r}; e.g. {}".format(len(missing), split, missing[:8]))
    if not cases:
        raise ValueError("No matching {} incidents".format(split))
    gold = {}
    for rec in read_jsonl(gold_path):
        rid = record_id(rec)
        if rid in cases:
            if rid in gold:
                raise ValueError("Duplicate gold ID {}".format(rid))
            gold[rid] = rec
    missing_gold = sorted(set(cases) - set(gold))
    if missing_gold:
        raise ValueError("Missing gold for selected IDs: {}".format(missing_gold[:10]))
    ordered_ids = selected_ids if selected_ids is not None else list(cases)
    return [(cases[k], gold[k]) for k in ordered_ids]


def stats(rows, prefix):
    scores = [r for r in rows if r["status"] == "SCORED"]
    return {
        "hit_rate": round(sum(int(r[prefix + "_hit"]) for r in scores) / len(scores), 6) if scores else None,
        "macro_recall": round(sum(float(r[prefix + "_recall"]) for r in scores) / len(scores), 6) if scores else None,
        "micro_recall": round(sum(int(r[prefix + "_relevant_found"]) for r in scores) / sum(int(r["gold_doc_count"]) for r in scores), 6) if scores else None,
    }


def main():
    p = argparse.ArgumentParser(description="Supplier-document Recall: raw Top-k vs supplemental supplier retrieval")
    p.add_argument("--mode", choices=["tfidf", "embedding"], default="tfidf")
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--require-count", type=int, default=None, help="Fail if selected case count is not this number")
    p.add_argument("--split", choices=["dev", "test"], default="dev")
    p.add_argument("--confirm-test-locked", action="store_true", help="Required for the one-time final TEST evaluation")
    p.add_argument("--incidents", type=Path, default=ROOT / "data" / "incidents.jsonl")
    p.add_argument("--gold", type=Path, default=ROOT / "data" / "gold_labels.jsonl")
    p.add_argument("--documents", type=Path, default=ROOT / "data" / "documents.jsonl")
    p.add_argument("--ids", type=Path, default=None, help="Test subset IDs; e.g. group member 4's test_alert_ids.txt")
    p.add_argument("--output", type=Path, default=ROOT / "outputs")
    args = p.parse_args()
    if args.top_k < 1:
        p.error("--top-k must be >= 1")
    if args.split == "test" and not args.confirm_test_locked:
        p.error("TEST PROTECTED: finalize pipeline/settings, then add --confirm-test-locked")
    selected = get_id_list(args.ids)
    supplier_docs, doc_ids = doc_index(args.documents)
    cases = load_selected(args.incidents, args.gold, selected_ids=selected, split=args.split)
    if args.require_count is not None and len(cases) != args.require_count:
        raise ValueError("Expected {} selected cases, found {}".format(args.require_count, len(cases)))
    retriever = Retriever(mode=args.mode)
    indexed_ids = set(c["doc_id"] for c in retriever.chunks)
    if indexed_ids != doc_ids:
        raise ValueError("Retriever index and documents.jsonl differ; run python build_index.py")
    # Ensure profiles' identities in the actual index match the gold mapping.
    for c in retriever.chunks:
        if c.get("category") == "supplier_profile":
            sid = str(c.get("supplier_id") or "").upper()
            if sid and supplier_docs.get(sid) != c["doc_id"]:
                raise ValueError("Index supplier profile conflicts with documents.jsonl: {}".format(sid))

    rows = []
    for inc, gold in cases:
        rid = record_id(inc)
        query = inc.get("text") or inc.get("alert_text")
        if not isinstance(query, str) or not query.strip():
            raise ValueError("{} missing query text".format(rid))
        relevant_flag = gold.get("is_relevant")
        supplied_ids = gold.get("supplier_ids")
        if supplied_ids is None and gold.get("supplier_id"):
            supplied_ids = [gold["supplier_id"]]
        if supplied_ids is None or not isinstance(supplied_ids, list):
            raise ValueError("{}: missing/invalid gold supplier_ids".format(rid))
        supplier_gold = list(dict.fromkeys(str(s).upper() for s in supplied_ids))
        if relevant_flag is False and supplier_gold:
            raise ValueError("{} is out of scope but has gold supplier IDs".format(rid))
        unknown = set(supplier_gold) - set(supplier_docs)
        if unknown:
            raise ValueError("{}: no matching supplier documents for {}".format(rid, unknown))
        expected = set(supplier_docs[s] for s in supplier_gold)
        mentioned = mentioned_supplier_ids(query, supplier_docs)
        t0 = time.perf_counter()
        raw_hits = retriever.retrieve(query, top_k=args.top_k)
        raw_sec = time.perf_counter() - t0
        raw = list(dict.fromkeys(str(d["doc_id"]) for d in raw_hits))
        after = list(raw)
        supplemented, fallbacks = [], []
        t1 = time.perf_counter()
        for sid in mentioned:
            correct_doc = supplier_docs[sid]
            if correct_doc in after:
                continue
            fb_query = "供應商 {} 對應商品 SKU".format(sid)
            # Strict member-4 fallback: examine top-1 only; never search deeper.
            fb_hits = retriever.retrieve(fb_query, top_k=1)
            top1 = fb_hits[0] if fb_hits else None
            match = (str(top1["doc_id"]) if top1 and top1.get("category") == "supplier_profile"
                     and str(top1.get("supplier_id", "")).upper() == sid else None)
            if match is not None and match not in after:
                after.append(match)
                supplemented.append(match)
                fallbacks.append("{}:{}".format(sid, match))
            elif match is None:
                fallbacks.append("{}:NOT_FOUND".format(sid))
        supplement_sec = time.perf_counter() - t1
        if relevant_flag is False or not expected:
            status = "OUT_OF_SCOPE" if relevant_flag is False else "NO_SUPPLIER_GOLD"
            raw_hit = raw_recall = after_hit = after_recall = ""
            raw_found = after_found = ""
        else:
            status = "SCORED"
            raw_found = len(set(raw) & expected)
            after_found = len(set(after) & expected)
            raw_hit, after_hit = int(raw_found > 0), int(after_found > 0)
            raw_recall = round(raw_found / len(expected), 6)
            after_recall = round(after_found / len(expected), 6)
        rows.append({
            "alert_id": rid, "split": args.split, "dataset_role": inc.get("dataset_role", ""),
            "gold_supplier_ids": ",".join(supplier_gold), "gold_doc_ids": ",".join(sorted(expected)),
            "gold_doc_count": len(expected), "supplier_ids_mentioned_in_text": ",".join(mentioned),
            "raw_top{}_doc_ids".format(args.top_k): ",".join(raw),
            "supplemental_doc_ids": ",".join(supplemented),
            "after_supplement_doc_ids": ",".join(after),
            "after_supplement_count": len(after),
            "supplement_queries": ";".join(fallbacks),
            "raw_hit": raw_hit, "raw_recall": raw_recall, "raw_relevant_found": raw_found,
            "after_hit": after_hit, "after_recall": after_recall, "after_relevant_found": after_found,
            "status": status,
            "raw_retrieval_seconds": round(raw_sec, 6),
            "supplement_seconds": round(supplement_sec, 6),
        })

    args.output.mkdir(parents=True, exist_ok=True)
    suffix = ("_" + args.ids.stem) if args.ids else ""
    basename = "supplier_eval_{}_{}_top{}{}".format(args.split, args.mode, args.top_k, suffix)
    out_csv = args.output / (basename + ".csv")
    with out_csv.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    summary = {
        "split": args.split, "mode": args.mode, "raw_top_k": args.top_k,
        "raw_retrieval_budget": args.top_k, "strict_fallback_top1": True, "supplement_budget": "append_one_per_missing_text_mentioned_supplier_if_exact_profile_at_fallback_top1; variable total docs",
        "total_cases": len(rows), "scored_in_scope_cases": sum(r["status"] == "SCORED" for r in rows),
        "not_scored_out_of_scope": sum(r["status"] == "OUT_OF_SCOPE" for r in rows),
        "not_scored_missing_supplier_gold": sum(r["status"] == "NO_SUPPLIER_GOLD" for r in rows),
        "cases_with_supplements": sum(bool(r["supplemental_doc_ids"]) for r in rows),
        "total_added_documents": sum(len(r["supplemental_doc_ids"].split(",")) if r["supplemental_doc_ids"] else 0 for r in rows),
        "avg_documents_after_supplement": round(sum(int(r["after_supplement_count"]) for r in rows) / len(rows), 4),
        "raw": stats(rows, "raw"), "after_supplement": stats(rows, "after"),
        "input_hashes_sha256": {
            "incidents": sha256(args.incidents), "gold": sha256(args.gold), "documents": sha256(args.documents),
            **({"selected_ids": sha256(args.ids)} if args.ids else {}),
        },
        "notes": [
            "Gold documents are supplier-profile mappings derived from gold supplier IDs and documents.jsonl; no policy relevance measured.",
            "Unrelated/out-of-scope cases have no supplier gold and are excluded from supplier recall. LLM in_scope/hallucination are separate metrics.",
            "Supplement uses only supplier IDs literally in alert TEXT. Gold labels are never used to decide supplemental queries.",
            "Raw Top-k vs supplemental Top-k-plus-extra is unequal document budget. Report both retrieved-document count and metric names.",
            "Follows group member 4's described strict top-1 fallback; exact extract_event.py parity still requires code-level comparison.",
        ],
    }
    out_json = args.output / (basename + ".json")
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("{}: {} cases; {} scored; {} out-of-scope; {} supplements".format(
        args.mode, summary["total_cases"], summary["scored_in_scope_cases"],
        summary["not_scored_out_of_scope"], summary["total_added_documents"]))
    print("Raw Top-{}: {}".format(args.top_k, summary["raw"]))
    print("After supplemental: {}".format(summary["after_supplement"]))
    print("Files: {} ; {}".format(out_csv, out_json))


if __name__ == "__main__":
    main()
