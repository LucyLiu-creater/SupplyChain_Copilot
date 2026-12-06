"""run_extraction.py -- run no-RAG and/or RAG extraction over an alert file.

    PowerShell:  $env:GROQ_API_KEY = "..."       (Groq Cloud, default provider)
    python run_extraction.py --alerts dev_alerts.jsonl --mode both --out outputs/
    python run_extraction.py --alerts incidents.jsonl --mode rag --rag-mode embedding
    python run_extraction.py --alerts dev_alerts.jsonl --sleep 20            # pause between calls (Groq free-tier TPM)
    python run_extraction.py --alerts dev_alerts.jsonl --provider xai        # Grok instead (XAI_API_KEY)

Input : JSONL, one alert per line: {"alert_id": ..., "text": ...}
        (also accepts alert_text / content / message as the text key)
Output: outputs/pred_<route>.jsonl  (one ExtractionResult per line, for member 6's evaluate.py)
        plus summary_<route>.json and meta_<route>.json (model / prompt version / settings), and for
        the RAG route fill_log_rag.jsonl: one line per event whose SKUs were filled by code (p1.1).

RESUME (multi-day runs under Groq's daily token limit): every result is saved immediately; alerts
already in pred_<route>.jsonl are skipped. When the daily quota is used up the run stops cleanly
(exit code 2) -> run the SAME command again the next day. Changing model / prompt / top-k for an
existing --out folder is refused, so both days use identical settings.
"""
import argparse
import json
import time
from pathlib import Path

import extract_event as _ee
from extract_event import PIPELINE_VERSION, extract_event, get_retriever
from llm_backends import LLMDailyLimitError, make_backend
from prompts import PROMPT_VERSION

TEXT_KEYS = ("text", "alert_text", "content", "message")


def load_alerts(path: Path, split: str | None = None) -> list[dict]:
    """Load alerts; if `split` is given (e.g. "dev" / "test"), keep only rows whose
    "split" field equals it (rows without a split field are rejected in that case)."""
    alerts = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        text = next((item[k] for k in TEXT_KEYS if k in item), None)
        # member 2's files use "incident_id"; it becomes the alert_id of the prediction line
        aid = item.get("alert_id", item.get("incident_id"))
        if text is None or aid is None:
            raise ValueError(f"Need alert_id/incident_id and one of {TEXT_KEYS}: {item}")
        if split is not None:
            if "split" not in item:
                raise ValueError(f"--split given but alert has no 'split' field: {aid}")
            if item["split"] != split:
                continue
        alerts.append({"alert_id": aid, "text": text})
    return alerts


def _read_pred(path: Path) -> dict:
    """Existing prediction lines keyed by alert_id (a later line for the same id wins)."""
    rows = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                rows[r["alert_id"]] = r
    return rows


def _write_pred(path: Path, rows: dict, order: list[str]) -> None:
    """Rewrite the file de-duplicated, in alert order (atomic: tmp file then replace)."""
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for aid in order:
            if aid in rows:
                f.write(json.dumps(rows[aid], ensure_ascii=False) + "\n")
    tmp.replace(path)


def _run_meta(name: str, args, backend) -> dict:
    return {"route": name, "provider": backend.provider, "model": backend.model,
            "prompt_version": PROMPT_VERSION, "pipeline_version": PIPELINE_VERSION, "top_k": args.top_k if name == "rag" else None,
            "rag_mode": args.rag_mode if name == "rag" else None,
            "alerts_file": str(args.alerts), "split": args.split, "limit": args.limit}


def run_route(alerts, use_rag, args, out_dir: Path, backend) -> bool:
    """Run one route with RESUME: alerts already in pred_<route>.jsonl are skipped, each new result
    is appended at once, and a daily-quota 429 stops cleanly. Returns True when the route is complete."""
    name = "rag" if use_rag else "norag"
    out_path = out_dir / f"pred_{name}.jsonl"
    meta_path = out_dir / f"meta_{name}.json"
    meta = _run_meta(name, args, backend)

    done = _read_pred(out_path)
    if meta_path.exists():   # same model / prompt / settings required to continue a run
        old = json.loads(meta_path.read_text(encoding="utf-8"))
        diff = {k: (old.get(k), v) for k, v in meta.items() if old.get(k) != v}
        if diff:
            raise SystemExit(f"[{name}] {out_dir} was started with different settings {diff}. "
                             f"Use a new --out folder (or the same settings) instead.")
    elif done:               # older run without meta: at least the model must match
        models = {r.get("model_name") for r in done.values()}
        if models != {backend.model}:
            raise SystemExit(f"[{name}] existing predictions use model(s) {models}, now {backend.model}. "
                             f"Use a new --out folder.")
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    order = [a["alert_id"] for a in alerts]
    todo = [a for a in alerts if a["alert_id"] not in done
            or (args.retry_failed and done[a["alert_id"]].get("parse_error"))]
    print(f"[{name}] already done {len(order) - len(todo)}/{len(order)}, to run now {len(todo)}")

    retriever = get_retriever(args.rag_mode) if (use_rag and todo) else None
    stopped = None
    with out_path.open("a", encoding="utf-8") as f:
        for i, a in enumerate(todo):
            try:
                res = extract_event(a["alert_id"], a["text"], use_rag=use_rag, retriever=retriever,
                                    top_k=args.top_k, backend=backend)
            except LLMDailyLimitError as exc:
                stopped = exc
                break
            f.write(res.model_dump_json() + "\n")
            f.flush()                                   # saved now -> safe to stop at any time
            if _ee.FILL_LOG:                            # RAG SKU fills done by code (report statistic)
                with (out_dir / f"fill_log_{name}.jsonl").open("a", encoding="utf-8") as lf:
                    for rec in _ee.FILL_LOG:
                        lf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                _ee.FILL_LOG.clear()
            done[a["alert_id"]] = json.loads(res.model_dump_json())
            print(f"[{name}] {a['alert_id']}: in_scope={res.in_scope} events={len(res.events)} "
                  f"parse_error={res.parse_error} {res.latency_sec}s")
            if args.sleep > 0 and i < len(todo) - 1:
                time.sleep(args.sleep)

    _write_pred(out_path, done, order)
    results = [done[aid] for aid in order if aid in done]
    n = len(results)
    complete = n == len(order)
    summary = {
        **{k: meta[k] for k in ("route", "provider", "model", "prompt_version", "pipeline_version")},
        "n_alerts": len(order),
        "n_done": n,
        "complete": complete,
        "parse_error_count": sum(bool(r.get("parse_error")) for r in results),
        "parse_error_rate": round(sum(bool(r.get("parse_error")) for r in results) / n, 3) if n else None,
        "mean_latency_sec": round(sum(r.get("latency_sec") or 0 for r in results) / n, 3) if n else None,
        "input_tokens": sum(r.get("input_tokens") or 0 for r in results),
        "output_tokens": sum(r.get("output_tokens") or 0 for r in results),
    }
    (out_dir / f"summary_{name}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))
    if stopped is not None:
        print(f"\n[{name}] STOPPED: daily quota used up ({n}/{len(order)} done, saved).\n"
              f"  Provider message: {str(stopped)[:300]}\n"
              f"  Run the SAME command again later (e.g. tomorrow); finished alerts are skipped.")
    return complete


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--alerts", required=True, type=Path)
    p.add_argument("--mode", choices=["norag", "rag", "both"], default="both")
    p.add_argument("--rag-mode", choices=["tfidf", "embedding"], default="tfidf")
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--provider", choices=["groq", "xai", "anthropic"], default=None,
                   help="default: env LLM_PROVIDER or groq")
    p.add_argument("--model", default=None,
                   help="default: env GROQ_MODEL / GROK_MODEL / CLAUDE_MODEL or built-in")
    p.add_argument("--sleep", type=float, default=0.0,
                   help="seconds to pause after each alert (helps stay under Groq free-tier token/min limits)")
    p.add_argument("--split", default=None,
                   help='only run alerts whose "split" field equals this (use dev to tune the prompt, test for the final run)')
    p.add_argument("--limit", type=int, default=None,
                   help="random (seed 42) N alerts after --split (saves daily tokens)")
    p.add_argument("--out", type=Path, default=Path("outputs"))
    p.add_argument("--retry-failed", action="store_true",
                   help="on resume, also re-run alerts whose saved line has parse_error=True")
    args = p.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    alerts = load_alerts(args.alerts, args.split)
    if args.limit:
        import random
        random.Random(42).shuffle(alerts)      # reproducible mix of categories
        alerts = sorted(alerts[: args.limit], key=lambda a: a["alert_id"])
    if not alerts:
        raise SystemExit("No alerts to run (check --split and the 'split' field in the file).")
    print(f"{len(alerts)} alerts" + (f" (split={args.split})" if args.split else ""))
    backend = make_backend(args.provider, args.model)
    print(f"provider={backend.provider} model={backend.model}")
    routes = [r for r, on in ((False, args.mode in ("norag", "both")), (True, args.mode in ("rag", "both"))) if on]
    for use_rag in routes:
        if not run_route(alerts, use_rag, args, args.out, backend):
            raise SystemExit(2)          # stopped by the daily quota: do not start the next route
    print("All requested routes complete.")


if __name__ == "__main__":
    main()
