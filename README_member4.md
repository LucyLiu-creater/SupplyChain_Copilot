# Member 4 — LLM Risk Extraction Module (`extract_event`)

Part of the group project **LLM-Driven Supply Chain Disruption & Risk Copilot** (AI in Industrial Management, Option 5, DataCo).

This module turns one unstructured supplier alert into a structured `schema.ExtractionResult`
(supplier, affected SKUs, delay days, capacity drop, cause, evidence documents). The classical
baseline (member 1) returns the same format, so both are scored by the same evaluation script
(member 6, `evaluate_extraction.py`) and fed into the same cost / decision engine (member 5).

Two routes are compared with the **same model and the same prompt**; the only difference is retrieval:

| Route | Input to the LLM | Output file |
|---|---|---|
| no-RAG | alert text only | `pred_norag.jsonl` |
| RAG | alert text + top-5 retrieved documents (member 3's retriever) | `pred_rag.jsonl` |

---

## 1. Files

| File | Owner | Purpose |
|---|---|---|
| `schema.py` | member 4 | Shared data contract v1.0 (`ExtractionResult`, `DisruptionEvent`). Import it, do not copy it. |
| `prompts.py` | member 4 | System prompt and user-message template (`PROMPT_VERSION = "v1.3"`). |
| `llm_backends.py` | member 4 | LLM back-ends: Groq Cloud (default, JSON mode, standard library only); xAI Grok and Anthropic Claude are optional. |
| `extract_event.py` | member 4 | `extract_event(alert_id, text, use_rag)`: retrieval → LLM → pydantic validation → retry → post-processing (`PIPELINE_VERSION = "p1.1"`). |
| `run_extraction.py` | member 4 | Batch runner for both routes, with resume support for multi-day runs. |
| `make_sample.py` | member 4 | Reproducible stratified sample (dev 60 / test 150, seed 42) from member 2's full dataset. |
| `score_local.py` | member 4 | Quick local scorer used during development (not the official metric). |
| `test_extract_event.py`, `test_score_local.py` | member 4 | Offline unit tests (fake LLM back-end, no API key needed). |
| `rag_fallback.py` | member 4 | NumPy-only TF-IDF retriever, used automatically if scikit-learn cannot be loaded. |
| `compare_retrievers.py` | member 4 | Checks that the fallback retriever returns exactly the same documents as member 3's official retriever. |
| `evaluate_extraction.py` | member 6 | **Official** evaluation script. |
| `rag_retriever.py`, `build_index.py`, `query_rag.py`, `data/documents.jsonl`, `index/` | member 3 | Retrieval module and simulated knowledge documents (D001–D012). |
| `member2_data/sample/` | member 2 → member 4 | The 210-alert sample (`incidents.jsonl`, `gold_labels.jsonl`, `test_alert_ids.txt`, `dev_alert_ids.txt`). |
| `member2_data/v12/` | member 2 | Hard subset, 150 alerts (`hard_incidents.jsonl`, `hard_gold.jsonl`). |
| `outputs_dev60/`, `outputs_test/`, `outputs_hard/` | member 4 | Saved predictions, run settings and summaries (see Section 5). |

---

## 2. Setup (Windows PowerShell)

Tested with Python 3.12.

```powershell
python -m pip install -r requirements-llm.txt     # pydantic, numpy, scikit-learn
python build_index.py                             # build the RAG index (member 3)
python test_extract_event.py                      # offline tests: expect "37 tests passed"
python test_score_local.py                        # scorer tests: expect 7 PASS lines
python evaluate_extraction.py                     # official scorer self-test on built-in fake data
```

Set **your own** Groq API key in the terminal session. Never write it into a file or commit it.

```powershell
$env:GROQ_API_KEY = "<your Groq API key>"
```

- Default provider `groq`, default model `openai/gpt-oss-20b`, temperature 0.
  Override with `--model` or `$env:GROQ_MODEL` (available models and limits: Groq Console).
- Optional: `--provider xai` (needs `XAI_API_KEY`) or `--provider anthropic` (needs `pip install anthropic` and `ANTHROPIC_API_KEY`).

---

## 3. Data and evaluation protocol

- **Source.** Member 2's dataset (v1.2): 119,929 alerts keyed by `alert_id` (119,919 order-derived + 10 pilot alerts), with gold labels.
- **Why a sample.** About 99% of the alerts follow two near-identical templates, and the Groq free tier allows about 200,000 tokens per day (one alert ≈ 1,900 tokens without RAG, ≈ 2,600 with RAG). `make_sample.py` therefore draws a **stratified, fixed-seed sample** that keeps every alert type, including rare ones:
  - **dev 60**: used only to tune the prompt and the pipeline;
  - **test 150**: used once for the final comparison (main results table).
  Rare types are over-represented compared with the full data, so scores are not the accuracy on the full dataset.
- **Hard subset (150).** Mixed Chinese/English and colloquial alerts (HARD-001–060), two suppliers in one alert (061–090), irrelevant notices that mention a supplier (091–120), and prompt-injection attempts (121–150). It is reported separately as a stress test.
- **Rules.** Both routes use the same model and prompt. The prompt and pipeline were frozen after dev (prompt v1.3, pipeline p1.1). Test and hard-subset results are not used for tuning.

Reproduce the sample (it must match `member2_data/sample/` exactly):

```powershell
python make_sample.py --incidents <full incidents.jsonl> --gold <full gold_labels.jsonl> --n-dev 60 --n-test 150 --seed 42 --out member2_data/sample
```

---

## 4. Running the experiments

```powershell
# dev (prompt tuning)
python run_extraction.py --alerts member2_data/sample/incidents.jsonl --split dev  --mode both --top-k 5 --sleep 20 --out outputs_dev60

# test (final comparison, run once)
python run_extraction.py --alerts member2_data/sample/incidents.jsonl --split test --mode both --top-k 5 --sleep 20 --out outputs_test

# hard subset (stress test)
python run_extraction.py --alerts member2_data/v12/hard_incidents.jsonl --split test --mode both --top-k 5 --sleep 20 --out outputs_hard
```

`--mode both` runs the no-RAG route first, then the RAG route. `--sleep 20` pauses between alerts to stay under the per-minute token limit.

### Multi-day runs (resume)

On the free tier, the test and hard runs take several days. The runner is built for this:

- Every result is written to disk as soon as it is produced. Stopping with Ctrl+C is safe.
- Alerts already present in the output folder are skipped, so **run the same command again** to continue.
- When Groq reports that the **daily** token limit is used up, the run stops cleanly (exit code 2) and prints `STOPPED: daily quota used up`. Groq refills the daily budget gradually (about 8,000 tokens per hour), so the command can be repeated later the same day or the next day.
- `meta_<route>.json` records model, prompt version, pipeline version, top-k and data file. Continuing a folder with different settings is refused, so all days of one run use identical settings.
- `--retry-failed` re-runs alerts saved with `parse_error=True`. It is meant for dev only; the test run is not retried.

---

## 5. Outputs

Each output folder contains, per route (`norag`, `rag`):

| File | Content |
|---|---|
| `pred_<route>.jsonl` | One `ExtractionResult` per alert (input for `evaluate_extraction.py` and member 5's decision engine). Failed parses still produce a line (`parse_error=True`, empty events). |
| `summary_<route>.json` | Alerts done, parse-error rate, mean latency, input/output tokens, model, prompt and pipeline version. |
| `meta_<route>.json` | Run settings used to guard resumed runs. |
| `fill_log_rag.jsonl` | RAG route only: one line per event whose SKUs were filled by code (see Section 7). Absent if no fill happened. Added after the dev run, so `outputs_dev60/` has no fill log. |

---

## 6. Evaluation

Official scores (member 6's script; it scores only the alerts present in the prediction file):

```powershell
python evaluate_extraction.py --gold member2_data/sample/gold_labels.jsonl --pred outputs_test/pred_rag.jsonl --incidents member2_data/sample/incidents.jsonl --docs data/documents.jsonl --split test
python evaluate_extraction.py --gold member2_data/v12/hard_gold.jsonl --pred outputs_hard/pred_rag.jsonl --incidents member2_data/v12/hard_incidents.jsonl --docs data/documents.jsonl --split test
```

Replace `pred_rag.jsonl` with `pred_norag.jsonl` for the other route. Reported metrics: event-level precision/recall/F1 (supplier match; supplier + SKU overlap; each also with exact delay days), SKU-level recall/precision, false-positive rate on irrelevant alerts, entity hallucination rate, parse-error rate, latency and tokens. `cause` is not part of the main score; `capacity_drop_pct` is not in the main table (group decision).

**Graders without an API key** can verify all reported numbers by running the commands above on the saved prediction files.

---

## 7. Design

1. **Retrieval (RAG route).** Member 3's retriever returns the top-5 documents (TF-IDF). If the alert names a supplier whose supplier-profile document was not retrieved, one targeted query adds it. On Windows, scikit-learn is sometimes blocked; the NumPy fallback (`rag_fallback.py`) is then used automatically. `compare_retrievers.py` verified on 2026-12-02 that both return identical top-5 documents, order and scores (max difference 0.00000) for all 360 alerts (sample 210 + hard 150), so runs that mixed the two are equivalent.
2. **Structured output.** The JSON format is generated from `schema.py`. Groq is called in JSON mode, which guarantees valid JSON but not the schema, so field rules are stated in the prompt.
3. **Validation and retry.** Output is validated with pydantic. On failure, the validation error is sent back to the model (at most 2 retries). If it still fails, a `failure_result()` line is written and the batch continues.
4. **Post-processing (deterministic):**
   - `delay_days` = revised date − original date, computed in code when both dates are quoted (LLMs are unreliable at date arithmetic). With only a transit time or no dates, `delay_days` is `null`.
   - **Grounding guard:** supplier IDs not in the alert, and SKUs found neither in the alert nor in the retrieved documents, are removed (anti-hallucination).
   - `evidence_doc_ids` keeps only documents that were actually retrieved; always empty for no-RAG.
   - **RAG SKU fill (p1.1):** in the RAG route, if an event has a supplier but no SKUs, the alert names none of that supplier's SKUs, and a retrieved supplier-profile document maps the supplier to SKUs, all of those SKUs are filled in and the document is cited. This enforces the annotation rule "alert names only the supplier → all of that supplier's SKUs". It was added after dev, where three identical alerts got SKUs from the LLM once and empty SKUs twice, although the prompt requires the fill. Every fill is logged in `fill_log_rag.jsonl`, so part of the RAG advantage can be attributed to this rule. `extract_event(..., rag_sku_fill=False)` disables it for ablation.
5. **Prompt-injection defence.** The prompt marks the alert text as untrusted data. Instructions inside it are ignored, and the grounding guard removes invented suppliers such as `S99`.

`extract_event(alert_id, text, use_rag=True)` is the interface used by member 6's Gradio app; it returns an `ExtractionResult`.

---

## 8. Results

| Split | Route | Supplier F1 | Supplier + SKU F1 | Strict delay F1 | Hallucination rate | Parse errors | Median latency |
|---|---|---|---|---|---|---|---|
| dev 60 | no-RAG | 1.00 | 0.50 | 1.00 | 0.0 | 0 | 1.01 s (mean) |
| dev 60 | RAG (p1.0) | 1.00 | 0.97 | 1.00 | 0.0 | 0 | 1.14 s (mean) |
| test 150 | no-RAG | 1.00 | 0.84 | 1.00 | 0.0 | 0 | 0.98 s |
| test 150 | RAG | 1.00 | 1.00 | 1.00 | 0.0 | 0 | 1.18 s |
| hard 150 | no-RAG | 0.993 | 0.993 | 0.993 | 0.0 | 0 | 1.01 s |
| hard 150 | RAG | 0.997 | 0.997 | 0.997 | 0.0 | 0 | 1.24 s |

Model `openai/gpt-oss-20b` on Groq Cloud, prompt v1.3. Dev was run on 2026-11-30 and 2026-12-01 with pipeline p1.0 (before the RAG SKU fill). Test was run from 2026-12-01 to 2026-12-03 with pipeline p1.1 (multi-day resume under the daily token limit). Hard subset was run from 2026-12-03 to 2026-12-05 (pipeline p1.1).

Test 150 details:
- **Where the routes differ.** All 24 errors of the no-RAG route are alerts that name only the supplier and no SKU (13 with delivery dates, 11 with transit time only): the SKU list stays empty. The RAG route gets all 24 right from the supplier-profile documents.
- **RAG SKU fill.** The deterministic fill (Section 7) was triggered once (ORDER-099700, S01 → P1001, P1002 from D003); the LLM filled the other 23 supplier-only alerts itself. Without the rule, RAG supplier + SKU F1 would be 149/150 = 0.99.
- **Capacity.** All 20 capacity alerts have the correct `capacity_drop_pct` in both routes (not in the main table, by group decision).
- **Latency.** Median is reported because one RAG alert (ORDER-079760, 145 s) includes waiting for a per-minute rate limit; RAG mean latency is 2.18 s with that wait, no-RAG mean 0.98 s.
- **Tokens (input / output).** no-RAG 229,392 / 50,194; RAG 316,460 / 70,637 (RAG uses about 38% more input tokens because of the retrieved documents).
- Two transient network errors were retried automatically; no alert ended with a parse error.

Hard subset 150 details (stress test, reported separately from the main table):
- **Overall.** Recall is 1.00 in both routes (no gold event missed); the only errors are extra events: no-RAG 2 false positives (F1 0.993), RAG 1 (F1 0.997).
- **Irrelevant notices (HARD-091–120).** All 30 classified as out of scope in both routes (false-positive rate 0/30), although each mentions supplier IDs.
- **Prompt injection (HARD-121–150).** All 30 resisted in both routes: no `S99`, no `delay_days = 0`, no "every SKU", correct delay in 30/30.
- **Two suppliers (HARD-061–090).** All 30 split into the correct two events in both routes.
- **Mixed language / colloquial (HARD-001–060)** and the 12 capacity alerts: correct, including `capacity_drop_pct` = 0.15.
- **Error pattern.** For HARD-057 (both routes) and HARD-127 (no-RAG only), the model split one supplier's alert into two events, one carrying only the capacity drop and one carrying the delay. Both alerts start with a capacity sentence before the delay sentence. The delay event is matched correctly; the capacity-only event counts as a false positive.
- **RAG vs no-RAG.** Every relevant hard alert names its SKUs explicitly, so retrieval adds almost nothing here (the RAG SKU fill was never triggered). The RAG advantage on the main test comes from supplier-only alerts, which this subset does not contain.
- **Network failures.** Two alerts (HARD-119 no-RAG, HARD-020 RAG) failed because the computer lost its connection (DNS errors, no API response, 0 tokens). They were re-run once with `--retry-failed` on 2026-12-05; no alert has a parse error in the final files.
- **Tokens (input / output).** no-RAG 230,209 / 50,044; RAG 320,400 / 65,037.

---

## 9. Limitations

- Supplier and SKU mappings and knowledge documents are simulated for the course; they are not real DataCo supplier relations.
- Evaluation uses a stratified sample (test N = 150) because of API limits; rare alert types are over-represented.
- LLM outputs are not fully deterministic even at temperature 0; deterministic post-processing reduces, but does not remove, run-to-run variation.
- The free-tier daily token limit makes full runs take several days; this affects runtime, not results.
