# 給 Lucy｜RAG Repo 補件與資料比對（2026-12-06）

## 需要放到 repo 根目錄的檔案
- `query_rag.py`
- `evaluate_supplier_recall_v2.py`
- `requirements-embedding.txt`
- `verify_repo_snapshot.py`（純 Python；用來檢查資料一致性）
- `rag_reference_manifest.json`（上一個檢查器的參考指紋）

請先確認 repo 本來有 `rag_retriever.py`、`build_index.py`、`requirements.txt`、`data/documents.jsonl`，不要覆蓋現有團隊程式。

## 一行檢查 repo 資料是否真的等於先前 150/150 測試來源
在 repo 根目錄執行：

```bash
python verify_repo_snapshot.py
```

預期最後顯示 `PASS`。它會比對 repo 的 `sample210` 正式 150 筆、`hard` 150 筆及對應 Gold 是否與 Una 原始資料**內容完全一致**，以及 `documents.jsonl` 是否為原本 12 份。可在 Mac 或 Windows 執行，不必下載 12 萬筆原始檔、不需 sklearn/torch。注意：不檢查其餘 60 筆 Dev，也不驗證模型實作。

## 建立 RAG 索引及手動查詢

```bash
python -m pip install -r requirements-embedding.txt
python build_index.py
python query_rag.py --query '供應商 S02 對應哪些商品？' --mode tfidf --top-k 5
python query_rag.py --query '供應商 S02 對應哪些商品？' --mode embedding --top-k 5
```

Embedding 需首次網路下載 `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` 模型；之後用 cache。不同系統可能出現套件/CPU 差異。

## Repo 實際檔名的正式 Recall@5 重跑指令

```bash
python evaluate_supplier_recall_v2.py --mode tfidf --split test --confirm-test-locked --top-k 5 --require-count 150 --ids data/test_alert_ids.txt --incidents data/sample210_incidents.jsonl --gold data/sample210_gold_labels.jsonl --output outputs/03_test150
python evaluate_supplier_recall_v2.py --mode embedding --split test --confirm-test-locked --top-k 5 --require-count 150 --ids data/test_alert_ids.txt --incidents data/sample210_incidents.jsonl --gold data/sample210_gold_labels.jsonl --output outputs/03_test150
python evaluate_supplier_recall_v2.py --mode tfidf --split test --confirm-test-locked --top-k 5 --require-count 150 --incidents data/hard_incidents.jsonl --gold data/hard_gold_labels.jsonl --output outputs/02_hard150
python evaluate_supplier_recall_v2.py --mode embedding --split test --confirm-test-locked --top-k 5 --require-count 150 --incidents data/hard_incidents.jsonl --gold data/hard_gold_labels.jsonl --output outputs/02_hard150
```

評估結果輸出到指定資料夾，每次產生 CSV 明細與 JSON 總結。要重跑 Recall@3 將 `--top-k 5` 改成 `--top-k 3`，並改 `--output`（避免覆寫正式結果）。**這四條指令只有在 verify_repo_snapshot.py 顯示 PASS，且倉庫真的包含上述文件時，才可作為相同資料之重現說明。**

### 指標解釋
- 原始 Top-5 供應商文件 Macro Recall@5 = raw.macro_recall。
- 補查後的 Macro Recall = after_supplement.macro_recall，因為每個缺漏供應商可能額外補一份文件，所以**不是固定 Top-5 預算**。
- 本程式依組員 4 描述重現補查規則，但尚未直接與 `extract_event.py::_add_supplier_profiles` 做逐筆 parity test。LLM 的抽取 F1 和 in_scope accuracy 另行評估。
