"""Turn source JSONL documents into retrievable chunks (all examples are synthetic)."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "data" / "documents.jsonl"
INDEX = ROOT / "index" / "chunks.jsonl"


def chunk_text(text: str, chunk_size: int = 380, overlap: int = 60) -> list[str]:
    if chunk_size <= overlap or overlap < 0:
        raise ValueError("chunk_size must be greater than overlap >= 0")
    text = text.strip()
    if not text:
        return []
    chunks = []
    pos = 0
    while pos < len(text):
        chunks.append(text[pos : pos + chunk_size])
        if pos + chunk_size >= len(text):
            break
        pos += chunk_size - overlap
    return chunks


def main() -> None:
    if not SOURCE.exists():
        raise FileNotFoundError(SOURCE)
    INDEX.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with SOURCE.open(encoding="utf-8") as f_in, INDEX.open("w", encoding="utf-8") as f_out:
        for line in f_in:
            if not line.strip():
                continue
            item = json.loads(line)
            if not item.get("doc_id") or not item.get("text"):
                raise ValueError("Each document needs doc_id and text")
            for i, chunk in enumerate(chunk_text(item["text"])):
                record = {
                    "doc_id": item["doc_id"],
                    "chunk_id": f"{item['doc_id']}-chunk-{i:03d}",
                    "title": item.get("title", ""),
                    "supplier_id": item.get("supplier_id"),
                    "category": item.get("category", ""),
                    "source_type": item.get("source_type", "unknown"),
                    "text": chunk,
                }
                f_out.write(json.dumps(record, ensure_ascii=False) + "\n")
                count += 1
    print(f"Built {count} chunks at {INDEX}")


if __name__ == "__main__":
    main()
