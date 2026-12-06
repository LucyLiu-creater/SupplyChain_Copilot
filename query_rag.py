"""CLI: python query_rag.py --query '供應商 S001 供應哪些商品？'"""
import argparse
import json
from rag_retriever import Retriever


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--query", required=True)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--mode", choices=["tfidf", "embedding"], default="tfidf")
    args = parser.parse_args()
    retriever = Retriever(mode=args.mode)
    print(json.dumps(retriever.retrieve(args.query, top_k=args.top_k), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
