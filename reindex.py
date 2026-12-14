"""Step 2.7: rebuild everything from the PDF in one command.

Usage:
    python reindex.py

Order: chunker -> summarize -> merge_summaries -> bm25_index -> qdrant_index.
summarize.py only calls OpenAI for chunks whose text changed, so an unchanged book
costs only the embeddings (a few cents).
"""
import subprocess
import sys

BOOK = "Ислам-ғылымхалы-жасыл-кітап.pdf"
CHUNKS = "chunks.jsonl"
SUMMARIES = "summaries.jsonl"
BM25 = "bm25.pkl"

STEPS = [
    ["chunker.py", BOOK, CHUNKS],
    ["summarize.py", CHUNKS, SUMMARIES],
    ["merge_summaries.py", CHUNKS, SUMMARIES],
    ["bm25_index.py", CHUNKS, BM25],
    ["qdrant_index.py", CHUNKS],
]


def main():
    for step in STEPS:
        print(f"\n=== {step[0]} ===", flush=True)
        subprocess.run([sys.executable, *step], check=True)
    print("\nreindex done")


if __name__ == "__main__":
    main()
