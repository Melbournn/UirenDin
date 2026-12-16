"""Step 2.7: rebuild everything from the PDF in one command.

Usage:
    python -m indexing.reindex

Order: chunker -> summarize -> merge_summaries -> bm25_index -> qdrant_index.
summarize.py only calls OpenAI for chunks whose text changed, so an unchanged book
costs only the embeddings (a few cents).
"""
import subprocess
import sys

BOOK = "data/Ислам-ғылымхалы-жасыл-кітап.pdf"
CHUNKS = "data/chunks.jsonl"
SUMMARIES = "data/summaries.jsonl"
BM25 = "data/bm25.pkl"

STEPS = [
    ["indexing.chunker", BOOK, CHUNKS],
    ["indexing.summarize", CHUNKS, SUMMARIES],
    ["indexing.merge_summaries", CHUNKS, SUMMARIES],
    ["indexing.bm25_index", CHUNKS, BM25],
    ["indexing.qdrant_index", CHUNKS],
]


def main():
    for step in STEPS:
        print(f"\n=== {step[0]} ===", flush=True)
        subprocess.run([sys.executable, "-m", *step], check=True)
    print("\nreindex done")


if __name__ == "__main__":
    main()
