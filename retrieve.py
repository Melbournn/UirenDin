"""Step 4.2: search the book first and go to the trusted sites only if the book is not enough.

Usage:
    python retrieve.py "Суды қалай ішу керек?"

Match in the book: full -> book only; partial -> book and sites; none -> sites only.
"""
import os
import sys

from dotenv import load_dotenv
from openai import OpenAI
from qdrant_client import QdrantClient

from book_search import check, rerank
from indexing import qdrant_index
from site_search import sites


def retrieve(openai_client, qdrant, chunks_by_id, tavily_key, question):
    """Return {"book": (result, sections), "sites": (result, sections) or None}."""
    book = check.search_book(openai_client, qdrant, chunks_by_id, question)
    if book[0]["match"] == "full":
        return {"book": book, "sites": None}
    return {"book": book, "sites": sites.search_sites(openai_client, tavily_key, question)}


def main(question):
    load_dotenv(".env")
    openai_client, qdrant = OpenAI(), QdrantClient(url=qdrant_index.QDRANT_URL)
    found = retrieve(openai_client, qdrant, rerank.load_chunks(), os.environ["TAVILY_API_KEY"], question)
    for source, answer in found.items():
        if answer is None:
            print(f"== {source}: not searched")
            continue
        result, _ = answer
        print(f"== {source}: {result['match']} ({result['reason']})")
        for q in result["quotes"]:
            print(f"  [{q.get('match', '-')}] {q.get('url') or q['path']}\n      {q['text']}")


if __name__ == "__main__":
    main(sys.argv[1])
