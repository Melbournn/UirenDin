"""Step 2.8: check both indexes on test questions with known answer sections.

Usage:
    python -m evals.eval_search evals/eval_questions.json

For every question: does an expected section appear at place 1 / in the top 5
of the vector search, of BM25, and of at least one of them?
"""
import json
import sys

from dotenv import load_dotenv
from openai import OpenAI
from qdrant_client import QdrantClient

from indexing import bm25_index
from indexing import qdrant_index

TOP_K = 5


def section_of(chunk_id):
    return chunk_id.split("_")[0]


def vector_search(openai_client, qdrant, query):
    vector = qdrant_index.embed(openai_client, [query])[0]
    hits = qdrant.query_points(qdrant_index.COLLECTION, query=vector, limit=TOP_K).points
    return [section_of(h.payload["id"]) for h in hits]


def bm25_search(query):
    return [section_of(cid) for cid, _ in bm25_index.search("data/bm25.pkl", query, TOP_K)]


def main(questions_path):
    load_dotenv(".env")
    openai_client, qdrant = OpenAI(), QdrantClient(url=qdrant_index.QDRANT_URL)
    with open(questions_path, encoding="utf-8") as f:
        questions = json.load(f)

    score = {k: [0, 0] for k in ("vector", "bm25", "any")}
    for item in questions:
        expect = set(item["expect"])
        vec = vector_search(openai_client, qdrant, item["q"])
        bm = bm25_search(item["q"])
        hit = lambda xs: (bool(xs) and xs[0] in expect, bool(expect & set(xs)))
        results = {"vector": hit(vec), "bm25": hit(bm)}
        results["any"] = (results["vector"][0] or results["bm25"][0],
                          results["vector"][1] or results["bm25"][1])
        for k, (top1, top5) in results.items():
            score[k][0] += top1
            score[k][1] += top5
        mark = lambda r: "✅" if r[0] else ("🟡" if r[1] else "❌")
        print(f"vec {mark(results['vector'])}  bm25 {mark(results['bm25'])}  {item['q']}")

    n = len(questions)
    print(f"\n{'':8}{'top-1':>10}{'top-5':>10}")
    for k, (top1, top5) in score.items():
        print(f"{k:8}{top1:>6}/{n}{top5:>7}/{n}")
    print("\n✅ = expected section first, 🟡 = in top 5, ❌ = not in top 5")


if __name__ == "__main__":
    main(sys.argv[1])
