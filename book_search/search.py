"""Steps 3.1–3.4: find candidate chunks in the book for a user question.

Usage:
    python -m book_search.search "Нарушает ли сон омовение?"

Order: translate the question to Kazakh if needed -> vector search and BM25 for
every query variant -> merge all lists with Reciprocal Rank Fusion.
"""
import re
import sys

from dotenv import load_dotenv
from openai import OpenAI
from qdrant_client import QdrantClient

from indexing import bm25_index
from indexing import qdrant_index

TRANSLATE_MODEL = "gpt-5.4-mini"
BM25_PATH = "data/bm25.pkl"
CANDIDATES = 50  # per search, per query variant
RRF_K = 60  # standard RRF constant

KAZAKH_LETTERS = re.compile(r"[әғқңөұүһі]", re.IGNORECASE)

TRANSLATE_SYSTEM = (
    "Сен Ислам фикһы (Ханафи мәзһабы) бойынша сұрақтарды қазақ тіліне аударасың. "
    "Қазақша діни терминдерді қолдан (мысалы: омовение → дәрет, пост → ораза, "
    "месячные → етеккір). Сұраққа жауап берме, ештеңе қоспа. "
    "Егер сұрақ қазақша болса, оны дұрыс қазақ әріптерімен қайта жаз. "
    "Тек сұрақтың өзін қайтар."
)


def query_variants(openai_client, question):
    """3.1: the question itself, plus its Kazakh translation if it is not in Kazakh."""
    if KAZAKH_LETTERS.search(question):
        return [question]
    resp = openai_client.chat.completions.create(
        model=TRANSLATE_MODEL,
        messages=[{"role": "system", "content": TRANSLATE_SYSTEM},
                  {"role": "user", "content": question}],
    )
    return list(dict.fromkeys([question, resp.choices[0].message.content.strip()]))


def vector_search(openai_client, qdrant, queries, limit=CANDIDATES):
    """3.2: one ranked list of chunk ids per query."""
    return [
        [p.payload["id"] for p in
         qdrant.query_points(qdrant_index.COLLECTION, query=vector, limit=limit).points]
        for vector in qdrant_index.embed(openai_client, queries)
    ]


def bm25_search(queries, limit=CANDIDATES):
    """3.3: one ranked list of chunk ids per query; chunks without common words are dropped."""
    return [
        [chunk_id for chunk_id, score in bm25_index.search(BM25_PATH, q, limit) if score > 0]
        for q in queries
    ]


def rrf(ranked_lists):
    """3.4: merge ranked lists into one list of (chunk_id, score) without duplicates."""
    scores = {}
    for ids in ranked_lists:
        for rank, chunk_id in enumerate(ids, 1):
            scores[chunk_id] = scores.get(chunk_id, 0) + 1 / (RRF_K + rank)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)


def find_candidates(openai_client, qdrant, question):
    queries = query_variants(openai_client, question)
    return rrf(vector_search(openai_client, qdrant, queries) + bm25_search(queries))


def main(question):
    load_dotenv(".env")
    openai_client, qdrant = OpenAI(), QdrantClient(url=qdrant_index.QDRANT_URL)
    candidates = find_candidates(openai_client, qdrant, question)
    print(f"candidates: {len(candidates)}")
    for chunk_id, score in candidates[:10]:
        print(f"{score:.4f}  {chunk_id}")


if __name__ == "__main__":
    main(sys.argv[1])
