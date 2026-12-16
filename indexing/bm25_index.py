"""Step 2.6: build a BM25 index over chunks (search by exact words).

Usage:
    python -m indexing.bm25_index data/chunks.jsonl data/bm25.pkl
    python -m indexing.bm25_index data/chunks.jsonl data/bm25.pkl --query "жұма намазының шарттары"

Kazakh word forms are reduced to a common stem by keeping the first PREFIX_LEN
letters: "намазды", "намазға", "намаздың" -> "намаз".
"""
import argparse
import json
import pickle
import re

from rank_bm25 import BM25Okapi

PREFIX_LEN = 5
WORD = re.compile(r"[^\W\d_]+")


def tokenize(text):
    words = WORD.findall(text.lower().replace("i", "і"))
    return [w[:PREFIX_LEN] for w in words]


def build(chunks_path, out_path):
    with open(chunks_path, encoding="utf-8") as f:
        chunks = [json.loads(line) for line in f]
    ids = [c["id"] for c in chunks]
    bm25 = BM25Okapi([tokenize(c["embed_text"]) for c in chunks])
    with open(out_path, "wb") as f:
        pickle.dump({"ids": ids, "bm25": bm25}, f)
    print(f"indexed chunks: {len(ids)}")


def search(index_path, query, top_k=5):
    with open(index_path, "rb") as f:
        data = pickle.load(f)
    scores = data["bm25"].get_scores(tokenize(query))
    best = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
    return [(data["ids"][i], float(scores[i])) for i in best]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("chunks")
    ap.add_argument("index")
    ap.add_argument("--query", help="search the existing index instead of building it")
    args = ap.parse_args()
    if args.query:
        for chunk_id, score in search(args.index, args.query):
            print(f"{score:7.2f}  {chunk_id}")
    else:
        build(args.chunks, args.index)


if __name__ == "__main__":
    main()
