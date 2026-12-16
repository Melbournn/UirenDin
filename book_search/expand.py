"""Step 3.6: turn the reranked chunks into sections, so a rule and its exceptions go together.

Usage:
    python -m book_search.expand "Намазды не бұзады?"

If any chunk of a section is scored FULL_SECTION_SCORE or higher, the whole section is
taken. Otherwise only the found chunks of that section are kept.
"""
import sys
from collections import defaultdict

from dotenv import load_dotenv
from openai import OpenAI
from qdrant_client import QdrantClient

from indexing import qdrant_index
from book_search import rerank

FULL_SECTION_SCORE = 7
GAP = "[...]"  # marks skipped chunks between two kept ones


def join_chunks(chunks):
    """Join chunks of one section, dropping the paragraph that neighbours share."""
    lines = chunks[0]["text"].split("\n")
    for prev, cur in zip(chunks, chunks[1:]):
        new = cur["text"].split("\n")
        if cur["chunk_index"] != prev["chunk_index"] + 1:
            lines.append(GAP)
        elif new[0] == lines[-1]:
            new = new[1:]
        lines += new
    return "\n".join(lines)


def expand(ranked, chunks_by_id):
    """(chunk, score) pairs -> list of sections, best first."""
    sections = defaultdict(list)
    for chunk in chunks_by_id.values():
        sections[chunk["section_id"]].append(chunk)

    found = defaultdict(list)
    for chunk, score in ranked:
        found[chunk["section_id"]].append((chunk, score))

    result = []
    for section_id, pairs in found.items():
        best = max(score for _, score in pairs)
        chunks = sections[section_id] if best >= FULL_SECTION_SCORE else [c for c, _ in pairs]
        chunks = sorted(chunks, key=lambda c: c["chunk_index"])
        result.append({
            "section_id": section_id,
            "path": chunks[0]["path"],
            "page_start": chunks[0]["page_start"],
            "page_end": chunks[-1]["page_end"],
            "score": best,
            "chunk_ids": [c["id"] for c in chunks],
            "text": join_chunks(chunks),
            "footnotes": {k: v for c in chunks for k, v in c["footnotes"].items()},
        })
    return sorted(result, key=lambda s: s["score"], reverse=True)


def find_sections(openai_client, qdrant, chunks_by_id, question):
    ranked = rerank.find_best(openai_client, qdrant, chunks_by_id, question)
    return expand(ranked, chunks_by_id)


def main(question):
    load_dotenv(".env")
    openai_client, qdrant = OpenAI(), QdrantClient(url=qdrant_index.QDRANT_URL)
    for s in find_sections(openai_client, qdrant, rerank.load_chunks(), question):
        print(f"{s['score']:>4}  {s['section_id']}  chunks: {len(s['chunk_ids'])}  "
              f"chars: {len(s['text'])}  {s['path']} (б. {s['page_start']}–{s['page_end']})")


if __name__ == "__main__":
    main(sys.argv[1])
