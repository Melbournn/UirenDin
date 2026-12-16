"""Step 2.3 (end): put summaries and keywords into chunks.

Usage:
    python -m indexing.merge_summaries data/chunks.jsonl data/summaries.jsonl

Rewrites chunks.jsonl in place: adds fields summary, keywords_kk, keywords_ru and
rebuilds embed_text = path + summary + keywords + text. Safe to run again: embed_text
is built from scratch every time, nothing is appended twice.
"""
import json
import sys

from indexing.summarize import text_hash


def main(chunks_path, summaries_path):
    with open(summaries_path, encoding="utf-8") as f:
        summaries = {r["id"]: r for r in map(json.loads, f)}  # last row per id wins
    with open(chunks_path, encoding="utf-8") as f:
        chunks = [json.loads(line) for line in f]

    missing = [c["id"] for c in chunks if c["id"] not in summaries]
    if missing:
        sys.exit(f"no summary for {len(missing)} chunks, e.g. {missing[:5]}")
    stale = [c["id"] for c in chunks if summaries[c["id"]].get("hash") != text_hash(c)]
    if stale:
        sys.exit(f"summary is for old text in {len(stale)} chunks, e.g. {stale[:5]}; run summarize.py")

    for c in chunks:
        s = summaries[c["id"]]
        c["summary"] = s["summary"]
        c["keywords_kk"] = s["keywords_kk"]
        c["keywords_ru"] = s["keywords_ru"]
        c["embed_text"] = "\n".join([
            f"{c['path']} (б. {c['page_start']})",
            c["summary"],
            ", ".join(c["keywords_kk"]),
            ", ".join(c["keywords_ru"]),
            c["text"],
        ])

    with open(chunks_path, "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    print(f"merged summaries into {len(chunks)} chunks")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
