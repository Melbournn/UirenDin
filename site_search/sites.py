"""Part 4: find the answer on the trusted sites.

Usage:
    python -m site_search.sites "Татуировка жасатуға бола ма?"

Order: Tavily search -> page texts -> chunks closest in meaning -> reranker -> answer check and judge.
The last three steps are the same as for the book.
"""
import os
import sys
from collections import defaultdict
from urllib.parse import parse_qsl, urlsplit

import numpy as np
from dotenv import load_dotenv
from openai import OpenAI
from rank_bm25 import BM25Okapi

from book_search import check, expand, rerank, search
from indexing import qdrant_index
from indexing.bm25_index import tokenize
from site_search import pages, tavily

MAX_PAGES = 10
RERANK_INPUT = 10
MAX_PAGE_CHUNKS = 5  # of one page are compared by meaning, so that a whole book does not cost much
MAX_SECTIONS = 5
TRACKING = ("sa", "ved", "usg", "fbclid", "gclid", "utm_")


def adapt(prompt, changes):
    """The prompt of part 3 with the words about the book replaced."""
    for old, new in changes.items():
        if prompt.count(old) != 1:
            raise ValueError(f"prompt has changed, not found once: {old}")
        prompt = prompt.replace(old, new)
    return prompt


RERANK_SYSTEM = adapt(rerank.SYSTEM, {
    "«Ислам ғылымхалы» (Ханафи мәзһабы) кітабы бойынша": "сенімді діни сайттар бойынша",
    "кітаптың нөмірленген": "сайт беттерінің нөмірленген",
})
CHECK_SYSTEM = adapt(check.SYSTEM, {
    "«Ислам ғылымхалы» кітабының нөмірленген бөлімдері": "сенімді діни сайттар беттерінің нөмірленген мәтіндері",
})


def url_key(url):
    """The same page with www, http or tracking parameters gets the same key."""
    parts = urlsplit(url)
    query = sorted((k, v) for k, v in parse_qsl(parts.query) if not k.startswith(TRACKING))
    return parts.hostname.removeprefix("www."), parts.path.rstrip("/"), tuple(query)


def find_pages(api_key, query, domains, seen):
    """One Tavily request; repeated pages and pages of the previous attempt (seen) are dropped."""
    found = {}
    for result in tavily.search(api_key, query, domains):
        key = url_key(result["url"])
        if key not in seen:
            found.setdefault(key, result)
    seen.update(found)
    return list(found.values())[:MAX_PAGES]


def chunk_text(chunk):
    return chunk["path"] + "\n" + chunk["text"]


def limit_pages(chunks, queries):
    """Of a very long page keep only the MAX_PAGE_CHUNKS chunks with the most words of the question."""
    by_page = defaultdict(list)
    for c in chunks:
        by_page[c["url"]].append(c)
    kept = []
    for page in by_page.values():
        if len(page) > MAX_PAGE_CHUNKS:
            bm25 = BM25Okapi([tokenize(chunk_text(c)) for c in page])
            scores = np.max([bm25.get_scores(tokenize(q)) for q in queries], axis=0)
            page = [page[i] for i in sorted(np.argsort(-scores, kind="stable")[:MAX_PAGE_CHUNKS])]
        kept += page
    return kept


def pick_chunks(openai_client, chunks, queries):
    """Up to RERANK_INPUT chunks closest in meaning to any form of the question."""
    if len(chunks) <= RERANK_INPUT:
        return chunks
    chunks = limit_pages(chunks, queries)
    vectors = np.array(qdrant_index.embed(openai_client, queries + [chunk_text(c) for c in chunks]))
    scores = (vectors[:len(queries)] @ vectors[len(queries):].T).max(axis=0)
    return [chunks[i] for i in np.argsort(-scores, kind="stable")[:RERANK_INPUT]]


def read_pages(openai_client, question, queries, found, domains):
    """Found pages -> (check result, sections)."""
    chunks = pages.load_chunks(found, domains)
    picked = pick_chunks(openai_client, chunks, queries.all())
    ranked = rerank.rerank(openai_client, question, picked, RERANK_SYSTEM)
    sections = expand.expand(ranked, {c["id"]: c for c in chunks})[:MAX_SECTIONS]
    urls = {c["section_id"]: c["url"] for c in chunks}
    for s in sections:
        s["url"] = urls[s["section_id"]]
    result = check.check(openai_client, question, sections, CHECK_SYSTEM)
    for q in result["quotes"]:
        q["url"] = urls[q["section_id"]]
    return result, sections


def search_sites(openai_client, api_key, question):
    """question -> (check result, sections), like check.search_book(); both also have "url".

    A Russian question is searched in Kazakh first and in Russian only if nothing was found.
    """
    domains = tavily.load_domains()
    queries = search.understand(openai_client, question)
    seen = set()
    for query in queries.for_sites():
        found = find_pages(api_key, query, domains, seen)
        result, sections = read_pages(openai_client, question, queries, found, domains)
        if result["match"] != "none":
            break
    return result, sections


def main(question):
    load_dotenv(".env")
    result, sections = search_sites(OpenAI(), os.environ["TAVILY_API_KEY"], question)
    print(f"match: {result['match']} ({result['reason']})")
    for q in result["quotes"]:
        print(f"quote [{q.get('match', '-')}] {q['url']}\n    {q['text']}")
        if q.get("why"):
            print(f"    why: {q['why']}")
    for s in sections:
        print(f"{s['score']:>4}  {s['path']}  {s['url']}")


if __name__ == "__main__":
    main(sys.argv[1])
