"""Part 4: find the answer on the trusted sites.

Usage:
    python -m site_search.sites "Татуировка жасатуға бола ма?"

Order: Tavily search -> page texts -> BM25 picks the chunks -> reranker -> answer check and judge.
The last three steps are the same as for the book.
"""
import os
import sys
from urllib.parse import parse_qsl, urlsplit

from dotenv import load_dotenv
from openai import OpenAI
from rank_bm25 import BM25Okapi

from book_search import check, expand, judge, rerank, search
from indexing.bm25_index import tokenize
from site_search import pages, tavily

MAX_PAGES = 10
RERANK_INPUT = 20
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
    "«Ислам ғылымхалы» кітабының бөлімдері": "сенімді діни сайттар беттерінің мәтіні",
})
JUDGE_SYSTEM = adapt(judge.SYSTEM, {"кітаптан алынған": "діни сайттардан алынған"})


def url_key(url):
    """The same page with www, http or tracking parameters gets the same key."""
    parts = urlsplit(url)
    query = sorted((k, v) for k, v in parse_qsl(parts.query) if not k.startswith(TRACKING))
    return parts.hostname.removeprefix("www."), parts.path.rstrip("/"), tuple(query)


def find_pages(api_key, queries, domains):
    """One Tavily request per query; the lists are mixed by rank, repeated pages are dropped."""
    lists = [tavily.search(api_key, q, domains) for q in queries]
    found = {}
    for rank in range(max(map(len, lists))):
        for results in lists:
            if rank < len(results):
                found.setdefault(url_key(results[rank]["url"]), results[rank])
    return list(found.values())[:MAX_PAGES]


def pick_chunks(chunks, queries):
    """Up to RERANK_INPUT chunks with the most words of the question."""
    if len(chunks) <= RERANK_INPUT:
        return chunks
    bm25 = BM25Okapi([tokenize(c["path"] + "\n" + c["text"]) for c in chunks])
    scores = [max(s) for s in zip(*(bm25.get_scores(tokenize(q)) for q in queries))]
    best = sorted(range(len(chunks)), key=lambda i: scores[i], reverse=True)[:RERANK_INPUT]
    return [chunks[i] for i in best]


def search_sites(openai_client, api_key, question):
    """question -> (check result, sections), like check.search_book(); both also have "url"."""
    domains = tavily.load_domains()
    queries = search.query_variants(openai_client, question)
    chunks = pages.load_chunks(find_pages(api_key, queries, domains), domains)
    ranked = rerank.rerank(openai_client, question, pick_chunks(chunks, queries), RERANK_SYSTEM)
    sections = expand.expand(ranked, {c["id"]: c for c in chunks})[:MAX_SECTIONS]
    urls = {c["section_id"]: c["url"] for c in chunks}
    for s in sections:
        s["url"] = urls[s["section_id"]]
    result = check.check(openai_client, question, sections, CHECK_SYSTEM, JUDGE_SYSTEM)
    for q in result["quotes"]:
        q["url"] = urls[q["section_id"]]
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
