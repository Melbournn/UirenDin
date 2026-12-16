"""Steps 4.4–4.5: search only the trusted sites from sites.json with Tavily.

Usage:
    python -m site_search.tavily "Кешігіп қосылған адам сәнә дұғасын оқи ма?"

One request costs 2 Tavily credits: "advanced" finds Kazakh pages that "basic" misses. TAVILY_API_KEY is read from .env.
"""
import json
import os
import sys
from pathlib import Path
from urllib.parse import urlsplit

import httpx
from dotenv import load_dotenv

API_URL = "https://api.tavily.com/search"
SITES_PATH = Path(__file__).with_name("sites.json")
MAX_RESULTS = 10
TIMEOUT = 30  # seconds


def load_domains(path=SITES_PATH):
    return json.loads(path.read_text(encoding="utf-8"))["allowed_domains"]


def is_allowed(url, domains):
    """True only for a trusted domain itself or its subdomain (www.muftyat.kz)."""
    try:
        parts = urlsplit(url)
        host = (parts.hostname or "").rstrip(".")
    except ValueError:
        return False
    return parts.scheme in ("http", "https") and any(
        host == d or host.endswith("." + d) for d in domains
    )


def search(api_key, query, domains, max_results=MAX_RESULTS):
    """Return [{"url", "title", "snippet", "score"}], trusted sites only, best first."""
    resp = httpx.post(
        API_URL,
        headers={"Authorization": f"Bearer {api_key}"},
        json={
            "query": query,
            "search_depth": "advanced",
            "include_domains": domains,
            "max_results": max_results,
        },
        timeout=TIMEOUT,
    )
    resp.raise_for_status()
    return [
        {"url": r["url"], "title": r.get("title") or "", "snippet": r.get("content") or "",
         "score": r.get("score")}
        for r in resp.json()["results"]
        if is_allowed(r["url"], domains)  # do not rely on Tavily's own filter
    ]


def main(query):
    load_dotenv(".env")
    for r in search(os.environ["TAVILY_API_KEY"], query, load_domains()):
        print(f"{r['score']:.2f}  {r['url']}\n      {r['title']}")
        print(f"      {r['snippet'][:200]!r}")


if __name__ == "__main__":
    main(sys.argv[1])
