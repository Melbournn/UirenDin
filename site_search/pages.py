"""Steps 4.6–4.7: download the found pages, keep the main text and split it into chunks.

A chunk has the same fields as a book chunk, so rerank.py, expand.py and check.py work with it.
"""
from concurrent.futures import ThreadPoolExecutor
from html.parser import HTMLParser
from urllib.parse import urljoin, urlsplit, urlunsplit

import httpx

from indexing.chunker import MAX_CHARS, split_long
from site_search import tavily

TIMEOUT = 10  # seconds
MAX_BYTES = 3_000_000
MAX_REDIRECTS = 5
MIN_TEXT = 200  # shorter text means that the page was not read properly
SECTION_CHUNKS = 4  # long page -> several sections, so that step 3.6 does not take all of it
HEADERS = {"User-Agent": "Mozilla/5.0"}

SKIP = {"script", "style", "noscript", "template", "svg", "nav", "header", "footer", "aside",
        "form", "select", "button", "iframe", "head"}
BLOCK = {"p", "div", "br", "li", "ul", "ol", "tr", "td", "th", "table", "section", "article", "main",
         "h1", "h2", "h3", "h4", "h5", "h6", "blockquote", "pre", "hr", "dt", "dd", "figcaption"}


class TextParser(HTMLParser):
    """Collects text lines; lines made mostly of links (menus, "read also") are dropped."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.skip, self.in_link = [], False
        self.line, self.link_chars, self.lines = [], 0, []

    def flush(self):
        text = " ".join("".join(self.line).replace("\xad", "").split())
        if text and self.link_chars < 0.6 * len(text) and any(ch.isalpha() for ch in text):
            self.lines.append(text)
        self.line, self.link_chars = [], 0

    def handle_starttag(self, tag, attrs):
        if tag in SKIP:
            self.skip.append(tag)
        elif tag == "a":
            self.in_link = True
        if tag in BLOCK:
            self.flush()

    def handle_endtag(self, tag):
        if tag in self.skip:
            while self.skip.pop() != tag:
                pass
        elif tag == "a":
            self.in_link = False
        if tag in BLOCK:
            self.flush()

    def handle_data(self, data):
        if self.skip:
            return
        self.line.append(data)
        if self.in_link:
            self.link_chars += len(data.strip())


def html_to_text(html):
    parser = TextParser()
    parser.feed(html)
    parser.close()
    parser.flush()
    return "\n".join(dict.fromkeys(parser.lines))  # repeated lines are page furniture


def download(url, domains):
    """HTML of the page, or None. Redirects are followed only inside the trusted sites."""
    try:
        with httpx.Client(timeout=TIMEOUT, headers=HEADERS) as client:
            for _ in range(MAX_REDIRECTS + 1):
                if not tavily.is_allowed(url, domains):
                    return None
                with client.stream("GET", url) as resp:
                    if resp.is_redirect:
                        url = urljoin(url, resp.headers["location"])
                        continue
                    if resp.status_code != 200 or "html" not in resp.headers.get("content-type", ""):
                        return None
                    body = b""
                    for part in resp.iter_bytes():
                        body += part
                        if len(body) > MAX_BYTES:
                            return None
                    return body.decode(resp.charset_encoding or "utf-8", errors="replace")
    except (httpx.HTTPError, httpx.InvalidURL, LookupError, ValueError):
        pass
    return None


def with_slash(url):
    """muftyat.kz answers with error 500 if the path has no "/" at the end."""
    parts = urlsplit(url)
    return urlunsplit(parts._replace(path=parts.path.rstrip("/") + "/"))


def read_page(result, domains):
    """Page text; if the page cannot be read, the piece of it that Tavily returned."""
    url = result["url"]
    html = download(url, domains)
    if html is None and with_slash(url) != url:
        html = download(with_slash(url), domains)
    text = html_to_text(html) if html else ""
    return text if len(text) >= MIN_TEXT else result["snippet"]


def page_chunks(result, text, page_no):
    paras = [p for p in text.split("\n") if p.strip()]
    if not paras:
        return []
    parts = split_long(paras) if len(text) > MAX_CHARS else [paras]
    site = urlsplit(result["url"]).hostname.removeprefix("www.")
    return [
        {
            "id": f"w{page_no}_{i}",
            "section_id": f"w{page_no}.{i // SECTION_CHUNKS}",
            "path": f"{site} › {result['title']}",
            "url": result["url"],
            "page_start": None,
            "page_end": None,
            "chunk_index": i,
            "text": "\n".join(part),
            "footnotes": {},
        }
        for i, part in enumerate(parts)
    ]


def load_chunks(results, domains):
    """Tavily results -> chunks of all pages, in the order of the results."""
    if not results:
        return []
    with ThreadPoolExecutor(max_workers=len(results)) as pool:
        texts = pool.map(lambda r: read_page(r, domains), results)
        return [c for n, (r, text) in enumerate(zip(results, texts)) for c in page_chunks(r, text, n)]
