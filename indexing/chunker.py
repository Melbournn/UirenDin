"""Chunk "Ислам ғылымхалы" PDF into RAG-ready JSONL.

Usage:
    python -m indexing.chunker data/Ислам-ғылымхалы-жасыл-кітап.pdf data/chunks.jsonl
"""
import json
import re
import sys
from collections import Counter

import pypdf

MAX_CHARS = 3000      # bigger section -> split into parts
TARGET_CHARS = 2000   # size of one part
MIN_CHARS = 200       # smaller section -> glued to the next one
BODY_FIRST_PAGE = 3   # printed page numbers == pdf page numbers in this book
SKIP_SECTIONS = {"Алғы сөз"}  # sections not needed in the index

ARABIC = re.compile(r"[؀-ۿݐ-ݿﭐ-﷿ﹰ-﻿]+")
FOOTNOTE_LINE = re.compile(r"^(\d{1,4})\s+(?![\d.])(\S.*)$")
TOC_LINE = re.compile(r"^(.+?)\s*(?:\.\s*)+(\d{1,3})\s*$")
NUMBERED = re.compile(r"^(\d+\.|[а-яәіңғүұқөһ]\))\s*", re.I)
WORD = re.compile(r"[^\W\d_]+")


def norm(s):
    """Key for fuzzy heading search: lowercase letters/digits only."""
    s = s.lower().replace("i", "і")
    return re.sub(r"[^\w]|_", "", s)


# ---------- 1. read pages ----------

def read_pages(pdf_path):
    reader = pypdf.PdfReader(pdf_path)
    return [(p.extract_text() or "") for p in reader.pages]


def find_toc_and_body_end(pages):
    toc_start = next(i for i, t in enumerate(pages) if "мазмұны" in t[:60].lower())
    body_end = next(
        (i for i, t in enumerate(pages) if "пайдаланылған әдебиеттер" in t[:120].lower()),
        toc_start,
    )
    return toc_start, body_end  # 0-based indexes; body is [.., body_end)


# ---------- 2. table of contents ----------

def parse_toc(pages, toc_start):
    lines = []
    for t in pages[toc_start:]:
        for ln in t.split("\n"):
            ln = ln.strip()
            if not ln or ln.isdigit() or ln.lower() in ("ислам ғылымхалы", "мазмұны", "ескерулерге арналған"):
                continue
            lines.append(ln)

    entries, buf = [], ""
    for ln in lines:
        buf = f"{buf} {ln}".strip()
        m = TOC_LINE.match(buf)
        if m:
            title = re.sub(r"\s+", " ", m.group(1)).strip(" .:;")
            entries.append({"title": title, "page": int(m.group(2))})
            buf = ""
        elif len(buf) > 200:  # part names like "ҚҰРБАНДЫҚ БӨЛІМІ" have no page
            buf = ""
        elif buf.isupper() or "бөлім" in buf.lower():
            buf = ""
    return entries


# ---------- 3. clean one page ----------

def split_page(text, page_no, next_fn, toc_titles):
    """Return (part_header, body_lines, footnotes{num: text}, next_fn)."""
    lines = [l.rstrip() for l in text.split("\n")]
    if lines and lines[0].strip() == str(page_no):
        lines = lines[1:]
    header = None
    if lines:
        first = lines[0].strip()
        if first == "Ислам ғылымхалы":
            lines = lines[1:]
        elif (page_no % 2 == 1 and len(first) < 40 and not first[:1].isdigit()
              and (norm(first), page_no) not in toc_titles):  # a section heading is not a header
            header = first  # odd pages carry the part name: "Намаз", "Тазалық"
            lines = lines[1:]

    footnotes, fn_start, cur = {}, None, None
    for i, ln in enumerate(lines):
        m = FOOTNOTE_LINE.match(ln.strip())
        if fn_start is None:
            if m and int(m.group(1)) in (next_fn, next_fn + 1) and i > len(lines) * 0.3:
                fn_start = i
            else:
                continue
        if m and (cur is None or int(m.group(1)) == cur + 1):
            cur = int(m.group(1))
            footnotes[cur] = m.group(2).strip()
        elif cur is not None:
            footnotes[cur] += " " + ln.strip()

    body = lines if fn_start is None else lines[:fn_start]
    if footnotes:
        next_fn = max(footnotes) + 1
    return header, body, footnotes, next_fn


def mark_footnotes(text, numbers):
    """Turn glued markers 'болады319.' into 'болады[319].'."""
    if not numbers:
        return text
    def repl(m):
        return f"[{m.group(1)}]" if int(m.group(1)) in numbers else m.group(0)
    text = re.sub(r"(?<=[^\s\d\-–])(\d{1,4})(?!\d)", repl, text)
    text = re.sub(r"(?<=[»\"”)]\s)(\d{1,4})(?=[,.\s])", repl, text)
    return re.sub(r"(?m)^(\d{1,4})(?=[.,]?\s*$)", repl, text)


# ---------- 4. fix broken words ----------

def build_vocab(texts):
    return Counter(w.lower() for t in texts for w in WORD.findall(t))


def dehyphenate(text, vocab):
    def repl(m):
        a, b = m.group(1), m.group(2)
        merged_known = vocab[(a + b).lower()] > 0
        parts_unknown = vocab[a.lower()] <= 1 and vocab[b.lower()] <= 1
        return a + b if merged_known or parts_unknown else f"{a}-{b}"
    return re.sub(r"([^\W\d_]+)\s?-\s*\n\s*([^\W\d_]+)", repl, text)


def join_split_words(text, vocab):
    """'На маз уә жіп те рі' -> 'Намаз уәжіптері' using book's own word counts."""
    out_lines = []
    for line in text.split("\n"):
        toks = line.split(" ")
        res, i = [], 0
        while i < len(toks):
            best = 1
            for j in range(min(len(toks), i + 6), i + 1, -1):
                parts = toks[i:j]
                if not all(WORD.fullmatch(p) for p in parts[:-1]):
                    continue
                last = WORD.match(parts[-1])
                if not last:
                    continue
                merged = ("".join(parts[:-1]) + last.group(0)).lower()
                freq = vocab[merged]
                if freq >= 3 and min(vocab[p.lower()] for p in parts[:-1] + [last.group(0)]) < freq:
                    best = j - i
                    break
            res.append("".join(toks[i:i + best]))
            i += best
        out_lines.append(" ".join(res))
    return "\n".join(out_lines)


def to_paragraphs(text):
    text = ARABIC.sub(" ", text)
    text = re.sub(r"[ \t]+", " ", text)
    lines = [l.strip() for l in text.split("\n") if l.strip()]
    paras, cur = [], ""
    for ln in lines:
        starts_new = ln.startswith(("♦", "•")) or re.match(r"^\d+\.\s", ln)
        short_item = re.match(r"^\d+\.\s", cur) and len(cur) < 60 and ln[:1].isupper()
        if cur and (starts_new or short_item or re.search(r"[.!?:»;]$", cur) and ln[:1].isupper()):
            paras.append(cur)
            cur = ln
        else:
            cur = f"{cur} {ln}".strip()
    if cur:
        paras.append(cur)
    return [re.sub(r"\s+([.,;:!?])", r"\1", p) for p in paras if len(p) > 1]


# ---------- 5. build body stream with page map ----------

def build_body(pages, body_end, toc_titles):
    stream, page_at, footnotes, part_of_page = [], [], {}, {}
    next_fn, part = 1, None
    for idx in range(BODY_FIRST_PAGE - 1, body_end):
        page_no = idx + 1
        header, body, fns, next_fn = split_page(pages[idx], page_no, next_fn, toc_titles)
        if header:
            part = header
        part_of_page[page_no] = part
        footnotes.update(fns)
        text = mark_footnotes("\n".join(body), set(fns)) + "\n"
        stream.append(text)
        page_at.append(page_no)
    return stream, page_at, footnotes, canonical_parts(part_of_page)


def canonical_parts(part_of_page):
    """'зЕКЕТ бөлімі' / 'ОРа за бөл і м і' -> 'Зекет' / 'Ораза'."""
    names = {p for p in part_of_page.values() if p}
    canon = {norm(p): p for p in names if "бөл" not in norm(p)}
    def fix(p):
        if not p:
            return p
        key = norm(p).split("бөл")[0]
        return canon.get(key, p)
    return {page: fix(p) for page, p in part_of_page.items()}


# ---------- 6. locate TOC headings in the body ----------

def locate_sections(entries, stream, page_at):
    full = "".join(stream)
    # normalized string + map back to raw offsets
    nchars, nmap = [], []
    for i, ch in enumerate(full):
        k = norm(ch)
        if k:
            nchars.append(k)
            nmap.extend([i] * len(k))
    ntext = "".join(nchars)
    page_off, off = {}, 0
    for t, p in zip(stream, page_at):
        page_off[p] = off
        off += len(t)
    raw_to_n = {}
    for ni, ri in enumerate(nmap):
        raw_to_n.setdefault(ri, ni)

    def n_at(raw):
        while raw not in raw_to_n and raw < len(full):
            raw += 1
        return raw_to_n.get(raw, len(ntext))

    found, last = [], 0
    for e in entries:
        if e["page"] not in page_off:
            continue
        lo = max(last, n_at(page_off[e["page"]]))
        hi = n_at(page_off.get(e["page"] + 2, len(full)))
        key = norm(e["title"])
        pos = ntext.find(key, lo, hi + len(key))
        if pos < 0 and len(key) > 20:
            pos = ntext.find(key[:20], lo, hi + 20)
        if pos < 0:
            continue  # heading not found: its text stays in previous section
        found.append({**e, "start": nmap[pos]})
        last = pos + 1
    return full, found, page_off


# ---------- 7. assemble chunks ----------

def page_of(raw_pos, page_off):
    best = None
    for p, o in page_off.items():
        if o <= raw_pos:
            best = p
    return best


def split_long(paras):
    parts, cur = [], []
    for p in paras:
        if cur and sum(map(len, cur)) + len(p) > TARGET_CHARS:
            parts.append(cur)
            cur = [cur[-1]]  # one paragraph overlap
        cur.append(p)
    if cur:
        parts.append(cur)
    return parts


def cut_heading(raw, title):
    """Drop the heading from section text, so it does not glue to paragraph 1."""
    need = norm(title)
    if not norm(raw[: len(title) * 2]).startswith(need):
        return raw
    got = 0
    for i, ch in enumerate(raw):
        got += len(norm(ch))
        if got >= len(need):
            return raw[i + 1:]
    return raw


def build_chunks(full, sections, page_off, footnotes, part_of_page, vocab):
    chunks, parent, carry = [], None, []
    for k, s in enumerate(sections):
        if s["title"] in SKIP_SECTIONS:
            continue
        end = sections[k + 1]["start"] if k + 1 < len(sections) else len(full)
        raw = cut_heading(full[s["start"]:end], s["title"])
        raw = dehyphenate(raw, vocab)
        raw = join_split_words(raw, vocab)
        paras = to_paragraphs(raw)
        if sum(map(len, paras)) < MIN_CHARS and k + 1 < len(sections):
            carry += [s["title"]] + paras  # tiny section: glue to the next one
            if not NUMBERED.match(s["title"]):
                parent = s["title"]
            continue
        paras = carry + [s["title"]] + paras
        carry = []
        if not NUMBERED.match(s["title"]):
            parent = s["title"]
        page_start = page_of(s["start"], page_off)
        page_end = page_of(max(s["start"], end - 1), page_off)
        part = part_of_page.get(page_start) or part_of_page.get(page_start + 1)
        path = [x for x in (part, parent, s["title"]) if x]
        path = [x for i, x in enumerate(path) if x not in path[:i]]
        text_all = "\n".join(paras)
        groups = [paras] if len(text_all) <= MAX_CHARS else split_long(paras)
        section_id = f"s{k:04d}"
        for n, g in enumerate(groups):
            body = "\n".join(g)
            refs = sorted({int(x) for x in re.findall(r"\[(\d{1,4})\]", body)})
            chunks.append({
                "id": f"{section_id}_{n}",
                "section_id": section_id,
                "part": part,
                "title": s["title"],
                "path": " › ".join(path),
                "page_start": page_start,
                "page_end": page_end,
                "chunk_index": n,
                "chunk_count": len(groups),
                "text": body,
                "footnotes": {str(r): footnotes[r] for r in refs if r in footnotes},
                "embed_text": f"{' › '.join(path)} (б. {page_start})\n{body}",
            })
    return chunks


def main(pdf_path, out_path):
    pages = read_pages(pdf_path)
    toc_start, body_end = find_toc_and_body_end(pages)
    entries = parse_toc(pages, toc_start)
    stream, page_at, footnotes, part_of_page = build_body(pages, body_end, {(norm(e["title"]), e["page"]) for e in entries})
    vocab = build_vocab(stream)
    full, sections, page_off = locate_sections(entries, stream, page_at)
    chunks = build_chunks(full, sections, page_off, footnotes, part_of_page, vocab)
    with open(out_path, "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    print(f"toc entries: {len(entries)}, located: {len(sections)}, "
          f"footnotes: {len(footnotes)}, chunks: {len(chunks)}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
