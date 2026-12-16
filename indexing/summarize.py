"""Step 2.3: write a short Kazakh summary and keywords for each chunk with an OpenAI mini model.

Usage:
    python -m indexing.summarize data/chunks.jsonl data/summaries.jsonl [--sample 10]

Results are saved as {"id", "hash", "summary", "keywords_kk", "keywords_ru"} lines.
A chunk is skipped if a row with the same id and the same text hash already exists,
so the script can be stopped and run again, and changed chunks get new summaries.
"""
import argparse
import hashlib
import json
from collections import defaultdict

from dotenv import load_dotenv
from openai import OpenAI

MODEL = "gpt-5.4-mini"

SYSTEM = (
    "Сен «Ислам ғылымхалы» (Ханафи мәзһабы) кітабының фрагменттерін іздеу жүйесі үшін "
    "сипаттайсың. Фрагментке 1–2 сөйлемнен тұратын қысқа түсініктеме жаз, қазақ тілінде: "
    "бұл фрагмент не туралы және қай үкімге/тақырыпқа қатысты. "
    "Тек фрагмент пен бөлім мәтініндегі мәліметті қолдан, өзіңнен ештеңе қоспа. "
    "\n\nКілт сөздер екі тізім болады:\n"
    "1) keywords_kk: 5–8 қазақша кілт сөз. Тек осы фрагменттің негізгі тақырыбы мен үкіміне "
    "қатысты діни терминдер мен зат есімдер, атау септігінде (мысалы: «қабір», емес «қабірге»). "
    "Сөйлем үзінділерін, етістіктерді және жалпы сөздерді (мейірім, оңға, солға) жазба.\n"
    "2) keywords_ru: осы қазақша терминдердің орысша баламалары, 4–8 сөз — "
    "орыс тілді мұсылман сұрағанда қолданатын сөздер (мысалы: ораза → пост, "
    "дәрет → омовение, етеккір → менструация). Бұл тізім міндетті, бос болмауы керек.\n"
    "Фрагментте жоқ ұғымдарды қоспа.\n"
    'Жауапты тек JSON түрінде қайтар: '
    '{"summary": "...", "keywords_kk": ["..."], "keywords_ru": ["..."]}'
)


def load_chunks(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def text_hash(chunk):
    return hashlib.sha1(chunk["text"].encode("utf-8")).hexdigest()[:16]


def load_done(path):
    """id -> text hash of the latest summary row for that id."""
    try:
        with open(path, encoding="utf-8") as f:
            return {r["id"]: r.get("hash") for r in map(json.loads, f)}
    except FileNotFoundError:
        return {}


def pick_sample(chunks, n):
    """Evenly spread chunks, half of them continuation pieces of long sections."""
    firsts = [c for c in chunks if c["chunk_index"] == 0]
    rests = [c for c in chunks if c["chunk_index"] > 0]
    k = n // 2
    spread = lambda xs, m: [xs[i * len(xs) // m] for i in range(m)]
    return spread(firsts, n - k) + spread(rests, k)


def summarize(client, chunk, section_text):
    user = (
        f"Бөлім жолы: {chunk['path']} (б. {chunk['page_start']}–{chunk['page_end']})\n\n"
        f"Бөлімнің толық мәтіні:\n{section_text}\n\n"
        f"Түсініктеме керек фрагмент:\n{chunk['text']}"
    )
    resp = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
        response_format={"type": "json_object"},
    )
    data = json.loads(resp.choices[0].message.content)
    clean = lambda xs: [x.strip() for x in xs if x.strip()][:8]
    return data["summary"].strip(), clean(data["keywords_kk"]), clean(data["keywords_ru"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("chunks")
    ap.add_argument("out")
    ap.add_argument("--sample", type=int, help="only summarize N spread-out chunks")
    args = ap.parse_args()

    load_dotenv(".env")
    client = OpenAI()
    chunks = load_chunks(args.chunks)

    sections = defaultdict(list)
    for c in chunks:
        sections[c["section_id"]].append(c["text"])
    section_text = {k: "\n".join(v) for k, v in sections.items()}

    todo = pick_sample(chunks, args.sample) if args.sample else chunks
    done = load_done(args.out)
    todo = [c for c in todo if done.get(c["id"]) != text_hash(c)]

    with open(args.out, "a", encoding="utf-8") as f:
        for i, c in enumerate(todo, 1):
            summary, kw_kk, kw_ru = summarize(client, c, section_text[c["section_id"]])
            row = {"id": c["id"], "hash": text_hash(c), "summary": summary,
                   "keywords_kk": kw_kk, "keywords_ru": kw_ru}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            print(f"[{i}/{len(todo)}] {c['id']}")


if __name__ == "__main__":
    main()
