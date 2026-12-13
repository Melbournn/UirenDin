"""Step 2.3: write a short Kazakh summary for each chunk with an OpenAI mini model.

Usage:
    python summarize.py chunks.jsonl summaries.jsonl [--sample 10]

Summaries are saved as {"id": ..., "summary": ...} lines. Already summarized ids
are skipped, so the script can be stopped and run again.
"""
import argparse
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
    "Тек түсініктеменің өзін жаз, кіріспесіз."
)


def load_chunks(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def load_done(path):
    try:
        with open(path, encoding="utf-8") as f:
            return {json.loads(line)["id"] for line in f}
    except FileNotFoundError:
        return set()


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
    )
    return resp.choices[0].message.content.strip()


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
    todo = [c for c in todo if c["id"] not in done]

    with open(args.out, "a", encoding="utf-8") as f:
        for i, c in enumerate(todo, 1):
            s = summarize(client, c, section_text[c["section_id"]])
            f.write(json.dumps({"id": c["id"], "summary": s}, ensure_ascii=False) + "\n")
            f.flush()
            print(f"[{i}/{len(todo)}] {c['id']}")


if __name__ == "__main__":
    main()
