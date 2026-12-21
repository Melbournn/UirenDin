# UirenDin

A Telegram bot that answers questions about Islam in Kazakh or Russian.

It takes information **only** from two sources:

1. The book «Ислам ғылымхалы» (`data/Ислам-ғылымхалы-жасыл-кітап.pdf`).
2. A fixed list of trusted Kazakhstani religious sites (`site_search/sites.json`), used only when the book is not enough.

Every answer shows its sources: book section and pages, or a link to the site page. Answers from the book also include an exact quote. If nothing is found, the bot says so and advises asking an imam.

> The bot can make mistakes. It is a helper, not a replacement for a scholar.

## How it works

```
question
  │
  ├─ 1. understand: fix typos, write the question in Kazakh and Russian, add other names of its terms
  │
  ├─ 2. book: vector search (Qdrant) + BM25 → merge (RRF) → rerank → whole sections → check
  │        full    → answer from the book only
  │        partial → book + sites
  │        none    → sites only
  │
  ├─ 3. sites: Tavily search (Kazakh first, Russian if nothing found) → page texts
  │        → chunks closest in meaning → rerank → check
  │
  └─ 4. answer: short direct answer, the book first, numbered sources, book quote
```

| Step | Model |
|---|---|
| Understanding the question, reranking | `gpt-5.4-mini` |
| Checking whether the texts answer the question, writing the answer | `gpt-5.4` |
| Embeddings | `text-embedding-3-large` |

## Project structure

| Path | What it does |
|---|---|
| `indexing/` | PDF → chunks → summaries → BM25 and Qdrant indexes |
| `book_search/` | Search in the book: candidates, reranking, sections, check |
| `site_search/` | Search on the trusted sites with Tavily |
| `retrieve.py` | Book first, then sites if needed |
| `answer.py` | Writes the answer with sources and a book quote |
| `bot.py` | Telegram bot (aiogram, long polling) |
| `start_bot.bat` | Starts Docker, the database and the bot on Windows |
| `evals/` | Test questions for the search |
| `data/` | The book, chunks and summaries |

## Setup

Requirements: Python 3.14, Docker Desktop, keys for OpenAI, Tavily and a Telegram bot.

1. Install the libraries:

   ```powershell
   python -m venv .venv
   .venv\Scripts\pip install -r requirements.txt
   ```

2. Create `.env` in the project root (it is in `.gitignore`, never commit it):

   ```
   OPENAI_API_KEY=...
   TAVILY_API_KEY=...
   TELEGRAM_BOT_TOKEN=...
   ALLOWED_USERS=123456789
   ```

   `ALLOWED_USERS` is a comma-separated list of Telegram ids that get answers. Leave it empty to answer everyone.

3. Start Qdrant in Docker:

   ```powershell
   docker run -d --name uirendin-qdrant -p 6333:6333 -p 6334:6334 -v uirendin_qdrant_storage:/qdrant/storage --restart unless-stopped qdrant/qdrant
   ```

4. Build the indexes. `data/chunks.jsonl` and `data/summaries.jsonl` are already in the repository, so only the BM25 index and the embeddings are needed (costs a few cents of OpenAI):

   ```powershell
   $env:PYTHONUTF8=1
   .venv\Scripts\python -m indexing.bm25_index data/chunks.jsonl data/bm25.pkl
   .venv\Scripts\python -m indexing.qdrant_index data/chunks.jsonl
   ```

   To rebuild everything from the PDF: `python -m indexing.reindex`.

## Running

Double-click `start_bot.bat` in File Explorer, or run `.\start_bot.bat` in a terminal. Keep the window open: closing it stops the bot. Run only one copy at a time.

Each step can also be tried on its own from the command line:

```powershell
.venv\Scripts\python -m book_search.check "Ұйықтап қалсам дәретім бұзыла ма?"
.venv\Scripts\python -m site_search.sites "Татуировка жасатуға бола ма?"
.venv\Scripts\python answer.py "Можно ли есть харам при сильном голоде?"
```

## Limits and costs

- Each person can ask 10 questions a day (Kazakhstan time); questions that end with an error are not counted.
- One question costs about 4 US cents when the book is enough and 6–9 cents when the sites are searched too.
- A site search uses 2–4 Tavily credits.
- Questions, answer times, tokens and errors are written to `logs/bot.log`.

## Known limits

- Some words in the PDF are broken by spaces («на маз»), and some of them stay broken in quotes and section names.
- When the question uses everyday words and the book uses religious terms, part of the answer can be missed.
- Pages in PDF format on the sites are not read.
