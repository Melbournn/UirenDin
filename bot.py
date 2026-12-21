"""Part 6: Telegram bot (aiogram, long polling).

Usage:
    python bot.py

Question -> retrieve.py (book, then sites) -> answer.py -> message with the answer and sources.
Every person can ask DAILY_LIMIT questions a day; a question that ended with an error is not counted.
If ALLOWED_USERS in .env lists Telegram ids (comma separated), only these people get answers.
Questions, answer times, tokens and errors are written to logs/bot.log.
"""
import asyncio
import contextvars
import html
import json
import logging
import os
import re
import time
from datetime import datetime, timedelta, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path

from aiogram import Bot, Dispatcher, F
from aiogram.enums import ParseMode
from aiogram.filters import Command, CommandStart
from aiogram.types import LinkPreviewOptions, Message
from aiogram.utils.chat_action import ChatActionSender
from dotenv import load_dotenv
from openai import OpenAI
from qdrant_client import QdrantClient

from answer import LABELS, question_language, write_answer
from book_search import rerank
from indexing import qdrant_index
from retrieve import retrieve

DAILY_LIMIT = 10
COUNTS_PATH = Path("data/question_counts.json")
LOG_PATH = Path("logs/bot.log")
KAZAKHSTAN = timezone(timedelta(hours=5))
MAX_MESSAGE = 4096  # Telegram's limit
OPENAI_TIMEOUT = 60  # seconds for one request

START_TEXT = (
    "ℹИслам Ғылымхалы мен сенімді діни сайттардан сұрақтарыңызға жауап тауып беретін бот.\n\n"
    "📌‼‼ЕСКЕРТУ‼‼📌\n"
    "Бот қате жіберуі мүмкін, себебі онда адами табиғаттағы ойлану мен сана жоқ. "
    "Сондықтан ботты тек өз сұрақтарыңызға қосымша қолдау-жауап ретінде ғана қарастырыңыздар!\n\n"
    "🤲Аллаһ сіздерді тура жолға бастап, ілімдеріңізді арттырсын🤲"
)

HELP_TEXT = (
    "Сұрағыңызды бір хабарламамен жазыңыз (қазақша немесе орысша).\n"
    "Мысалы: «Жұма намазының шарттары қандай?»"
)

ERROR_TEXT = {
    "kk": "Қателік болды, жауап дайындалмады. Сәл кейінірек қайталап көріңіз.",
    "ru": "Произошла ошибка, ответ не получился. Попробуйте ещё раз чуть позже.",
}
CLOSED_TEXT = (
    "Бот әзірге тек тексеру үшін ашық.\n"
    "Бот пока открыт только для проверки."
)
LIMIT_TEXT = {
    "kk": f"Бүгінгі {DAILY_LIMIT} сұрақ лимиті бітті. Ертең қайта сұраңыз.",
    "ru": f"Лимит на сегодня, {DAILY_LIMIT} вопросов, исчерпан. Задайте вопрос завтра.",
}

dp = Dispatcher()
tokens_used = contextvars.ContextVar("tokens_used")  # model -> tokens of the question being answered


def count_tokens(create):
    """Wrap an OpenAI create method so that the tokens of the current question are added up."""
    def wrapper(**kwargs):
        response = create(**kwargs)
        used = tokens_used.get(None)
        if used is not None and response.usage:
            used[kwargs["model"]] = used.get(kwargs["model"], 0) + response.usage.total_tokens
        return response
    return wrapper


class Answerer:
    """Parts 3–5 with their clients, created once at the start."""

    def __init__(self):
        self.openai_client = OpenAI(timeout=OPENAI_TIMEOUT)
        for api in (self.openai_client.chat.completions, self.openai_client.embeddings):
            api.create = count_tokens(api.create)
        self.qdrant = QdrantClient(url=qdrant_index.QDRANT_URL)
        self.chunks_by_id = rerank.load_chunks()
        self.tavily_key = os.environ["TAVILY_API_KEY"]

    def answer(self, question: str) -> str:
        used, start = {}, time.monotonic()
        tokens_used.set(used)
        try:
            found = retrieve(self.openai_client, self.qdrant, self.chunks_by_id, self.tavily_key, question)
            return write_answer(self.openai_client, question, found)
        finally:
            logging.info("Answer took %.1f s, tokens %s (total %d)",
                         time.monotonic() - start, used, sum(used.values()))


class DailyCounts:
    """How many questions each person asked today; kept in a file to survive a restart."""

    def __init__(self, path: Path):
        self.path = path
        self.data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}

    def _today(self) -> dict:
        day = datetime.now(KAZAKHSTAN).date().isoformat()
        if self.data.get("day") != day:
            self.data = {"day": day, "counts": {}}
        return self.data["counts"]

    def take(self, user_id: int) -> bool:
        """Count one question; False if the limit is already reached."""
        counts = self._today()
        if counts.get(str(user_id), 0) >= DAILY_LIMIT:
            return False
        self._add(user_id, 1)
        return True

    def give_back(self, user_id: int):
        if self._today().get(str(user_id), 0) > 0:
            self._add(user_id, -1)

    def _add(self, user_id: int, change: int):
        counts = self._today()
        counts[str(user_id)] = counts.get(str(user_id), 0) + change
        self.path.write_text(json.dumps(self.data), encoding="utf-8")


def allowed_users() -> set[int]:
    """Telegram ids from ALLOWED_USERS in .env; an empty set means everyone."""
    return {int(n) for n in re.findall(r"\d+", os.environ.get("ALLOWED_USERS", ""))}


def split_text(text: str, limit: int = MAX_MESSAGE) -> list[str]:
    """Parts within the limit, cut at a line break if possible, otherwise at a space."""
    parts = []
    while len(text) > limit:
        cut = max(text.rfind("\n", 1, limit + 1), 0) or max(text.rfind(" ", 1, limit + 1), 0) or limit
        parts.append(text[:cut].rstrip())
        text = text[cut:].lstrip()
    return parts + [text] if text else parts


def to_html(text: str) -> str:
    """Bold headings and clickable source names instead of long addresses."""
    headings = "|".join(re.escape(labels[key]) for labels in LABELS.values()
                        for key in ("quote", "translation", "sources"))
    lines = []
    for line in text.split("\n"):
        source = re.fullmatch(r"(\[\d+\]) (.+): (https?://\S+)", line)
        if source:
            number, name, url = source.groups()
            lines.append(f'{number} <a href="{html.escape(url)}">{html.escape(name)}</a>')
        else:
            lines.append(re.sub(rf"^({headings}):", r"<b>\1:</b>", html.escape(line, quote=False)))
    return "\n".join(lines)


@dp.message(CommandStart())
async def on_start(message: Message):
    await message.answer(START_TEXT)


@dp.message(Command("help"))
async def on_help(message: Message):
    await message.answer(HELP_TEXT)


@dp.message(F.text)
async def on_question(message: Message, bot: Bot, answerer: Answerer, counts: DailyCounts, allowed: set[int]):
    lang = question_language(message.text)
    if allowed and message.from_user.id not in allowed:
        logging.info("Closed for user %s", message.from_user.id)
        await message.answer(CLOSED_TEXT)
        return
    logging.info("Question from user %s: %s", message.from_user.id, message.text)
    if not counts.take(message.from_user.id):
        await message.answer(LIMIT_TEXT[lang])
        return
    try:
        async with ChatActionSender.typing(bot=bot, chat_id=message.chat.id):
            text = await asyncio.to_thread(answerer.answer, message.text)
        for part in split_text(text):
            await message.answer(to_html(part), parse_mode=ParseMode.HTML,
                                 link_preview_options=LinkPreviewOptions(is_disabled=True))
    except Exception:
        logging.exception("Question failed")
        counts.give_back(message.from_user.id)
        await message.answer(ERROR_TEXT[lang])


async def main():
    load_dotenv(".env")
    LOG_PATH.parent.mkdir(exist_ok=True)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[logging.StreamHandler(),
                  RotatingFileHandler(LOG_PATH, maxBytes=2_000_000, backupCount=3, encoding="utf-8")],
    )
    allowed = allowed_users()
    if allowed:
        logging.info("Answers only to %d allowed people", len(allowed))
    else:
        logging.warning("ALLOWED_USERS is empty: the bot answers everyone")
    bot = Bot(token=os.environ["TELEGRAM_BOT_TOKEN"])
    await dp.start_polling(bot, answerer=Answerer(), counts=DailyCounts(COUNTS_PATH), allowed=allowed)


if __name__ == "__main__":
    asyncio.run(main())
