"""Part 6: Telegram bot skeleton (aiogram, long polling).

Usage:
    python bot.py

Answers are a stub for now; parts 3–5 (search + answer generation) plug into answer_question().
"""
import asyncio
import logging
import os

from aiogram import Bot, Dispatcher, F
from aiogram.enums import ChatAction
from aiogram.filters import Command, CommandStart
from aiogram.types import Message
from dotenv import load_dotenv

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

STUB_ANSWER = "Сұрағыңыз қабылданды. Іздеу жүйесі әлі қосылмаған."

dp = Dispatcher()


async def answer_question(question: str) -> str:
    """Placeholder for parts 3–5: search the book/sites and generate an answer."""
    return STUB_ANSWER


@dp.message(CommandStart())
async def on_start(message: Message):
    await message.answer(START_TEXT)


@dp.message(Command("help"))
async def on_help(message: Message):
    await message.answer(HELP_TEXT)


@dp.message(F.text)
async def on_question(message: Message, bot: Bot):
    await bot.send_chat_action(message.chat.id, ChatAction.TYPING)
    await message.answer(await answer_question(message.text))


async def main():
    load_dotenv(".env")
    logging.basicConfig(level=logging.INFO)
    bot = Bot(token=os.environ["TELEGRAM_BOT_TOKEN"])
    await dp.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())
