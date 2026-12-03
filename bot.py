"""Telegram-бот-консультант с RAG на ChromaDB и кратковременной памятью."""

from __future__ import annotations

import asyncio
import io
import logging
import time
from contextlib import suppress
from datetime import datetime
from pathlib import Path

import openai
from aiogram import Bot, Dispatcher, F, Router
from aiogram.enums import ChatAction
from aiogram.exceptions import TelegramAPIError
from aiogram.filters import Command, CommandStart
from aiogram.types import BotCommand, Message

import config
from llm import AIClient
from memory import DialogMemory
from prompts import build_system_prompt
from rag import (
    SUPPORTED_EXTENSIONS,
    DocumentError,
    VectorStore,
    chunk_text,
    extract_text,
)

logger = logging.getLogger(__name__)

router = Router()
memory = DialogMemory(
    max_messages=config.HISTORY_MAX_MESSAGES,
    max_chars=config.HISTORY_MAX_CHARS,
    ttl_seconds=(
        config.HISTORY_TTL_HOURS * 3600 if config.HISTORY_TTL_HOURS else None
    ),
    db_path=config.HISTORY_DB_PATH,
)
ai = AIClient(
    api_key=config.OPENAI_API_KEY,
    chat_model=config.OPENAI_MODEL,
    embedding_model=config.OPENAI_EMBEDDING_MODEL,
    temperature=config.OPENAI_TEMPERATURE,
    max_tokens=config.OPENAI_MAX_TOKENS,
)
store = VectorStore(config.CHROMA_PATH, config.CHROMA_COLLECTION)

_chat_locks: dict[int, asyncio.Lock] = {}
_pending_clear: dict[int, float] = {}
CLEAR_CONFIRM_SECONDS = 60


def get_chat_lock(chat_id: int) -> asyncio.Lock:
    lock = _chat_locks.get(chat_id)
    if lock is None:
        lock = asyncio.Lock()
        _chat_locks[chat_id] = lock
    return lock


def split_text(text: str, limit: int = 4000) -> list[str]:
    """Делит длинный ответ на сообщения, укладывающиеся в лимит Telegram."""
    text = text.strip()
    if len(text) <= limit:
        return [text] if text else []

    parts: list[str] = []
    while text:
        if len(text) <= limit:
            parts.append(text)
            break

        cut = text.rfind("\n", 0, limit)
        if cut < limit // 2:
            cut = text.rfind(" ", 0, limit)
        if cut < limit // 2:
            cut = limit

        parts.append(text[:cut].strip())
        text = text[cut:].strip()

    return [part for part in parts if part]


def format_date(value: str) -> str:
    try:
        return datetime.fromisoformat(value).astimezone().strftime("%d.%m.%Y %H:%M")
    except (TypeError, ValueError):
        return value


# ---------------------------------------------------------------------------
# Команды
# ---------------------------------------------------------------------------


@router.message(CommandStart())
async def cmd_start(message: Message) -> None:
    await message.answer(
        "👋 Здравствуйте! Я — консультант с базой знаний.\n\n"
        "Отправьте мне файл .txt, .pdf или .docx — я разобью его на фрагменты "
        "и добавлю в базу знаний. После этого задавайте вопросы, и я буду "
        "отвечать, опираясь на документы и историю нашего диалога.\n\n"
        "Что я умею и какие есть команды — /help"
    )


@router.message(Command("help"))
async def cmd_help(message: Message) -> None:
    await message.answer(
        "Я умею:\n"
        "• отвечать на вопросы по загруженным документам;\n"
        "• помнить контекст последних сообщений диалога.\n\n"
        "Команды:\n"
        "/files — список файлов в базе знаний;\n"
        "/reset — очистить историю диалога (документы останутся);\n"
        "/clear_documents — удалить все документы и историю.\n\n"
        f"Поддерживаемые форматы: TXT, PDF, DOCX (до {config.MAX_FILE_MB} МБ)."
    )


@router.message(Command("files"))
async def cmd_files(message: Message) -> None:
    documents = store.list_documents(message.chat.id)
    if not documents:
        await message.answer(
            "📚 База знаний пока пуста. Отправьте файл .txt, .pdf или .docx."
        )
        return

    lines = ["📚 Файлы в базе знаний:"]
    for index, document in enumerate(documents[:40], start=1):
        uploaded = format_date(document.created_at)
        suffix = f", загружен {uploaded}" if uploaded else ""
        lines.append(
            f"{index}. {document.filename} — {document.chunks} фрагм.{suffix}"
        )
    if len(documents) > 40:
        lines.append(f"\n…и ещё {len(documents) - 40} файл(ов).")
    lines.append("\nЗадайте вопрос — я найду нужное в документах.")
    await message.answer("\n".join(lines))


@router.message(Command("reset"))
async def cmd_reset(message: Message) -> None:
    async with get_chat_lock(message.chat.id):
        memory.clear(message.chat.id)
    await message.answer("🧹 История диалога очищена. Документы остались в базе знаний.")


@router.message(Command("clear_documents"))
async def cmd_clear_documents(message: Message) -> None:
    chat_id = message.chat.id
    now = time.monotonic()
    deadline = _pending_clear.get(chat_id)

    if deadline is None or now > deadline:
        _pending_clear[chat_id] = now + CLEAR_CONFIRM_SECONDS
        await message.answer(
            "⚠️ Это действие удалит все загруженные документы и историю диалога.\n"
            f"Если уверены, повторите /clear_documents в течение {CLEAR_CONFIRM_SECONDS} секунд."
        )
        return

    _pending_clear.pop(chat_id, None)
    async with get_chat_lock(chat_id):
        store.clear_chat(chat_id)
        memory.clear(chat_id)
    await message.answer("🗑 Все документы и история диалога удалены.")


# ---------------------------------------------------------------------------
# Загрузка документов
# ---------------------------------------------------------------------------


@router.message(F.document)
async def handle_document(message: Message) -> None:
    document = message.document
    if document is None:
        return

    filename = document.file_name or f"file_{document.file_unique_id}"
    extension = Path(filename).suffix.lower()

    if extension not in SUPPORTED_EXTENSIONS:
        await message.answer(
            "⚠️ Формат не поддерживается. Отправьте файл .txt, .pdf или .docx."
        )
        return

    if (document.file_size or 0) > config.MAX_FILE_MB * 1024 * 1024:
        await message.answer(
            f"⚠️ Файл больше {config.MAX_FILE_MB} МБ. Telegram не позволяет "
            "ботам скачивать такие файлы. Загрузите файл меньшего размера."
        )
        return

    chat_id = message.chat.id
    status = await message.answer("⏳ Скачиваю и обрабатываю файл…")

    try:
        buffer = io.BytesIO()
        await message.bot.download(document, destination=buffer)
        data = buffer.getvalue()
        if not data:
            raise DocumentError("Файл пустой.")

        text = await asyncio.to_thread(extract_text, filename, data)
        if not text.strip():
            raise DocumentError(
                "В файле не найден текст. Если это скан PDF, распознавание "
                "(OCR) не поддерживается — загрузите PDF с текстовым слоем."
            )

        chunks = chunk_text(text, config.CHUNK_SIZE, config.CHUNK_OVERLAP)
        if not chunks:
            raise DocumentError("Не удалось разбить документ на фрагменты.")

        if len(chunks) > config.MAX_CHUNKS_PER_FILE:
            raise DocumentError(
                f"Файл слишком большой: {len(chunks)} фрагментов, "
                f"максимум {config.MAX_CHUNKS_PER_FILE}. Увеличьте "
                "MAX_CHUNKS_PER_FILE в .env или загрузите файл меньшего размера."
            )

        await status.edit_text(
            f"⏳ Обрабатываю «{filename}»: {len(chunks)} фрагм. "
            "Считаю эмбеддинги…"
        )

        # Эмбеддинги считаем до изменения базы: если OpenAI недоступен,
        # старая версия документа не потеряется.
        embeddings = await ai.embed_texts(chunks)

        async with get_chat_lock(chat_id):
            # Повторная загрузка файла с тем же именем заменяет старую версию.
            store.delete_document(chat_id, filename)
            store.add_document(chat_id, filename, chunks, embeddings)

        chars = f"{len(text):,}".replace(",", " ")
        await status.edit_text(
            f"✅ Файл «{filename}» добавлен в базу знаний.\n"
            f"Фрагментов: {len(chunks)}, символов: {chars}.\n"
            "Теперь можете задавать вопросы по этому документу."
        )
    except DocumentError as exc:
        await status.edit_text(f"⚠️ {exc}")
    except openai.AuthenticationError:
        logger.exception("OpenAI authentication error while processing document")
        await status.edit_text(
            "❌ OpenAI отклонил API-ключ. Проверьте OPENAI_API_KEY в .env."
        )
    except openai.RateLimitError:
        logger.exception("OpenAI rate limit while processing document")
        await status.edit_text(
            "⏳ Превышен лимит запросов к OpenAI. Подождите немного и попробуйте снова."
        )
    except openai.APIError:
        logger.exception("OpenAI API error while processing document")
        await status.edit_text(
            "❌ Ошибка OpenAI при обработке файла. Проверьте ключ, баланс и попробуйте ещё раз."
        )
    except TelegramAPIError as exc:
        logger.exception("Telegram error while downloading document")
        await status.edit_text(f"❌ Не удалось скачать файл из Telegram: {exc.message}")
    except Exception:
        logger.exception("Unexpected error while processing document")
        await status.edit_text(
            "❌ Не удалось обработать файл. Попробуйте ещё раз или загрузите другой файл."
        )


# ---------------------------------------------------------------------------
# Вопросы
# ---------------------------------------------------------------------------


async def _typing_loop(bot: Bot, chat_id: int) -> None:
    while True:
        try:
            await bot.send_chat_action(chat_id=chat_id, action=ChatAction.TYPING)
        except TelegramAPIError:
            return
        await asyncio.sleep(4)


@router.message(F.text & ~F.text.startswith("/"))
async def handle_question(message: Message) -> None:
    question = (message.text or "").strip()
    if not question:
        return

    if len(question) > config.MAX_QUESTION_CHARS:
        await message.answer(
            f"⚠️ Сообщение слишком длинное (максимум {config.MAX_QUESTION_CHARS} символов)."
        )
        return

    chat_id = message.chat.id
    typing_task = asyncio.create_task(_typing_loop(message.bot, chat_id))

    try:
        async with get_chat_lock(chat_id):
            has_documents = store.has_documents(chat_id)
            results = []
            if has_documents:
                query_embedding = (await ai.embed_texts([question]))[0]
                results = store.search(chat_id, query_embedding, config.RAG_TOP_K)

            history = memory.get(chat_id)
            logger.info(
                "Чат %s: история %d сообщ., документы: %s, фрагментов: %d",
                chat_id,
                len(history),
                has_documents,
                len(results),
            )

            messages: list[dict[str, str]] = [
                {
                    "role": "system",
                    "content": build_system_prompt(
                        results,
                        has_documents,
                        history_count=len(history),
                    ),
                }
            ]
            messages.extend(history)
            messages.append({"role": "user", "content": question})

            answer = await ai.chat(messages)
            if not answer:
                answer = "Не удалось сформулировать ответ. Попробуйте переформулировать вопрос."

            memory.add(chat_id, "user", question)
            memory.add(chat_id, "assistant", answer)
    except openai.AuthenticationError:
        logger.exception("OpenAI authentication error")
        await message.answer(
            "❌ OpenAI отклонил API-ключ. Проверьте OPENAI_API_KEY в .env."
        )
        return
    except openai.RateLimitError:
        logger.exception("OpenAI rate limit")
        await message.answer(
            "⏳ Превышен лимит запросов к OpenAI. Подождите немного и попробуйте снова."
        )
        return
    except openai.APIConnectionError:
        logger.exception("OpenAI connection error")
        await message.answer(
            "🌐 Не удалось связаться с OpenAI. Проверьте интернет-соединение и попробуйте снова."
        )
        return
    except openai.APIError:
        logger.exception("OpenAI API error")
        await message.answer(
            "❌ Ошибка OpenAI. Проверьте ключ и баланс, затем попробуйте ещё раз."
        )
        return
    except Exception:
        logger.exception("Unexpected error while answering")
        await message.answer("❌ Что-то пошло не так. Попробуйте ещё раз.")
        return
    finally:
        typing_task.cancel()
        with suppress(asyncio.CancelledError):
            await typing_task

    for part in split_text(answer):
        try:
            await message.answer(part)
        except TelegramAPIError:
            logger.exception("Failed to send answer part")
            break


@router.message(F.text.startswith("/"))
async def handle_unknown_command(message: Message) -> None:
    await message.answer("Неизвестная команда. Список команд: /help")


@router.message()
async def handle_other(message: Message) -> None:
    await message.answer(
        "Я понимаю текстовые вопросы и файлы .txt, .pdf, .docx. "
        "Отправьте документ или задайте вопрос."
    )


# ---------------------------------------------------------------------------
# Запуск
# ---------------------------------------------------------------------------


async def main() -> None:
    bot = Bot(token=config.BOT_TOKEN)
    dispatcher = Dispatcher()
    dispatcher.include_router(router)

    try:
        await bot.set_my_commands(
            [
                BotCommand(command="start", description="Начать работу"),
                BotCommand(command="help", description="Помощь"),
                BotCommand(command="files", description="Файлы в базе знаний"),
                BotCommand(command="reset", description="Очистить историю диалога"),
                BotCommand(command="clear_documents", description="Удалить все документы"),
            ]
        )
    except TelegramAPIError:
        logger.warning("Не удалось установить меню команд", exc_info=True)

    await bot.delete_webhook(drop_pending_updates=True)

    logger.info(
        "Бот запущен. Чат-модель: %s, эмбеддинги: %s, ChromaDB: %s, память: %s (TTL %s ч)",
        config.OPENAI_MODEL,
        config.OPENAI_EMBEDDING_MODEL,
        config.CHROMA_PATH,
        config.HISTORY_DB_PATH,
        config.HISTORY_TTL_HOURS,
    )
    await dispatcher.start_polling(bot)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("chromadb").setLevel(logging.WARNING)

    try:
        asyncio.run(main())
    except (KeyboardInterrupt, SystemExit):
        logger.info("Бот остановлен")
