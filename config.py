"""Настройки приложения. Значения читаются из .env."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")


def _required(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise RuntimeError(
            f"Не задана переменная окружения {name}. "
            f"Добавьте её в файл {BASE_DIR / '.env'}"
        )
    return value


def _int(name: str, default: int, minimum: int = 1) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise RuntimeError(f"{name} должно быть целым числом, получено: {raw!r}") from exc
    return max(value, minimum)


def _float(name: str, default: float) -> float:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise RuntimeError(f"{name} должно быть числом, получено: {raw!r}") from exc


# --- Обязательные настройки -------------------------------------------------
BOT_TOKEN = _required("BOT_TOKEN")
OPENAI_API_KEY = _required("OPENAI_API_KEY")

# --- Модели -----------------------------------------------------------------
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip() or "gpt-4o-mini"
OPENAI_EMBEDDING_MODEL = (
    os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small").strip()
    or "text-embedding-3-small"
)
OPENAI_TEMPERATURE = _float("OPENAI_TEMPERATURE", 0.2)
OPENAI_MAX_TOKENS = _int("OPENAI_MAX_TOKENS", 1200)

# --- RAG --------------------------------------------------------------------
CHROMA_PATH = Path(
    os.getenv("CHROMA_PATH", "").strip() or str(BASE_DIR / "chroma_db")
).expanduser()
CHROMA_COLLECTION = (
    os.getenv("CHROMA_COLLECTION", "consultant_documents").strip()
    or "consultant_documents"
)
RAG_TOP_K = _int("RAG_TOP_K", 5)
CHUNK_SIZE = _int("CHUNK_SIZE", 1000)
CHUNK_OVERLAP = _int("CHUNK_OVERLAP", 150)
MAX_CHUNKS_PER_FILE = _int("MAX_CHUNKS_PER_FILE", 2000)
MAX_FILE_MB = _int("MAX_FILE_MB", 20)

# --- Память диалога ---------------------------------------------------------
HISTORY_MAX_MESSAGES = _int("HISTORY_MAX_MESSAGES", 16)
HISTORY_MAX_CHARS = _int("HISTORY_MAX_CHARS", 12000)
HISTORY_DB_PATH = Path(
    os.getenv("HISTORY_DB_PATH", "").strip() or str(BASE_DIR / "history.sqlite3")
).expanduser()
# 0 — хранить историю без ограничения по времени.
HISTORY_TTL_HOURS = _int("HISTORY_TTL_HOURS", 24, minimum=0)

# --- Ограничения Telegram ---------------------------------------------------
TELEGRAM_MESSAGE_LIMIT = 4096
MAX_QUESTION_CHARS = 4000
