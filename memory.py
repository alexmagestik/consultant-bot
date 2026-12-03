"""Кратковременная память диалога на SQLite.

История переживает перезапуск процесса, но остаётся кратковременной:
она ограничена последними сообщениями, лимитом символов и TTL.
"""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path


class DialogMemory:
    """Хранит последние сообщения диалога для каждого чата."""

    def __init__(
        self,
        max_messages: int = 16,
        max_chars: int = 12_000,
        ttl_seconds: int | None = None,
        db_path: str | Path = ":memory:",
    ) -> None:
        self._max_messages = max(1, max_messages)
        self._max_chars = max(1, max_chars)
        self._ttl_seconds = ttl_seconds

        raw_path = str(db_path)
        if raw_path != ":memory:":
            path = Path(raw_path).expanduser()
            path.parent.mkdir(parents=True, exist_ok=True)
            raw_path = str(path)

        self._db = sqlite3.connect(raw_path, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA busy_timeout = 5000")
        if raw_path != ":memory:":
            self._db.execute("PRAGMA journal_mode = WAL")

        with self._db:
            self._db.execute(
                """
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    chat_id INTEGER NOT NULL,
                    role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
                    content TEXT NOT NULL,
                    created_at REAL NOT NULL
                )
                """
            )
            self._db.execute(
                "CREATE INDEX IF NOT EXISTS idx_messages_chat "
                "ON messages(chat_id, id)"
            )
            self._purge_expired()

    def add(self, chat_id: int, role: str, content: str) -> None:
        if role not in ("user", "assistant"):
            raise ValueError(f"Неподдерживаемая роль: {role}")
        content = content.strip()
        if not content:
            return

        with self._db:
            self._db.execute(
                "INSERT INTO messages (chat_id, role, content, created_at) "
                "VALUES (?, ?, ?, ?)",
                (int(chat_id), role, content, time.time()),
            )
            self._purge_expired(chat_id)
            self._trim(chat_id)

    def get(self, chat_id: int) -> list[dict[str, str]]:
        """Возвращает последние сообщения диалога для чата."""
        with self._db:
            self._purge_expired(chat_id)

        rows = self._db.execute(
            "SELECT role, content FROM messages WHERE chat_id = ? "
            "ORDER BY id ASC",
            (int(chat_id),),
        ).fetchall()

        # На случай, если лимиты уменьшили в настройках между запусками.
        rows = rows[-self._max_messages :]
        while rows and rows[0]["role"] != "user":
            rows.pop(0)

        return [
            {"role": row["role"], "content": row["content"]}
            for row in rows
        ]

    def clear(self, chat_id: int) -> None:
        with self._db:
            self._db.execute(
                "DELETE FROM messages WHERE chat_id = ?",
                (int(chat_id),),
            )

    def close(self) -> None:
        self._db.close()

    def _purge_expired(self, chat_id: int | None = None) -> None:
        if not self._ttl_seconds:
            return

        cutoff = time.time() - self._ttl_seconds
        if chat_id is None:
            self._db.execute(
                "DELETE FROM messages WHERE created_at < ?",
                (cutoff,),
            )
        else:
            self._db.execute(
                "DELETE FROM messages WHERE chat_id = ? AND created_at < ?",
                (int(chat_id), cutoff),
            )

    def _trim(self, chat_id: int) -> None:
        rows = self._db.execute(
            "SELECT id, role, content FROM messages WHERE chat_id = ? "
            "ORDER BY id ASC",
            (int(chat_id),),
        ).fetchall()
        if not rows:
            return

        total_chars = sum(len(row["content"]) for row in rows)
        removed_ids: list[int] = []

        while len(rows) > self._max_messages:
            removed = rows.pop(0)
            removed_ids.append(removed["id"])
            total_chars -= len(removed["content"])

        while len(rows) > 1 and total_chars > self._max_chars:
            removed = rows.pop(0)
            removed_ids.append(removed["id"])
            total_chars -= len(removed["content"])

        # Диалог для модели должен начинаться с реплики пользователя.
        while rows and rows[0]["role"] != "user":
            removed = rows.pop(0)
            removed_ids.append(removed["id"])

        if removed_ids:
            self._db.executemany(
                "DELETE FROM messages WHERE id = ?",
                [(message_id,) for message_id in removed_ids],
            )
