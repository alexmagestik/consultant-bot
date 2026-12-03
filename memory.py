"""Кратковременная память диалога (хранится в процессе, по чатам)."""

from __future__ import annotations


class DialogMemory:
    """Хранит последние сообщения диалога для каждого чата.

    История ограничена и по количеству сообщений, и по суммарному
    количеству символов, чтобы не переполнять контекст модели.
    """

    def __init__(self, max_messages: int = 16, max_chars: int = 12_000) -> None:
        self._max_messages = max_messages
        self._max_chars = max_chars
        self._history: dict[int, list[dict[str, str]]] = {}

    def add(self, chat_id: int, role: str, content: str) -> None:
        if role not in ("user", "assistant"):
            raise ValueError(f"Неподдерживаемая роль: {role}")
        content = content.strip()
        if not content:
            return

        history = self._history.setdefault(chat_id, [])
        history.append({"role": role, "content": content})
        self._trim(history)

    def get(self, chat_id: int) -> list[dict[str, str]]:
        """Возвращает копию истории сообщений для чата."""
        return [dict(message) for message in self._history.get(chat_id, [])]

    def clear(self, chat_id: int) -> None:
        self._history.pop(chat_id, None)

    def _trim(self, history: list[dict[str, str]]) -> None:
        while len(history) > self._max_messages:
            history.pop(0)

        while (
            len(history) > 1
            and sum(len(message["content"]) for message in history) > self._max_chars
        ):
            history.pop(0)

        # Диалог для модели должен начинаться с реплики пользователя.
        while history and history[0]["role"] != "user":
            history.pop(0)
