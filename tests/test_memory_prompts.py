from __future__ import annotations

import tempfile
import time
import unittest
from pathlib import Path

from memory import DialogMemory
from prompts import build_system_prompt
from rag import SearchResult


class DialogMemoryTests(unittest.TestCase):
    def test_add_get_clear(self) -> None:
        memory = DialogMemory()
        memory.add(1, "user", "Привет")
        memory.add(1, "assistant", "Здравствуйте")
        memory.add(2, "user", "Другой чат")

        self.assertEqual(
            memory.get(1),
            [
                {"role": "user", "content": "Привет"},
                {"role": "assistant", "content": "Здравствуйте"},
            ],
        )
        self.assertEqual(len(memory.get(2)), 1)

        memory.clear(1)
        self.assertEqual(memory.get(1), [])
        self.assertEqual(len(memory.get(2)), 1)

    def test_messages_are_limited(self) -> None:
        memory = DialogMemory(max_messages=4, max_chars=10_000)
        for index in range(6):
            memory.add(1, "user", f"вопрос {index}")
            memory.add(1, "assistant", f"ответ {index}")

        history = memory.get(1)
        self.assertEqual(len(history), 4)
        self.assertEqual(history[0]["content"], "вопрос 4")
        self.assertEqual(history[-1]["content"], "ответ 5")

    def test_history_starts_with_user_message(self) -> None:
        memory = DialogMemory(max_messages=3)
        memory.add(1, "user", "вопрос 1")
        memory.add(1, "assistant", "ответ 1")
        memory.add(1, "user", "вопрос 2")
        memory.add(1, "assistant", "ответ 2")

        history = memory.get(1)
        self.assertEqual(history[0]["role"], "user")

    def test_char_limit(self) -> None:
        memory = DialogMemory(max_messages=100, max_chars=50)
        memory.add(1, "user", "а" * 40)
        memory.add(1, "assistant", "б" * 40)
        memory.add(1, "user", "в" * 10)
        memory.add(1, "assistant", "г" * 10)

        history = memory.get(1)
        self.assertLessEqual(sum(len(item["content"]) for item in history), 50)
        self.assertEqual(history[0]["role"], "user")

    def test_history_survives_restart(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "history.sqlite3"

            first = DialogMemory(db_path=db_path)
            first.add(1, "user", "Меня зовут Алекс")
            first.add(1, "assistant", "Запомнил")
            first.close()

            second = DialogMemory(db_path=db_path)
            self.assertEqual(
                second.get(1),
                [
                    {"role": "user", "content": "Меня зовут Алекс"},
                    {"role": "assistant", "content": "Запомнил"},
                ],
            )
            second.clear(1)
            second.close()

            third = DialogMemory(db_path=db_path)
            self.assertEqual(third.get(1), [])
            third.close()

    def test_history_expires_by_ttl(self) -> None:
        memory = DialogMemory(ttl_seconds=0.01)
        memory.add(1, "user", "старый вопрос")
        time.sleep(0.02)
        self.assertEqual(memory.get(1), [])

    def test_chats_are_isolated_in_storage(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "history.sqlite3"
            memory = DialogMemory(db_path=db_path)
            memory.add(1, "user", "вопрос первого чата")
            memory.add(2, "user", "вопрос второго чата")

            self.assertEqual(len(memory.get(1)), 1)
            self.assertEqual(len(memory.get(2)), 1)

            memory.clear(1)
            self.assertEqual(memory.get(1), [])
            self.assertEqual(len(memory.get(2)), 1)
            memory.close()


class SystemPromptTests(unittest.TestCase):
    def test_without_documents(self) -> None:
        prompt = build_system_prompt([], has_documents=False)
        self.assertIn("не загружал документы", prompt)

    def test_without_relevant_fragments(self) -> None:
        prompt = build_system_prompt([], has_documents=True)
        self.assertIn("не найдено фрагментов", prompt)

    def test_with_results(self) -> None:
        results = [
            SearchResult(text="Гарантия 24 месяца", filename="dogovor.pdf", chunk_index=0)
        ]
        prompt = build_system_prompt(results, has_documents=True)
        self.assertIn("dogovor.pdf", prompt)
        self.assertIn("Гарантия 24 месяца", prompt)

    def test_history_note_when_history_exists(self) -> None:
        prompt = build_system_prompt([], has_documents=False, history_count=4)
        self.assertIn("уже есть предыдущие сообщения (4 шт.)", prompt)
        self.assertIn("не говори", prompt)

    def test_history_note_when_history_empty(self) -> None:
        prompt = build_system_prompt([], has_documents=False)
        self.assertIn("Предыдущих сообщений в этом диалоге пока нет", prompt)


if __name__ == "__main__":
    unittest.main()
