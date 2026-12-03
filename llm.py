"""Обёртка над OpenAI: эмбеддинги и генерация ответов."""

from __future__ import annotations

from openai import AsyncOpenAI


class AIClient:
    def __init__(
        self,
        api_key: str,
        chat_model: str,
        embedding_model: str,
        temperature: float = 0.2,
        max_tokens: int = 1200,
    ) -> None:
        self._client = AsyncOpenAI(api_key=api_key, timeout=90.0, max_retries=2)
        self.chat_model = chat_model
        self.embedding_model = embedding_model
        self.temperature = temperature
        self.max_tokens = max_tokens

    async def embed_texts(
        self, texts: list[str], batch_size: int = 64
    ) -> list[list[float]]:
        """Возвращает эмбеддинги для списка текстов (с батчингом)."""
        if not texts:
            return []

        vectors: list[list[float]] = []
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            response = await self._client.embeddings.create(
                model=self.embedding_model,
                input=batch,
            )
            data = sorted(response.data, key=lambda item: item.index)
            vectors.extend(item.embedding for item in data)
        return vectors

    async def chat(self, messages: list[dict[str, str]]) -> str:
        """Отправляет сообщения в чат-модель и возвращает текст ответа."""
        response = await self._client.chat.completions.create(
            model=self.chat_model,
            messages=messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        content = response.choices[0].message.content or ""
        return content.strip()
