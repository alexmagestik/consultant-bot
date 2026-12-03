"""Работа с документами и векторной базой ChromaDB."""

from __future__ import annotations

import io
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

import chromadb
from chromadb.config import Settings
from docx import Document
from pypdf import PdfReader

SUPPORTED_EXTENSIONS = {".txt", ".pdf", ".docx"}

# Разделители от «крупных» к «мелким»: сначала пробуем резать по абзацам,
# затем по строкам/предложениям и только в конце — по словам.
_SEPARATORS = ["\n\n", "\n", ". ", "! ", "? ", "; ", ", ", " "]


class DocumentError(Exception):
    """Ошибка обработки документа с понятным пользователю текстом."""


@dataclass(frozen=True)
class SearchResult:
    text: str
    filename: str
    chunk_index: int
    distance: float | None = None


@dataclass(frozen=True)
class DocumentInfo:
    filename: str
    chunks: int
    created_at: str


# ---------------------------------------------------------------------------
# Извлечение текста
# ---------------------------------------------------------------------------


def _decode_text(data: bytes) -> str:
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        try:
            return data.decode("utf-16")
        except UnicodeDecodeError:
            pass

    for encoding in ("utf-8-sig", "cp1251"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue

    return data.decode("utf-8", errors="replace")


def _extract_txt(data: bytes) -> str:
    return _decode_text(data)


def _extract_pdf(data: bytes) -> str:
    try:
        reader = PdfReader(io.BytesIO(data))
    except Exception as exc:  # noqa: BLE001 - сообщение зависит от парсера
        raise DocumentError("Не удалось открыть PDF-файл. Возможно, он повреждён.") from exc

    if reader.is_encrypted:
        try:
            if not reader.decrypt(""):
                raise DocumentError("PDF защищён паролем. Загрузите файл без пароля.")
        except DocumentError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise DocumentError("PDF защищён паролем. Загрузите файл без пароля.") from exc

    pages: list[str] = []
    for page in reader.pages:
        try:
            text = page.extract_text() or ""
        except Exception:  # noqa: BLE001 - отдельная страница может не разбираться
            text = ""
        if text.strip():
            pages.append(text)

    return "\n\n".join(pages)


def _extract_docx(data: bytes) -> str:
    try:
        document = Document(io.BytesIO(data))
    except Exception as exc:  # noqa: BLE001
        raise DocumentError(
            "Не удалось открыть DOCX-файл. Возможно, он повреждён или это старый формат .doc."
        ) from exc

    parts = [paragraph.text for paragraph in document.paragraphs if paragraph.text.strip()]

    for table in document.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells]
            if any(cells):
                parts.append(" | ".join(cells))

    return "\n".join(parts)


def extract_text(filename: str, data: bytes) -> str:
    """Извлекает текст из txt/pdf/docx и нормализует пробелы."""
    extension = Path(filename).suffix.lower()
    if extension == ".txt":
        text = _extract_txt(data)
    elif extension == ".pdf":
        text = _extract_pdf(data)
    elif extension == ".docx":
        text = _extract_docx(data)
    else:
        raise DocumentError(
            "Формат не поддерживается. Загрузите файл .txt, .pdf или .docx."
        )

    return normalize_text(text)


def normalize_text(text: str) -> str:
    text = text.replace("\x00", " ").replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t\f\v]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


# ---------------------------------------------------------------------------
# Разбиение на чанки
# ---------------------------------------------------------------------------


def _split_recursive(text: str, separators: list[str], size: int) -> list[str]:
    """Рекурсивно режет текст, стараясь сохранять границы абзацев и предложений."""
    if len(text) <= size:
        return [text]

    if not separators:
        return [text[start : start + size] for start in range(0, len(text), size)]

    separator, rest = separators[0], separators[1:]
    parts = text.split(separator)
    if len(parts) == 1:
        return _split_recursive(text, rest, size)

    pieces: list[str] = []
    buffer = ""
    for part in parts:
        addition = part if not buffer else separator + part
        if len(buffer) + len(addition) <= size:
            buffer += addition
            continue

        if buffer:
            pieces.append(buffer)
            buffer = ""

        if len(part) > size:
            pieces.extend(_split_recursive(part, rest, size))
        else:
            buffer = part

    if buffer:
        pieces.append(buffer)
    return pieces


def chunk_text(
    text: str,
    size: int = 1000,
    overlap: int = 150,
) -> list[str]:
    """Разбивает текст на пересекающиеся чанки размером примерно `size` символов."""
    if size <= 0:
        raise ValueError("Размер чанка должен быть положительным")

    text = normalize_text(text)
    if not text:
        return []

    overlap = max(0, min(overlap, size - 1))
    pieces = [
        piece.strip()
        for piece in _split_recursive(text, _SEPARATORS, size)
        if piece.strip()
    ]

    if overlap == 0 or len(pieces) <= 1:
        return pieces

    chunks: list[str] = []
    previous = ""
    for piece in pieces:
        if previous:
            tail = previous[-overlap:]
            # Не начинаем перекрытие с середины слова.
            boundary = tail.find(" ")
            if 0 <= boundary < len(tail) - 1:
                tail = tail[boundary + 1 :]
            chunk = f"{tail}\n{piece}".strip()
        else:
            chunk = piece
        chunks.append(chunk)
        previous = piece

    return chunks


# ---------------------------------------------------------------------------
# Векторное хранилище
# ---------------------------------------------------------------------------


class VectorStore:
    """Персистентная коллекция ChromaDB с фильтрацией по chat_id."""

    def __init__(self, path: Path, collection_name: str) -> None:
        path.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(
            path=str(path),
            settings=Settings(anonymized_telemetry=False),
        )
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    @property
    def collection_name(self) -> str:
        return self._collection.name

    def add_document(
        self,
        chat_id: int,
        filename: str,
        chunks: list[str],
        embeddings: list[list[float]],
    ) -> None:
        if not chunks:
            raise ValueError("Нельзя добавить пустой документ")
        if len(chunks) != len(embeddings):
            raise ValueError("Количество чанков и эмбеддингов не совпадает")

        created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        self._collection.add(
            ids=[uuid4().hex for _ in chunks],
            documents=chunks,
            embeddings=embeddings,
            metadatas=[
                {
                    "chat_id": int(chat_id),
                    "filename": filename,
                    "chunk_index": index,
                    "created_at": created_at,
                }
                for index in range(len(chunks))
            ],
        )

    def delete_document(self, chat_id: int, filename: str) -> None:
        self._collection.delete(
            where={
                "$and": [
                    {"chat_id": int(chat_id)},
                    {"filename": filename},
                ]
            }
        )

    def clear_chat(self, chat_id: int) -> None:
        self._collection.delete(where={"chat_id": int(chat_id)})

    def has_documents(self, chat_id: int) -> bool:
        result = self._collection.get(
            where={"chat_id": int(chat_id)},
            limit=1,
            include=["metadatas"],
        )
        return bool(result.get("ids"))

    def search(
        self,
        chat_id: int,
        query_embedding: list[float],
        top_k: int = 5,
    ) -> list[SearchResult]:
        if top_k <= 0 or not query_embedding:
            return []

        result = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            where={"chat_id": int(chat_id)},
            include=["documents", "metadatas", "distances"],
        )

        documents = (result.get("documents") or [[]])[0] or []
        metadatas = (result.get("metadatas") or [[]])[0] or []
        distances = (result.get("distances") or [[]])[0] or []

        search_results: list[SearchResult] = []
        for document, metadata, distance in zip(documents, metadatas, distances):
            metadata = metadata or {}
            search_results.append(
                SearchResult(
                    text=document or "",
                    filename=str(metadata.get("filename", "без названия")),
                    chunk_index=int(metadata.get("chunk_index", 0)),
                    distance=float(distance) if distance is not None else None,
                )
            )
        return search_results

    def list_documents(self, chat_id: int) -> list[DocumentInfo]:
        result = self._collection.get(
            where={"chat_id": int(chat_id)},
            include=["metadatas"],
        )
        metadatas: list[dict[str, Any]] = result.get("metadatas") or []

        summary: dict[str, dict[str, Any]] = {}
        for metadata in metadatas:
            if not metadata:
                continue
            filename = str(metadata.get("filename", "без названия"))
            created_at = str(metadata.get("created_at", ""))
            entry = summary.setdefault(
                filename,
                {"chunks": 0, "created_at": created_at},
            )
            entry["chunks"] += 1
            if created_at > entry["created_at"]:
                entry["created_at"] = created_at

        documents = [
            DocumentInfo(
                filename=filename,
                chunks=entry["chunks"],
                created_at=entry["created_at"],
            )
            for filename, entry in summary.items()
        ]
        return sorted(documents, key=lambda item: item.filename.lower())
