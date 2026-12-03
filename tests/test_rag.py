from __future__ import annotations

import io
import tempfile
import unittest
from pathlib import Path

from docx import Document

from rag import (
    DocumentError,
    VectorStore,
    chunk_text,
    extract_text,
    normalize_text,
)


def make_pdf(text: str) -> bytes:
    """Создаёт минимальный PDF с текстовым слоем (без внешних библиотек)."""
    stream = f"BT /F1 24 Tf 72 720 Td ({text}) Tj ET".encode("latin-1")
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        (
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>"
        ),
        (
            b"<< /Length "
            + str(len(stream)).encode()
            + b" >>\nstream\n"
            + stream
            + b"\nendstream"
        ),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]

    pdf = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, obj in enumerate(objects, start=1):
        offsets.append(len(pdf))
        pdf += f"{number} 0 obj\n".encode() + obj + b"\nendobj\n"

    xref_offset = len(pdf)
    pdf += f"xref\n0 {len(objects) + 1}\n".encode()
    pdf += b"0000000000 65535 f \n"
    for offset in offsets:
        pdf += f"{offset:010d} 00000 n \n".encode()
    pdf += (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
        f"startxref\n{xref_offset}\n%%EOF\n"
    ).encode()
    return bytes(pdf)


class ChunkingTests(unittest.TestCase):
    def test_short_text_is_single_chunk(self) -> None:
        self.assertEqual(chunk_text("Привет, мир!"), ["Привет, мир!"])

    def test_empty_text(self) -> None:
        self.assertEqual(chunk_text("   \n\n  "), [])

    def test_long_text_is_split_and_covers_all_content(self) -> None:
        sentences = [f"Предложение номер {index} с полезным текстом." for index in range(60)]
        text = " ".join(sentences)
        chunks = chunk_text(text, size=200, overlap=50)

        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(chunk.strip() for chunk in chunks))
        self.assertTrue(all(len(chunk) <= 251 for chunk in chunks))
        self.assertTrue(chunks[0].startswith("Предложение номер 0"))
        self.assertIn("Предложение номер 59", chunks[-1])

    def test_overlap_is_used(self) -> None:
        text = " ".join(f"Слово{index}" for index in range(200))
        chunks = chunk_text(text, size=120, overlap=40)
        self.assertGreater(len(chunks), 2)
        # Начало второго чанка должно пересекаться с концом первого.
        first_words = set(chunks[0].split())
        second_words = set(chunks[1].split())
        self.assertTrue(first_words & second_words)

    def test_text_is_normalized(self) -> None:
        self.assertEqual(normalize_text("a\r\n\r\n\r\nb   c"), "a\n\nb c")


class ExtractionTests(unittest.TestCase):
    def test_txt_utf8(self) -> None:
        text = "Тестовый документ. Привет!"
        self.assertEqual(extract_text("doc.txt", text.encode("utf-8")), text)

    def test_txt_cp1251(self) -> None:
        text = "Тестовый документ на русском"
        self.assertEqual(extract_text("doc.txt", text.encode("cp1251")), text)

    def test_docx(self) -> None:
        document = Document()
        document.add_paragraph("Первый абзац документа.")
        document.add_paragraph("Второй абзац с деталями.")
        table = document.add_table(rows=1, cols=2)
        table.cell(0, 0).text = "Ключ"
        table.cell(0, 1).text = "Значение"

        buffer = io.BytesIO()
        document.save(buffer)

        text = extract_text("doc.docx", buffer.getvalue())
        self.assertIn("Первый абзац документа.", text)
        self.assertIn("Второй абзац с деталями.", text)
        self.assertIn("Ключ | Значение", text)

    def test_pdf(self) -> None:
        text = extract_text("doc.pdf", make_pdf("Hello PDF document"))
        self.assertIn("Hello PDF document", text)

    def test_unsupported_extension(self) -> None:
        with self.assertRaises(DocumentError):
            extract_text("doc.rtf", b"hello")

    def test_broken_docx(self) -> None:
        with self.assertRaises(DocumentError):
            extract_text("doc.docx", b"not a docx")


class VectorStoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.store = VectorStore(Path(self._tmp.name), "test_collection")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    @staticmethod
    def _embedding(index: int) -> list[float]:
        vector = [0.0] * 8
        vector[index] = 1.0
        return vector

    def test_add_search_list_delete(self) -> None:
        self.assertFalse(self.store.has_documents(1))

        chunks = ["кошки любят спать", "собаки любят гулять"]
        self.store.add_document(
            1,
            "pets.txt",
            chunks,
            [self._embedding(0), self._embedding(1)],
        )

        self.assertTrue(self.store.has_documents(1))
        self.assertFalse(self.store.has_documents(2))

        results = self.store.search(1, self._embedding(1), top_k=2)
        self.assertEqual(len(results), 2)
        self.assertEqual(results[0].filename, "pets.txt")
        self.assertEqual(results[0].text, "собаки любят гулять")

        documents = self.store.list_documents(1)
        self.assertEqual(len(documents), 1)
        self.assertEqual(documents[0].chunks, 2)

        self.store.delete_document(1, "pets.txt")
        self.assertFalse(self.store.has_documents(1))

    def test_chats_are_isolated(self) -> None:
        self.store.add_document(1, "one.txt", ["текст первого чата"], [self._embedding(0)])
        self.store.add_document(2, "two.txt", ["текст второго чата"], [self._embedding(0)])

        results = self.store.search(1, self._embedding(0), top_k=5)
        self.assertEqual([result.filename for result in results], ["one.txt"])

        self.store.clear_chat(1)
        self.assertFalse(self.store.has_documents(1))
        self.assertTrue(self.store.has_documents(2))

    def test_delete_missing_document_is_safe(self) -> None:
        self.store.delete_document(123, "missing.txt")
        self.assertFalse(self.store.has_documents(123))


if __name__ == "__main__":
    unittest.main()
