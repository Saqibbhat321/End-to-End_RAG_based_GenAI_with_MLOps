"""Unit tests for document loaders."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.services.ingestion.loaders import (
    DocumentLoaderFactory,
    TextLoader,
    RawDocument,
)


class TestTextLoader:
    def test_loads_txt_file(self, sample_document: Path):
        loader = TextLoader()
        assert loader.can_handle(sample_document)
        doc = loader.load(sample_document)
        assert isinstance(doc, RawDocument)
        assert len(doc.content) > 100
        assert doc.word_count > 0
        assert doc.metadata["file_type"] == "txt"
        assert doc.metadata["source"] == str(sample_document)

    def test_content_hash_is_deterministic(self, sample_document: Path):
        loader = TextLoader()
        doc1 = loader.load(sample_document)
        doc2 = loader.load(sample_document)
        assert doc1.content_hash == doc2.content_hash

    def test_handles_utf8_encoding(self, tmp_path: Path):
        txt = tmp_path / "unicode.txt"
        txt.write_text("AI系统 – Système d'IA – ذكاء اصطناعي", encoding="utf-8")
        loader = TextLoader()
        doc = loader.load(txt)
        assert "AI" in doc.content

    def test_handles_markdown(self, tmp_path: Path):
        md = tmp_path / "readme.md"
        md.write_text("# RAG System\n\nThis is a **test** document.")
        loader = TextLoader()
        doc = loader.load(md)
        assert "RAG System" in doc.content


class TestDocumentLoaderFactory:
    def test_selects_text_loader_for_txt(self, sample_document: Path):
        loader = DocumentLoaderFactory.get_loader(sample_document)
        assert isinstance(loader, TextLoader)

    def test_raises_for_unsupported_extension(self, tmp_path: Path):
        unknown = tmp_path / "file.xyz"
        unknown.write_text("content")
        with pytest.raises(ValueError, match="No loader registered"):
            DocumentLoaderFactory.get_loader(unknown)

    def test_auto_load(self, sample_document: Path):
        doc = DocumentLoaderFactory.load(sample_document)
        assert doc.word_count > 0
        assert doc.content_hash
