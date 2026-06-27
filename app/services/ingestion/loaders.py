"""Multi-format document loaders: PDF, DOCX, TXT/MD."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import chardet

from app.core.logging import get_logger

logger = get_logger(__name__)


@dataclass
class RawDocument:
    """Parsed document before chunking."""

    content: str
    metadata: dict
    page_count: int = 0
    word_count: int = 0
    language: str = "en"
    content_hash: str = field(init=False)

    def __post_init__(self) -> None:
        self.content_hash = hashlib.sha256(self.content.encode()).hexdigest()
        if not self.word_count:
            self.word_count = len(self.content.split())


class DocumentLoader(Protocol):
    """Interface every format-specific loader must satisfy."""

    def load(self, file_path: Path) -> RawDocument:
        """Parse file and return a RawDocument."""
        ...

    def can_handle(self, file_path: Path) -> bool:
        """Return True when this loader supports the given file."""
        ...


class PDFLoader:
    """Extracts text and metadata from PDF files using pypdf."""

    SUPPORTED_EXTENSIONS = {".pdf"}

    def can_handle(self, file_path: Path) -> bool:
        return file_path.suffix.lower() in self.SUPPORTED_EXTENSIONS

    def load(self, file_path: Path) -> RawDocument:
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise RuntimeError("pypdf is not installed. Run: pip install pypdf") from exc

        logger.info("Loading PDF", path=str(file_path))
        reader = PdfReader(str(file_path))

        pages_text: list[str] = []
        for page in reader.pages:
            text = page.extract_text() or ""
            pages_text.append(text)

        full_text = "\n\n".join(pages_text)
        full_text = self._clean_text(full_text)

        raw_meta = reader.metadata or {}
        metadata = {
            "title": str(raw_meta.get("/Title", "")),
            "author": str(raw_meta.get("/Author", "")),
            "creator": str(raw_meta.get("/Creator", "")),
            "producer": str(raw_meta.get("/Producer", "")),
            "subject": str(raw_meta.get("/Subject", "")),
            "source": str(file_path),
            "file_type": "pdf",
            "page_count": len(reader.pages),
        }

        return RawDocument(
            content=full_text,
            metadata=metadata,
            page_count=len(reader.pages),
        )

    @staticmethod
    def _clean_text(text: str) -> str:
        text = re.sub(r"\x00", "", text)
        text = re.sub(r" +", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()


class DOCXLoader:
    """Extracts text and metadata from DOCX files using python-docx."""

    SUPPORTED_EXTENSIONS = {".docx", ".doc"}

    def can_handle(self, file_path: Path) -> bool:
        return file_path.suffix.lower() in self.SUPPORTED_EXTENSIONS

    def load(self, file_path: Path) -> RawDocument:
        try:
            import docx
        except ImportError as exc:
            raise RuntimeError(
                "python-docx is not installed. Run: pip install python-docx"
            ) from exc

        logger.info("Loading DOCX", path=str(file_path))
        document = docx.Document(str(file_path))

        paragraphs = [p.text for p in document.paragraphs if p.text.strip()]

        # Extract tables as structured text
        table_texts: list[str] = []
        for table in document.tables:
            rows = []
            for row in table.rows:
                cells = [cell.text.strip() for cell in row.cells]
                rows.append(" | ".join(cells))
            table_texts.append("\n".join(rows))

        full_text = "\n\n".join(paragraphs)
        if table_texts:
            full_text += "\n\n" + "\n\n".join(table_texts)

        core_props = document.core_properties
        metadata = {
            "title": core_props.title or "",
            "author": core_props.author or "",
            "subject": core_props.subject or "",
            "description": core_props.description or "",
            "keywords": core_props.keywords or "",
            "source": str(file_path),
            "file_type": "docx",
            "paragraph_count": len(paragraphs),
        }

        return RawDocument(content=full_text, metadata=metadata)

    @staticmethod
    def _clean_text(text: str) -> str:
        text = re.sub(r" +", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()


class TextLoader:
    """Loads plain-text and Markdown files with encoding detection."""

    SUPPORTED_EXTENSIONS = {".txt", ".md", ".rst", ".csv", ".json"}

    def can_handle(self, file_path: Path) -> bool:
        return file_path.suffix.lower() in self.SUPPORTED_EXTENSIONS

    def load(self, file_path: Path) -> RawDocument:
        logger.info("Loading text file", path=str(file_path))
        raw_bytes = file_path.read_bytes()

        detected = chardet.detect(raw_bytes)
        encoding = detected.get("encoding") or "utf-8"

        try:
            content = raw_bytes.decode(encoding)
        except (UnicodeDecodeError, LookupError):
            content = raw_bytes.decode("utf-8", errors="replace")

        content = re.sub(r"\r\n", "\n", content)
        content = re.sub(r"\r", "\n", content)
        content = re.sub(r"\n{4,}", "\n\n\n", content)

        metadata = {
            "source": str(file_path),
            "file_type": file_path.suffix.lstrip("."),
            "encoding": encoding,
            "title": file_path.stem,
        }

        return RawDocument(content=content.strip(), metadata=metadata)


class DocumentLoaderFactory:
    """Selects the appropriate loader for a given file path."""

    _loaders: list[DocumentLoader] = [PDFLoader(), DOCXLoader(), TextLoader()]

    @classmethod
    def get_loader(cls, file_path: Path) -> DocumentLoader:
        for loader in cls._loaders:
            if loader.can_handle(file_path):
                return loader
        raise ValueError(
            f"No loader registered for file type '{file_path.suffix}'. "
            f"Supported types: pdf, docx, txt, md"
        )

    @classmethod
    def load(cls, file_path: Path) -> RawDocument:
        """Auto-detect and load a document."""
        loader = cls.get_loader(file_path)
        doc = loader.load(file_path)
        logger.info(
            "Document loaded",
            path=str(file_path),
            words=doc.word_count,
            pages=doc.page_count,
        )
        return doc
