from __future__ import annotations

import io
from pathlib import Path

from docx import Document
from pypdf import PdfReader

from workbench.core.models import SourceDocument, SourceType
from workbench.exceptions import DocumentParseError


MAX_FILE_BYTES = 10 * 1024 * 1024
MAX_FILE_COUNT = 5
SUPPORTED_EXTENSIONS = {".txt", ".md", ".pdf", ".docx"}


def parse_document(
    filename: str,
    data: bytes,
    source_type: SourceType,
) -> SourceDocument:
    extension = Path(filename).suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        raise DocumentParseError(
            f"{filename} 格式不支持，仅支持 TXT、Markdown、PDF 和 DOCX"
        )
    if not data:
        raise DocumentParseError(f"{filename} 为空")
    if len(data) > MAX_FILE_BYTES:
        raise DocumentParseError(f"{filename} 超过单文件 10MB 限制")

    if extension in {".txt", ".md"}:
        content = _parse_text(filename, data)
    elif extension == ".pdf":
        content = _parse_pdf(filename, data)
    else:
        content = _parse_docx(filename, data)

    normalized = "\n".join(line.rstrip() for line in content.splitlines()).strip()
    if not normalized:
        raise DocumentParseError(f"{filename} 未提取到文本")
    return SourceDocument(
        filename=filename,
        source_type=source_type,
        content=normalized,
    )


def validate_document_batch(documents: list[SourceDocument]) -> None:
    if len(documents) > MAX_FILE_COUNT:
        raise DocumentParseError("最多上传 5 个文件")


def _parse_text(filename: str, data: bytes) -> str:
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise DocumentParseError(f"{filename} 不是有效的 UTF-8 文本") from exc


def _parse_pdf(filename: str, data: bytes) -> str:
    try:
        reader = PdfReader(io.BytesIO(data))
        pages = []
        for index, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                pages.append(f"[第 {index} 页]\n{text}")
        if not pages:
            raise DocumentParseError(
                f"{filename} 未提取到文本，可能是扫描 PDF；阶段 A 不支持 OCR"
            )
        return "\n\n".join(pages)
    except DocumentParseError:
        raise
    except Exception as exc:
        raise DocumentParseError(f"{filename} PDF 解析失败") from exc


def _parse_docx(filename: str, data: bytes) -> str:
    try:
        document = Document(io.BytesIO(data))
        return "\n".join(
            paragraph.text.strip()
            for paragraph in document.paragraphs
            if paragraph.text.strip()
        )
    except Exception as exc:
        raise DocumentParseError(f"{filename} DOCX 解析失败") from exc
