import io

import pytest
from docx import Document
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from workbench.exceptions import DocumentParseError
from workbench.ingestion.parsers import (
    MAX_FILE_BYTES,
    parse_document,
    validate_document_batch,
)


def _docx_bytes(text: str) -> bytes:
    document = Document()
    document.add_paragraph(text)
    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def _pdf_bytes(text: str) -> bytes:
    writer = PdfWriter()
    page = writer.add_blank_page(width=612, height=792)
    font = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    page[NameObject("/Resources")] = DictionaryObject(
        {
            NameObject("/Font"): DictionaryObject(
                {NameObject("/F1"): writer._add_object(font)}
            )
        }
    )
    stream = DecodedStreamObject()
    safe_text = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream.set_data(f"BT /F1 12 Tf 72 720 Td ({safe_text}) Tj ET".encode())
    page[NameObject("/Contents")] = writer._add_object(stream)
    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


def test_parse_utf8_text_and_markdown():
    text = parse_document(
        "feedback.txt",
        "运营人员反馈整理需求耗时。".encode(),
        "user_feedback",
    )
    markdown = parse_document(
        "prd.md",
        "# 目标\n缩短需求整理时间".encode(),
        "prd",
    )

    assert text.content == "运营人员反馈整理需求耗时。"
    assert markdown.content.startswith("# 目标")


def test_reject_unsupported_empty_and_oversized_files():
    with pytest.raises(DocumentParseError, match="不支持"):
        parse_document("sheet.xlsx", b"data", "prd")
    with pytest.raises(DocumentParseError, match="为空"):
        parse_document("empty.txt", b"", "user_feedback")
    with pytest.raises(DocumentParseError, match="10MB"):
        parse_document("large.txt", b"x" * (MAX_FILE_BYTES + 1), "user_feedback")


def test_validate_document_batch_rejects_more_than_five_files():
    documents = [
        parse_document(f"{index}.txt", b"content", "user_feedback")
        for index in range(6)
    ]

    with pytest.raises(DocumentParseError, match="最多上传 5 个文件"):
        validate_document_batch(documents)


def test_parse_docx_and_text_pdf():
    docx = parse_document(
        "prd.docx",
        _docx_bytes("需求目标：缩短整理时间"),
        "prd",
    )
    pdf = parse_document(
        "api.pdf",
        _pdf_bytes("POST /requirements returns 201"),
        "api_document",
    )

    assert "缩短整理时间" in docx.content
    assert "POST /requirements" in pdf.content
    assert "[第 1 页]" in pdf.content


def test_reject_pdf_without_text():
    writer = PdfWriter()
    writer.add_blank_page(width=612, height=792)
    buffer = io.BytesIO()
    writer.write(buffer)

    with pytest.raises(DocumentParseError, match="不支持 OCR"):
        parse_document("scan.pdf", buffer.getvalue(), "prd")
