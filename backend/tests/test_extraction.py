"""Reading text out of uploaded PDF and Word files, including the hostile and awkward cases."""

import io
import zipfile

import pytest

from app.services.extraction import (
    MAX_PDF_PAGES,
    UnreadableDocumentError,
    UnsupportedFileError,
    extract_document,
)

SENTENCE = "The quick brown fox jumps over the lazy dog near the quiet river bank today."


# ---------------------------------------------------------------- Word
def test_docx_paragraphs_are_extracted_in_order(make_docx):
    doc = extract_document(make_docx(["First paragraph here.", "Second paragraph follows.", "Third one ends it."]))
    assert doc.kind == "docx" and doc.pages is None
    assert doc.text.index("First") < doc.text.index("Second") < doc.text.index("Third")


def test_docx_tables_are_read_in_place(make_docx):
    doc = extract_document(make_docx(["Before the table.", "After the table."], table=[["Name", "Score"], ["Ada", "99"]]))
    assert doc.text.index("Before") < doc.text.index("Ada") < doc.text.index("After")
    assert "Name" in doc.text and "99" in doc.text


def test_docx_with_no_text_is_rejected(make_docx):
    with pytest.raises(UnreadableDocumentError, match="No text"):
        extract_document(make_docx([""]))


def test_a_zip_bomb_inside_a_docx_is_refused_before_it_is_parsed(make_docx):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("word/document.xml", b"<w:document>" + b"A" * 30_000_000 + b"</w:document>")  # about 30 KB once compressed
    assert len(buffer.getvalue()) < 100_000
    with pytest.raises(UnreadableDocumentError, match="too large"):
        extract_document(buffer.getvalue())


def test_a_corrupt_docx_is_rejected(make_docx):
    broken = make_docx(["Some text here."])[:200] + b"garbage"
    with pytest.raises((UnreadableDocumentError, UnsupportedFileError)):
        extract_document(broken)


# ---------------------------------------------------------------- PDF
def test_pdf_pages_are_extracted_and_joined(make_pdf):
    doc = extract_document(make_pdf([f"Page one. {SENTENCE}", f"Page two. {SENTENCE}"]))
    assert doc.kind == "pdf" and doc.pages == 2
    assert "Page one" in doc.text and doc.text.index("Page one") < doc.text.index("Page two")


def test_a_scanned_pdf_without_a_text_layer_gets_a_helpful_message(make_pdf):
    with pytest.raises(UnreadableDocumentError, match="scanned"):
        extract_document(make_pdf(["", ""]))


def test_a_corrupt_pdf_is_rejected(make_pdf):
    with pytest.raises(UnreadableDocumentError):
        extract_document(b"%PDF-1.4\nthis is not really a pdf at all")


def test_an_encrypted_pdf_is_rejected_with_a_clear_message(make_pdf):
    from pypdf import PdfReader, PdfWriter

    writer = PdfWriter(clone_from=PdfReader(io.BytesIO(make_pdf([SENTENCE]))))
    writer.encrypt("secret", algorithm="RC4-128")
    out = io.BytesIO()
    writer.write(out)
    with pytest.raises(UnreadableDocumentError, match="password"):
        extract_document(out.getvalue())


def test_a_pdf_with_too_many_pages_is_refused(make_pdf):
    with pytest.raises(UnreadableDocumentError, match="pages"):
        extract_document(make_pdf([SENTENCE] * (MAX_PDF_PAGES + 1)))


# ---------------------------------------------------------------- what counts as a supported file
def test_the_file_type_comes_from_the_content_not_the_filename(make_docx):
    assert extract_document(make_docx([SENTENCE])).kind == "docx"  # no filename is even considered


@pytest.mark.parametrize("data", [b"just some plain text, not a document", b"", b"\x89PNG\r\n\x1a\n" + b"0" * 50])
def test_other_content_is_unsupported(data):
    with pytest.raises(UnsupportedFileError):
        extract_document(data)


def test_legacy_word_documents_ask_for_a_docx_instead():
    with pytest.raises(UnsupportedFileError, match="docx"):
        extract_document(bytes.fromhex("D0CF11E0A1B11AE1") + b"\x00" * 100)


def test_other_zip_based_files_are_unsupported():
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as z:
        z.writestr("xl/workbook.xml", "<x/>")  # an Excel file, not a Word file
    with pytest.raises(UnsupportedFileError):
        extract_document(buffer.getvalue())


def test_extracted_text_is_tidied(make_pdf):
    doc = extract_document(make_pdf([f"Spaced     out   {SENTENCE}"]))
    assert "  " not in doc.text and "\x00" not in doc.text
