"""Read text out of uploaded PDF and Word (.docx) files, in memory, with defences against hostile files.

ML STEP: data input for inference (deployment).

SECURITY: the file's type is decided from its bytes, never from its name or the Content-Type the client claims.
Nothing is written to disk. Limits (pages, decompressed size) stop a small file from consuming a lot of memory or time.

SOLID: Open/Closed. ``READERS`` pairs a "is this my format?" check with a reader. A new format is one more pair.
"""

from __future__ import annotations

import io
import re
import zipfile
from collections.abc import Callable
from dataclasses import dataclass

MAX_PDF_PAGES = 300
MAX_DOCX_PART_BYTES = 20_000_000  # largest single decompressed part (document.xml) we will parse
MAX_DOCX_TOTAL_BYTES = 100_000_000
MAX_DOCX_ENTRIES = 2_000

_PDF_MAGIC = b"%PDF-"
_ZIP_MAGIC = b"PK\x03\x04"
_OLE_MAGIC = bytes.fromhex("D0CF11E0A1B11AE1")  # legacy binary .doc
_SPACES = re.compile(r"[ \t\f\v ]+")
_BLANK_LINES = re.compile(r"\n{3,}")


class UnsupportedFileError(ValueError):
    """The file is not a PDF or a .docx."""


class UnreadableDocumentError(ValueError):
    """The file is the right type but its text cannot be read (corrupt, encrypted, scanned, or too big)."""


@dataclass(frozen=True)
class ExtractedDocument:
    """The text found in an uploaded file, its type and page count."""
    text: str
    kind: str  # "pdf" or "docx"
    pages: int | None


def _tidy(text: str) -> str:
    text = text.replace("\x00", "")
    text = "\n".join(_SPACES.sub(" ", line).strip() for line in text.splitlines())
    return _BLANK_LINES.sub("\n\n", text).strip()


def _extract_pdf(data: bytes) -> ExtractedDocument:
    from pypdf import PdfReader

    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted and not reader.decrypt(""):
            raise UnreadableDocumentError("This PDF is password-protected. Remove the password and upload it again.")
        n_pages = len(reader.pages)
        if n_pages > MAX_PDF_PAGES:
            raise UnreadableDocumentError(f"This PDF has {n_pages} pages; the limit is {MAX_PDF_PAGES}. Upload an excerpt.")
        text = _tidy("\n\n".join((page.extract_text() or "") for page in reader.pages))
    except UnreadableDocumentError:
        raise
    except Exception as exc:  # noqa: BLE001 - parsers of untrusted input raise many types; all mean "cannot read this file"
        raise UnreadableDocumentError("This PDF could not be read. It may be damaged.") from exc

    if not text:
        raise UnreadableDocumentError(
            "No selectable text was found in this PDF. It looks like a scanned document made of images, which this tool cannot read."
        )
    return ExtractedDocument(text, "pdf", n_pages)


def _check_docx_archive(data: bytes) -> None:
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            entries = archive.infolist()
            if len(entries) > MAX_DOCX_ENTRIES:
                raise UnreadableDocumentError("This Word file contains too many parts to read safely.")
            if sum(e.file_size for e in entries) > MAX_DOCX_TOTAL_BYTES or any(e.file_size > MAX_DOCX_PART_BYTES for e in entries):
                raise UnreadableDocumentError("This Word file expands to a size that is too large to read safely.")
    except zipfile.BadZipFile as exc:
        raise UnreadableDocumentError("This Word file could not be read. It may be damaged.") from exc


def _extract_docx(data: bytes) -> ExtractedDocument:
    _check_docx_archive(data)  # before anything is parsed
    from docx import Document
    from docx.table import Table

    try:
        document = Document(io.BytesIO(data))
        lines: list[str] = []
        for block in document.iter_inner_content():  # paragraphs and tables, in reading order
            if isinstance(block, Table):
                for row in block.rows:
                    cells: list[str] = []
                    for cell in row.cells:
                        if cell.text.strip() and (not cells or cells[-1] != cell.text.strip()):  # merged cells repeat
                            cells.append(cell.text.strip())
                    if cells:
                        lines.append(" ".join(cells))
            else:
                lines.append(block.text)
        text = _tidy("\n".join(lines))
    except Exception as exc:  # noqa: BLE001 - see _extract_pdf
        raise UnreadableDocumentError("This Word file could not be read. It may be damaged.") from exc

    if not text:
        raise UnreadableDocumentError("No text was found in this Word file.")
    return ExtractedDocument(text, "docx", None)


def _is_pdf(data: bytes) -> bool:
    return data.startswith(_PDF_MAGIC)


def _is_old_doc(data: bytes) -> bool:
    return data.startswith(_OLE_MAGIC)


def _is_docx(data: bytes) -> bool:
    if not data.startswith(_ZIP_MAGIC):
        return False
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            return "word/document.xml" in archive.namelist()
    except zipfile.BadZipFile:
        return False


def _reject_old_doc(data: bytes) -> ExtractedDocument:
    raise UnsupportedFileError("Old-style .doc files are not supported. In Word, choose Save As and pick .docx, then upload that.")


# (is this my format?, read it), checked in order; the first match wins.
READERS: tuple[tuple[Callable[[bytes], bool], Callable[[bytes], ExtractedDocument]], ...] = (
    (_is_pdf, _extract_pdf),
    (_is_old_doc, _reject_old_doc),
    (_is_docx, _extract_docx),
)


def extract_document(data: bytes) -> ExtractedDocument:
    """Return the text of a PDF or .docx given its raw bytes.

    Raises:
        UnsupportedFileError: the bytes are neither a PDF nor a .docx.
        UnreadableDocumentError: the document cannot be read (damaged, password-protected, scanned, or over a limit).
    """
    for matches, read in READERS:
        if matches(data):
            return read(data)
    raise UnsupportedFileError("Only PDF and Word (.docx) files are supported.")
