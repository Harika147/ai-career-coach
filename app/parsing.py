"""Extract plain text from uploaded resumes (PDF, DOCX, or TXT)."""

import io

from docx import Document
from pypdf import PdfReader

MAX_CHARS = 40_000  # a resume should never be near this; guards against junk uploads


class UnsupportedFileType(Exception):
    pass


def extract_text(filename: str, data: bytes) -> str:
    name = filename.lower()
    if name.endswith(".pdf"):
        reader = PdfReader(io.BytesIO(data))
        text = "\n".join(page.extract_text() or "" for page in reader.pages)
    elif name.endswith(".docx"):
        doc = Document(io.BytesIO(data))
        parts = [p.text for p in doc.paragraphs]
        for table in doc.tables:
            for row in table.rows:
                parts.append(" | ".join(cell.text for cell in row.cells))
        text = "\n".join(parts)
    elif name.endswith((".txt", ".md")):
        text = data.decode("utf-8", errors="replace")
    else:
        raise UnsupportedFileType(
            "Unsupported file type. Please upload a PDF, DOCX, or TXT resume."
        )

    text = text.strip()
    if not text:
        raise UnsupportedFileType(
            "Could not extract any text from this file. If it's a scanned PDF, "
            "export a text-based version and try again."
        )
    return text[:MAX_CHARS]
