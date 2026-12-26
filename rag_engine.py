from pathlib import Path

from docx import Document
from pypdf import PdfReader


# Reads a PDF and returns (page number, text) for each page that has text.
def read_pdf(path):
    pages = []
    for number, page in enumerate(PdfReader(path).pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            pages.append((number, text))
    return pages


# Reads a Word file's paragraphs and table rows as one block of text.
def read_docx(path):
    document = Document(path)
    lines = [paragraph.text for paragraph in document.paragraphs]
    for table in document.tables:
        for row in table.rows:
            lines.append(" | ".join(cell.text for cell in row.cells))
    text = "\n".join(lines).strip()
    return [(None, text)] if text else []


# Reads a plain text file as one block of text.
def read_txt(path):
    text = Path(path).read_text(encoding="utf-8-sig", errors="replace").strip()
    return [(None, text)] if text else []


# Picks the right reader and labels every piece of text with its source.
def load_document(path):
    readers = {".pdf": read_pdf, ".docx": read_docx, ".txt": read_txt}
    suffix = Path(path).suffix.lower()
    if suffix not in readers:
        raise ValueError(f"Unsupported file type: {suffix}")
    name = Path(path).name
    return [
        {"source": name, "page": page, "text": text}
        for page, text in readers[suffix](path)
    ]