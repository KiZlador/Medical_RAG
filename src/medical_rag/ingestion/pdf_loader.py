from __future__ import annotations

import pdfplumber
import structlog
from pathlib import Path
from typing import List

from llama_index.core import Document

logger = structlog.get_logger(__name__)


def _table_to_markdown(table: list) -> str:
    if not table or not table[0]:
        return ""
    header = "| " + " | ".join(str(cell or "").strip() for cell in table[0]) + " |"
    separator = "| " + " | ".join("---" for _ in table[0]) + " |"
    rows = []
    for row in table[1:]:
        rows.append("| " + " | ".join(str(cell or "").strip() for cell in row) + " |")
    return f"\n\n[ТАБЛИЦА]:\n{header}\n{separator}\n" + "\n".join(rows) + "\n"


def load_pdf(file_path: str | Path) -> List[Document]:
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF file not found: {path}")

    documents: List[Document] = []
    logger.info("Loading PDF with table extraction", file_path=str(path))

    with pdfplumber.open(path) as pdf:
        for page_num, page in enumerate(pdf.pages, start=1):
            page_text = page.extract_text() or ""
            tables = page.extract_tables()
            if tables:
                logger.info(f"Found {len(tables)} table(s) on page {page_num}")
                for table in tables:
                    page_text += _table_to_markdown(table)
            if page_text.strip():
                doc = Document(
                    text=page_text.strip(),
                    metadata={
                        "source": path.name,
                        "page_number": page_num,
                        "file_path": str(path.absolute())
                    }
                )
                documents.append(doc)

    logger.info("PDF loaded successfully", num_pages=len(documents))
    return documents