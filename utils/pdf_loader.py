import logging
from io import BytesIO
from pathlib import Path
from typing import Union, BinaryIO
from pypdf import PdfReader
from pypdf.errors import PdfReadError

logger = logging.getLogger(__name__)


def extract_text_from_pdf(pdf_file: Union[str, Path, BytesIO, BinaryIO]) -> str:
    """Extract text content from a PDF file.

    Optimized string accumulation using list joining instead of quadratic string
    concatenation. Handles invalid/corrupted PDFs, missing pages, and empty text gracefully.

    Args:
        pdf_file: File path (str/Path) or file-like binary stream (BytesIO/UploadedFile).

    Returns:
        str: Extracted text from all readable pages.

    Raises:
        ValueError: If pdf_file is invalid or cannot be read as a PDF.
    """
    if pdf_file is None:
        raise ValueError("Invalid PDF file: input is None")

    try:
        pdf_reader = PdfReader(pdf_file)
    except (PdfReadError, Exception) as e:
        logger.error(f"Failed to read PDF file: {e}")
        raise ValueError(f"Could not read PDF file: {e}") from e

    if not pdf_reader.pages:
        logger.warning("PDF file contains 0 pages.")
        return ""

    pages_text = []
    for i, page in enumerate(pdf_reader.pages):
        try:
            page_text = page.extract_text()
            if page_text and page_text.strip():
                pages_text.append(page_text)
        except Exception as e:
            logger.warning(f"Failed to extract text from page {i + 1}: {e}")
            continue

    return "\n\n".join(pages_text)
