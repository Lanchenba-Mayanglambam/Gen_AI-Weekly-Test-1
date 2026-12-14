"""
loader.py
---------
Responsible for locating and reading the assigned PDF file inside the data/ folder.
Extracts text page by page while preserving original 1-based PDF page numbers
and skipping empty pages safely.
"""

from pathlib import Path
from pypdf import PdfReader

DEFAULT_DATA_DIR = Path("data")


def find_pdf_file(data_dir: str | Path = DEFAULT_DATA_DIR) -> Path:
    """Locate the single PDF file stored in the data/ directory."""
    folder = Path(data_dir)

    if not folder.exists() or not folder.is_dir():
        raise FileNotFoundError(f"Data directory not found: {folder.resolve()}")

    # Find all PDF files inside data/ (case-insensitive extension check)
    pdf_files = sorted(
        path for path in folder.iterdir()
        if path.is_file() and path.suffix.lower() == ".pdf"
    )

    if not pdf_files:
        raise FileNotFoundError(
            f"No PDF file found inside '{folder}'. "
            "Please place your assigned PDF inside the data/ directory."
        )

    if len(pdf_files) > 1:
        print(
            f"[Loader] Multiple PDFs found in '{folder}'. "
            f"Using the first file: {pdf_files[0].name}"
        )

    return pdf_files[0]


def get_pdf_info(pdf_path: str | Path | None = None) -> dict:
    """Return basic metadata (filename, path, and total page count) for the PDF."""
    target_pdf = Path(pdf_path) if pdf_path else find_pdf_file()

    try:
        reader = PdfReader(str(target_pdf))
    except Exception as error:
        raise RuntimeError(f"Failed to open PDF '{target_pdf}': {error}") from error

    return {
        "filename": target_pdf.name,
        "path": str(target_pdf),
        "total_pages": len(reader.pages),
    }


def load_pdf(pdf_path: str | Path | None = None) -> list[dict]:
    """
    Extract text from every non-empty page of the PDF.

    Returns a list of dictionaries, each containing:
    - page_number: original 1-based page number
    - text: extracted text for that page
    - metadata: source filename, page_number, page_label, and total_pages
    """
    target_pdf = Path(pdf_path) if pdf_path else find_pdf_file()

    try:
        reader = PdfReader(str(target_pdf))
    except Exception as error:
        raise RuntimeError(f"Could not read PDF file '{target_pdf}': {error}") from error

    total_pages = len(reader.pages)
    if total_pages == 0:
        raise ValueError(f"The PDF '{target_pdf.name}' contains 0 pages.")

    extracted_pages = []
    empty_page_numbers = []

    for index, page in enumerate(reader.pages):
        # Preserve original 1-based page numbering from the PDF
        page_number = index + 1

        try:
            page_text = page.extract_text() or ""
        except Exception as error:
            print(f"[Loader] Warning: Could not extract text from Page {page_number}: {error}")
            continue

        # Handle empty or whitespace-only pages cleanly
        if not page_text.strip():
            empty_page_numbers.append(page_number)
            continue

        extracted_pages.append(
            {
                "page_number": page_number,
                "text": page_text,
                "metadata": {
                    "source": target_pdf.name,
                    "page_number": page_number,
                    "page_label": f"Page {page_number}",
                    "total_pages": total_pages,
                },
            }
        )

    if empty_page_numbers:
        print(f"[Loader] Skipped empty pages: {empty_page_numbers}")

    return extracted_pages
