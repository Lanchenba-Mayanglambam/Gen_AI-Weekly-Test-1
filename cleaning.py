"""
cleaning.py
-----------
Cleans extracted PDF text by removing extra whitespace, blank lines, and
formatting artifacts while keeping headings, numbers, dates, and content intact.
"""

import re


def clean_text(text: str) -> str:
    """Clean raw text from a PDF page without deleting meaningful information."""
    if not text:
        return ""

    # Normalize Windows/old-Mac line endings to standard '\n'
    cleaned = text.replace("\r\n", "\n").replace("\r", "\n")

    # Replace non-breaking spaces and invisible zero-width characters
    cleaned = cleaned.replace("\xa0", " ").replace("\u200b", "").replace("\ufeff", "")

    # Remove non-printable control characters while keeping newlines and tabs
    cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", cleaned)

    # Collapse multiple spaces or tabs on each line into a single space
    cleaned_lines = []
    for line in cleaned.split("\n"):
        normalized_line = re.sub(r"[ \t]+", " ", line).strip()
        cleaned_lines.append(normalized_line)

    cleaned = "\n".join(cleaned_lines)

    # Reduce 3 or more consecutive newlines down to 2 newlines (paragraph break)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)

    return cleaned.strip()


def clean_pages(pages: list[dict]) -> list[dict]:
    """Clean text across all loaded PDF pages while preserving metadata."""
    cleaned_pages = []

    for page in pages:
        cleaned_page_text = clean_text(page.get("text", ""))

        # Skip any page that has no meaningful text left after cleaning
        if not cleaned_page_text:
            continue

        cleaned_pages.append(
            {
                "page_number": page["page_number"],
                "text": cleaned_page_text,
                "metadata": dict(page["metadata"]),
            }
        )

    return cleaned_pages
