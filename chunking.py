"""
chunking.py
-----------
Splits cleaned PDF pages into overlapping text chunks using LangChain's
RecursiveCharacterTextSplitter while keeping page numbers and unique chunk IDs.
"""

from langchain_text_splitters import RecursiveCharacterTextSplitter

DEFAULT_CHUNK_SIZE = 900
DEFAULT_CHUNK_OVERLAP = 120


def chunk_pages(
    pages: list[dict],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[dict]:
    """
    Split each cleaned page into overlapping chunks and attach metadata.

    Each returned chunk dictionary contains:
    - id: unique identifier (e.g., 'page_5_chunk_1')
    - text: chunk text content
    - metadata: source filename, page_number, page_label, chunk_id, chunk_index
    """
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    all_chunks = []

    for page in pages:
        page_number = page["page_number"]
        page_metadata = page["metadata"]
        splits = text_splitter.split_text(page["text"])

        for chunk_index, chunk_text in enumerate(splits, start=1):
            chunk_text = chunk_text.strip()
            if not chunk_text:
                continue

            # Create a clear, unique chunk ID linked to its original page number
            chunk_id = f"page_{page_number}_chunk_{chunk_index}"

            chunk_metadata = {
                "source": page_metadata["source"],
                "page_number": page_number,
                "page_label": page_metadata["page_label"],
                "chunk_id": chunk_id,
                "chunk_index": chunk_index,
            }

            all_chunks.append(
                {
                    "id": chunk_id,
                    "text": chunk_text,
                    "metadata": chunk_metadata,
                }
            )

    return all_chunks
