"""
vectorstore.py
--------------
Manages the persistent ChromaDB vector database inside chroma_db/.
Automatically detects if the source PDF has changed (using a SHA-256 file hash)
so existing embeddings are reused when the PDF is unchanged.
"""

import hashlib
from pathlib import Path
import chromadb

from loader import find_pdf_file, load_pdf
from cleaning import clean_pages
from chunking import chunk_pages
from embeddings import generate_embeddings

CHROMA_DIR = Path("chroma_db")
COLLECTION_NAME = "pdf_rag_collection"


def calculate_file_hash(file_path: str | Path) -> str:
    """Compute SHA-256 hash of a file to detect content changes."""
    sha256 = hashlib.sha256()
    with open(file_path, "rb") as file:
        while chunk := file.read(65536):
            sha256.update(chunk)
    return sha256.hexdigest()


def get_or_build_vectorstore(
    persist_dir: str | Path = CHROMA_DIR,
    force_rebuild: bool = False,
) -> tuple[chromadb.Collection, bool]:
    """
    Load the existing ChromaDB collection if valid, or build it from the PDF.

    Returns:
    - collection: the ChromaDB collection ready for similarity search
    - was_rebuilt: True if embeddings were freshly generated, False if reused
    """
    pdf_path = find_pdf_file()
    current_hash = calculate_file_hash(pdf_path)

    persist_path = Path(persist_dir)
    persist_path.mkdir(parents=True, exist_ok=True)

    client = chromadb.PersistentClient(path=str(persist_path))
    existing_names = [col.name for col in client.list_collections()]

    if COLLECTION_NAME in existing_names and not force_rebuild:
        collection = client.get_collection(name=COLLECTION_NAME)
        saved_metadata = collection.metadata or {}

        # Reuse stored embeddings if the PDF filename and SHA-256 hash match
        if (
            saved_metadata.get("pdf_hash") == current_hash
            and saved_metadata.get("pdf_name") == pdf_path.name
            and collection.count() > 0
        ):
            return collection, False

        print("[VectorStore] Source PDF changed or database empty. Rebuilding ChromaDB...")
        client.delete_collection(name=COLLECTION_NAME)
    elif COLLECTION_NAME in existing_names and force_rebuild:
        print("[VectorStore] Force rebuild requested. Recreating ChromaDB...")
        client.delete_collection(name=COLLECTION_NAME)

    # Run the ingestion pipeline: load -> clean -> chunk -> embed
    print(f"[VectorStore] Ingesting PDF: {pdf_path.name}")
    pages = load_pdf(pdf_path)
    cleaned_pages = clean_pages(pages)
    chunks = chunk_pages(cleaned_pages)

    if not chunks:
        raise ValueError("No text chunks were produced from the PDF.")

    print(f"[VectorStore] Extracted {len(pages)} non-empty pages into {len(chunks)} chunks.")
    print("[VectorStore] Generating local embeddings...")

    texts = [chunk["text"] for chunk in chunks]
    ids = [chunk["id"] for chunk in chunks]
    metadatas = [chunk["metadata"] for chunk in chunks]
    embeddings = generate_embeddings(texts)

    # Store collection using cosine distance and attach PDF hash metadata
    collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata={
            "hnsw:space": "cosine",
            "pdf_name": pdf_path.name,
            "pdf_hash": current_hash,
            "chunk_count": len(chunks),
        },
    )

    # Insert records in small batches so memory stays low
    batch_size = 100
    for start in range(0, len(chunks), batch_size):
        end = start + batch_size
        collection.add(
            ids=ids[start:end],
            documents=texts[start:end],
            embeddings=embeddings[start:end],
            metadatas=metadatas[start:end],
        )

    print(f"[VectorStore] Saved {collection.count()} chunks to '{persist_path}/'.")
    return collection, True


def query_vectorstore(
    collection: chromadb.Collection,
    query_embedding: list[float],
    top_k: int = 5,
) -> list[dict]:
    """Search ChromaDB for the top_k most similar text chunks."""
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )

    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]

    matches = []
    for document, metadata, distance in zip(documents, metadatas, distances):
        # For cosine space in ChromaDB: distance = 1 - cosine_similarity
        similarity = round(1.0 - float(distance), 4)
        matches.append(
            {
                "chunk_id": metadata.get("chunk_id", ""),
                "page_number": metadata.get("page_number"),
                "page_label": metadata.get("page_label", ""),
                "text": document,
                "distance": round(float(distance), 4),
                "similarity": similarity,
            }
        )

    return matches
