"""
embeddings.py
-------------
Generates dense vector embeddings locally using Sentence Transformers
('sentence-transformers/all-MiniLM-L6-v2').
No Gemini API calls or quota are used for embeddings.
"""

from sentence_transformers import SentenceTransformer

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# Cache the loaded model in memory so it is only loaded once per program run
_cached_model = None


def get_embedding_model() -> SentenceTransformer:
    """Load the local SentenceTransformer model once and reuse it."""
    global _cached_model
    if _cached_model is None:
        print(f"[Embeddings] Loading local model: {EMBEDDING_MODEL_NAME}")
        _cached_model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    return _cached_model


def generate_embeddings(texts: list[str]) -> list[list[float]]:
    """Convert a list of text strings into normalized embedding vectors."""
    if not texts:
        return []

    model = get_embedding_model()

    # Normalize embeddings so cosine distance/similarity comparisons are consistent
    vectors = model.encode(
        texts,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return vectors.tolist()


def generate_query_embedding(question: str) -> list[float]:
    """Generate a local embedding vector for a single user question."""
    return generate_embeddings([question])[0]
