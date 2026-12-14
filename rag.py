"""
rag.py
------
Implements the Retrieval-Augmented Generation (RAG) pipeline:
1. Embeds the user's question locally.
2. Retrieves the top relevant chunks from persistent ChromaDB.
3. Checks relevance before calling Gemini.
4. Sends ONLY retrieved chunks to Gemini for strictly grounded answering.
5. Returns "[not found]" when the PDF does not contain the answer.
"""

import os
from dotenv import load_dotenv
from google import genai

from embeddings import generate_query_embedding
from vectorstore import get_or_build_vectorstore, query_vectorstore

# Load environment variables from .env
load_dotenv()

DEFAULT_GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-4-hydrogen")
TOP_K_CHUNKS = 4
MIN_SIMILARITY_THRESHOLD = 0.25
MAX_CONTEXT_CHARS = 8000

STRICT_SYSTEM_INSTRUCTION = """You are a strictly grounded question-answering assistant.
You must answer the user's question ONLY using the retrieved PDF context provided in the prompt.

Follow these rules without exception:
1. Use ONLY the supplied context excerpts.
2. Do NOT use external knowledge, pretrained knowledge, or web search.
3. Do NOT make assumptions, extrapolate, or fill in missing details.
4. Do NOT invent facts or sources.
5. If the supplied context does not contain enough information to answer the question clearly and accurately, reply with EXACTLY:
[not found]
6. Do NOT add any explanation, punctuation, or extra words when replying with [not found].
7. Otherwise, write a clear answer using ONLY the context, and on the final line write:
SOURCES: Page X, Page Y
listing ONLY the exact page labels from the context that you actually used to answer."""

# Cache the ChromaDB collection during the current session
_cached_collection = None


def initialize_knowledge_base(force_rebuild: bool = False) -> bool:
    """
    Ensure the persistent ChromaDB collection is loaded and ready.
    Returns True if the database was newly built, False if reused from disk.
    """
    global _cached_collection
    collection, was_rebuilt = get_or_build_vectorstore(force_rebuild=force_rebuild)
    _cached_collection = collection
    return was_rebuilt


def get_collection():
    """Return the cached ChromaDB collection, loading it if needed."""
    global _cached_collection
    if _cached_collection is None:
        _cached_collection, _ = get_or_build_vectorstore()
    return _cached_collection


def get_gemini_client() -> genai.Client:
    """Create a Gemini API client using the key from .env."""
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or api_key == "your_api_key_here":
        raise ValueError(
            "GEMINI_API_KEY is missing or still set to the placeholder value in .env. "
            "Please add your valid Gemini API key to .env."
        )
    return genai.Client(api_key=api_key)


def filter_relevant_chunks(chunks: list[dict]) -> list[dict]:
    """
    Keep chunks that meet the minimum similarity threshold and stay within
    the character limit for the LLM prompt.
    """
    relevant = []
    total_chars = 0

    for chunk in chunks:
        if chunk["similarity"] < MIN_SIMILARITY_THRESHOLD:
            continue

        chunk_length = len(chunk["text"])
        if relevant and (total_chars + chunk_length > MAX_CONTEXT_CHARS):
            break

        relevant.append(chunk)
        total_chars += chunk_length

    return relevant


def build_prompt(question: str, relevant_chunks: list[dict]) -> str:
    """Format retrieved chunks with page numbers and the user's question."""
    context_blocks = []
    for chunk in relevant_chunks:
        block = (
            f"[Source: {chunk['page_label']} | {chunk['chunk_id']}]\n"
            f"{chunk['text']}"
        )
        context_blocks.append(block)

    joined_context = "\n\n---\n\n".join(context_blocks)

    return (
        f"Retrieved PDF Context:\n"
        f"{joined_context}\n\n"
        f"Question: {question}\n\n"
        f"Answer strictly from the Retrieved PDF Context above. "
        f"If the answer is not in the context, respond with exactly [not found]."
    )


def extract_unique_sources(chunks: list[dict]) -> list[str]:
    """Return sorted, deduplicated original PDF page labels (e.g., ['Page 5', 'Page 8'])."""
    pages_by_number = {}
    for chunk in chunks:
        page_number = chunk.get("page_number")
        page_label = chunk.get("page_label")
        if page_number is not None and page_label:
            pages_by_number[page_number] = page_label

    return [pages_by_number[num] for num in sorted(pages_by_number)]


def parse_answer_and_sources(
    raw_output: str,
    relevant_chunks: list[dict],
) -> tuple[str, list[str]]:
    """
    Separate the answer text from the trailing 'SOURCES: ...' line and verify
    that every cited page actually came from the retrieved PDF chunks.
    """
    allowed_pages = {chunk["page_label"] for chunk in relevant_chunks}
    lines = raw_output.strip().splitlines()

    if lines and lines[-1].strip().upper().startswith("SOURCES:"):
        sources_line = lines[-1].split(":", 1)[1]
        answer_text = "\n".join(lines[:-1]).strip()

        # Keep only valid page labels that were actually retrieved from ChromaDB
        cited_pages = []
        for item in sources_line.split(","):
            label = item.strip()
            if label in allowed_pages and label not in cited_pages:
                cited_pages.append(label)

        if cited_pages:
            cited_pages.sort(key=lambda label: int(label.replace("Page ", "")))
            return answer_text, cited_pages

        return answer_text, extract_unique_sources(relevant_chunks)

    return raw_output.strip(), extract_unique_sources(relevant_chunks)


def answer(question: str) -> dict:
    """Returns {"answer": <str>, "sources": [<page_or_chunk_id>, ...]}"""
    cleaned_question = (question or "").strip()
    if not cleaned_question:
        return {"answer": "[not found]", "sources": []}

    # Step 1: Load ChromaDB and embed the question locally
    collection = get_collection()
    query_embedding = generate_query_embedding(cleaned_question)

    # Step 2: Retrieve top 3-5 candidate chunks
    retrieved_chunks = query_vectorstore(
        collection=collection,
        query_embedding=query_embedding,
        top_k=TOP_K_CHUNKS,
    )

    # Step 3: Relevance check before calling Gemini
    relevant_chunks = filter_relevant_chunks(retrieved_chunks)
    if not relevant_chunks:
        return {"answer": "[not found]", "sources": []}

    # Step 4: Send only the retrieved context to Gemini
    client = get_gemini_client()
    prompt = build_prompt(cleaned_question, relevant_chunks)
    model_name = os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL

    interaction = client.interactions.create(
        model=model_name,
        system_instruction=STRICT_SYSTEM_INSTRUCTION,
        input=prompt,
        generation_config={"thinking_level": "low"},
        store=False,
    )

    generated_text = (interaction.output_text or "").strip()

    # Step 5: Enforce strict [not found] output contract
    if not generated_text or generated_text.lower() == "[not found]":
        return {"answer": "[not found]", "sources": []}

    final_answer, sources = parse_answer_and_sources(generated_text, relevant_chunks)
    if not final_answer or final_answer.lower() == "[not found]":
        return {"answer": "[not found]", "sources": []}

    return {
        "answer": final_answer,
        "sources": sources,
    }
