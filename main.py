"""
main.py
-------
Simple terminal interface for the PDF-based RAG system.
Initializes or reloads the persistent ChromaDB vector store and allows
the user to ask multiple questions interactively.
"""

from rag import answer, initialize_knowledge_base


def print_banner() -> None:
    """Display the application header."""
    print("\n========================================")
    print("          PDF BASED RAG SYSTEM")
    print("========================================\n")


def main() -> None:
    """Run the interactive question-answering terminal loop."""
    print_banner()

    # Prepare or reload the persistent ChromaDB vector database at startup
    try:
        was_rebuilt = initialize_knowledge_base()
        if was_rebuilt:
            print("Knowledge base built and saved to chroma_db/.\n")
        else:
            print("Loaded existing embeddings from chroma_db/ (no rebuild needed).\n")
    except Exception as error:
        print(f"Startup Error: {error}")
        return

    while True:
        try:
            question = input("Enter your question: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting RAG system. Goodbye!")
            break

        if not question:
            print("Please enter a valid question.\n")
            continue

        try:
            result = answer(question)
            print("\nAnswer:")
            print(result["answer"])

            if result["sources"]:
                print(f"\nSources: {', '.join(result['sources'])}")
            else:
                print("\nSources: None")

        except ValueError as error:
            print(f"\nConfiguration Error: {error}")
        except Exception as error:
            print(f"\nAPI/System Error: {error}")

        print()
        try:
            again = input("Ask another question? (yes/no): ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting RAG system. Goodbye!")
            break

        if again not in ("yes", "y"):
            print("Goodbye!")
            break
        print()


if __name__ == "__main__":
    main()
