from pathlib import Path

from src.search import RAGSearch


def main():
    # app.py -> modular_app -> part1_foundations -> 01_rag (holds data/ and vector_store/)
    base_dir = Path(__file__).resolve().parents[2]

    # Set rebuild_index=True whenever you add/edit files inside RAG/data/
    rag = RAGSearch(
        data_dir=base_dir / "data",
        persist_dir=base_dir / "vector_store" / "faiss_index",
        rebuild_index=True,
    )

    print("\n" + "=" * 55)
    print("RAG Assistant Ready! Type your question (or 'exit' to quit).")
    print("=" * 55)

    while True:
        query = input("\nYou: ").strip()
        if not query:
            continue
        if query.lower() in {"exit", "quit", "q"}:
            print("Goodbye!")
            break

        result = rag.search_and_summarize(query, top_k=3)

        print("\nAssistant:", result["answer"])
        print("Sources:")
        for s in result["sources"]:
            print(f"  - {s['source']} (L2 distance: {s['l2_distance']})")


if __name__ == "__main__":
    main()