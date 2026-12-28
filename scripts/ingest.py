import argparse
from pathlib import Path

from rag.ingestion.chunking import TextChunker
from rag.ingestion.loaders import read_document
from rag.vectorstore.chroma import ChromaVectorStore


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract, chunk, and index one or more documents."
    )
    parser.add_argument(
        "documents",
        nargs="*",
        type=Path,
        default=[Path("data/raw/cs229-notes1.pdf")],
        help="PDF, DOCX, or TXT files to index (default: CS229 notes 1)",
    )
    parser.add_argument(
        "--persist-directory",
        default="data/chroma",
        help="ChromaDB persistence directory",
    )
    parser.add_argument(
        "--collection-name",
        default="documents",
        help="ChromaDB collection name",
    )
    parser.add_argument("--chunk-size", type=int, default=500)
    parser.add_argument("--chunk-overlap", type=int, default=50)
    args = parser.parse_args()

    chunker = TextChunker(
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
    )

    vector_store = ChromaVectorStore(
        persist_directory=args.persist_directory,
        collection_name=args.collection_name,
    )

    for file_path in args.documents:
        text = read_document(file_path)
        chunks = chunker.split(text)
        ids = [f"{file_path.name}-chunk-{index}" for index in range(len(chunks))]
        metadatas = [
            {"source": file_path.name, "chunk": index} for index in range(len(chunks))
        ]

        vector_store.upsert_documents(
            ids=ids,
            documents=chunks,
            metadatas=metadatas,
        )
        print(f"Indexed {len(chunks)} chunks from {file_path.name}")

    print(f"Collection now contains {vector_store.count()} chunks")


if __name__ == "__main__":
    main()
