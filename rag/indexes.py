from pathlib import Path

from llama_index.core import VectorStoreIndex, StorageContext
from llama_index.core.node_parser import SentenceSplitter

from rag.ingest import load_documents

INDEX_PATH = Path("data/document_index")


def build_index() -> VectorStoreIndex:
    """
    Build and persist vector index from documents.
    """
    documents = load_documents()

    if not documents:
        raise RuntimeError("No documents found to build the index.")

    splitter = SentenceSplitter(
        chunk_size=512,
        chunk_overlap=50,
    )

    index = VectorStoreIndex.from_documents(
        documents,
        transformations=[splitter],
    )

    INDEX_PATH.mkdir(parents=True, exist_ok=True)
    index.storage_context.persist(persist_dir=str(INDEX_PATH))

    print(f"Index built and persisted to: {INDEX_PATH}")
    return index


def load_index() -> VectorStoreIndex:
    """
    Load index if it exists, otherwise build and persist it.
    """
    if not INDEX_PATH.exists():
        print("Index not found. Building a new one...")
        return build_index()

    storage_context = StorageContext.from_defaults(
        persist_dir=str(INDEX_PATH)
    )

    print(f"Loading index from: {INDEX_PATH}")
    return VectorStoreIndex.from_storage_context(storage_context)


if __name__ == "__main__":
    load_index()
    print("Index ready")
