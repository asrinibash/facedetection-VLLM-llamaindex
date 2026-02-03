# rag/ingest.py

from pathlib import Path
from llama_index.core import SimpleDirectoryReader

DOCS_PATH = Path("data/documents")


def load_documents():
    """
    Load all documents from data/documents directory.
    """
    reader = SimpleDirectoryReader(str(DOCS_PATH))
    documents = reader.load_data()
    return documents


if __name__ == "__main__":
    docs = load_documents()
    print(f"Loaded {len(docs)} documents")
