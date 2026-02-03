from llama_index.core import VectorStoreIndex
from rag.indexes import load_index


def get_retriever(top_k: int = 5):
    """
    Create a retriever from the vector index.
    """
    index: VectorStoreIndex = load_index()
    retriever = index.as_retriever(
        similarity_top_k=top_k
    )
    return retriever


# Later we can add: metadata filters, hybrid search ***
