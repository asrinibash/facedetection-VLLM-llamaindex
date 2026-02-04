"""
Retriever module for fetching relevant documents from the vector index.
"""

from typing import Optional

from llama_index.core import VectorStoreIndex
from llama_index.core.retrievers import VectorIndexRetriever
from loguru import logger

from config.config import settings
from rag.indexes import load_index, IndexError


class RetrieverError(Exception):
    """Raised when retriever operations fail."""
    pass


def get_retriever(top_k: Optional[int] = None) -> VectorIndexRetriever:
    """
    Create a retriever from the vector index.
    
    Args:
        top_k: Number of top results to retrieve (uses config default if not specified)
        
    Returns:
        Configured retriever
        
    Raises:
        RetrieverError: If retriever creation fails
    """
    if top_k is None:
        top_k = settings.retrieval_top_k
    
    if top_k < 1:
        raise RetrieverError(f"top_k must be >= 1, got {top_k}")
    
    try:
        logger.info(f"Creating retriever with top_k={top_k}")
        
        # Load index
        index: VectorStoreIndex = load_index()
        
        # Create retriever
        retriever = index.as_retriever(
            similarity_top_k=top_k
        )
        
        logger.success("✅ Retriever created successfully")
        
        return retriever
        
    except IndexError as e:
        error_msg = f"Failed to load index for retriever: {e}"
        logger.error(error_msg)
        raise RetrieverError(error_msg) from e
    except Exception as e:
        error_msg = f"Failed to create retriever: {str(e)}"
        logger.error(error_msg)
        raise RetrieverError(error_msg) from e


if __name__ == "__main__":
    try:
        retriever = get_retriever()
        print("✅ Retriever created successfully")
        print(f"   Top K: {settings.retrieval_top_k}")
    except RetrieverError as e:
        print(f"❌ Error: {e}")
        exit(1)


# Future enhancements:
# - Add metadata filters for document filtering
# - Implement hybrid search (vector + keyword)
# - Add reranking for improved relevance

