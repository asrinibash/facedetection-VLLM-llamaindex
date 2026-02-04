"""
Vector index management module.
Handles building, persisting, and loading vector indexes with proper error handling.
"""

from pathlib import Path
from typing import Optional

from llama_index.core import VectorStoreIndex, StorageContext, Settings
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import Document
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from loguru import logger

from config.config import settings as app_settings
from rag.ingest import load_documents, DocumentLoadError


# Configure embedding model globally
# Using local HuggingFace model to avoid OpenAI dependency
logger.info("Initializing embedding model...")
try:
    Settings.embed_model = HuggingFaceEmbedding(
        model_name="BAAI/bge-small-en-v1.5",  # Fast, efficient local model
        cache_folder=".cache/huggingface"
    )
    logger.success("✅ Embedding model initialized (BAAI/bge-small-en-v1.5)")
except Exception as e:
    logger.warning(f"Failed to load HuggingFace model: {e}")
    logger.info("Falling back to default embedding model...")


class IndexError(Exception):
    """Raised when index operations fail."""
    pass


def build_index() -> VectorStoreIndex:
    """
    Build and persist vector index from documents.
    
    Returns:
        Built vector index
        
    Raises:
        IndexError: If index building fails
    """
    logger.info("Building new vector index...")
    
    try:
        # Load documents
        documents = load_documents()
        
        if not documents:
            raise IndexError("No documents found to build the index")
        
        logger.info(f"Processing {len(documents)} document(s)")
        
        # Create text splitter
        splitter = SentenceSplitter(
            chunk_size=app_settings.chunk_size,
            chunk_overlap=app_settings.chunk_overlap,
        )
        
        logger.debug(
            f"Using chunk_size={app_settings.chunk_size}, "
            f"chunk_overlap={app_settings.chunk_overlap}"
        )
        
        # Build index
        index = VectorStoreIndex.from_documents(
            documents,
            transformations=[splitter],
            show_progress=True,
        )
        
        # Persist index
        index_path = app_settings.index_path
        index_path.mkdir(parents=True, exist_ok=True)
        
        index.storage_context.persist(persist_dir=str(index_path))
        
        logger.success(f"✅ Index built and persisted to: {index_path}")
        
        return index
        
    except DocumentLoadError as e:
        # Re-raise document loading errors
        raise IndexError(f"Failed to load documents: {e}") from e
    except Exception as e:
        error_msg = f"Failed to build index: {str(e)}"
        logger.error(error_msg)
        raise IndexError(error_msg) from e


def load_index() -> VectorStoreIndex:
    """
    Load index if it exists, otherwise build and persist it.
    
    Returns:
        Loaded or newly built vector index
        
    Raises:
        IndexError: If index loading or building fails
    """
    index_path = app_settings.index_path
    
    # Check if index exists
    if not index_path.exists():
        logger.info(f"Index not found at {index_path}. Building new index...")
        return build_index()
    
    # Validate index directory
    if not index_path.is_dir():
        error_msg = f"Index path exists but is not a directory: {index_path}"
        logger.error(error_msg)
        raise IndexError(error_msg)
    
    # Check for required index files
    required_files = ["docstore.json", "index_store.json"]
    missing_files = [f for f in required_files if not (index_path / f).exists()]
    
    if missing_files:
        logger.warning(
            f"Index directory exists but missing files: {missing_files}. "
            f"Rebuilding index..."
        )
        return build_index()
    
    # Load existing index
    try:
        logger.info(f"Loading index from: {index_path}")
        
        storage_context = StorageContext.from_defaults(
            persist_dir=str(index_path)
        )
        
        # Use load_index_from_storage for newer LlamaIndex versions
        from llama_index.core import load_index_from_storage
        index = load_index_from_storage(storage_context)
        
        logger.success(f"✅ Index loaded successfully from {index_path}")
        
        return index
        
    except Exception as e:
        error_msg = (
            f"Failed to load index from {index_path}: {str(e)}\n"
            f"The index may be corrupted. Try rebuilding it."
        )
        logger.error(error_msg)
        raise IndexError(error_msg) from e


def rebuild_index() -> VectorStoreIndex:
    """
    Force rebuild the index, deleting existing one if present.
    
    Returns:
        Newly built vector index
        
    Raises:
        IndexError: If index rebuilding fails
    """
    index_path = app_settings.index_path
    
    if index_path.exists():
        logger.warning(f"Deleting existing index at {index_path}")
        import shutil
        try:
            shutil.rmtree(index_path)
        except Exception as e:
            logger.error(f"Failed to delete existing index: {e}")
            # Continue anyway, build_index will overwrite
    
    return build_index()


if __name__ == "__main__":
    try:
        index = load_index()
        print("✅ Index ready")
        print(f"   Index path: {app_settings.index_path}")
    except IndexError as e:
        print(f"❌ Error: {e}")
        exit(1)

