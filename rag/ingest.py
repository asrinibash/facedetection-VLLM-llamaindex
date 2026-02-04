"""
Document ingestion module for loading documents from the filesystem.
Handles document loading with proper error handling and validation.
"""

from pathlib import Path
from typing import List

from llama_index.core import SimpleDirectoryReader
from llama_index.core.schema import Document
from loguru import logger

from config.config import settings


class DocumentLoadError(Exception):
    """Raised when document loading fails."""
    pass


def load_documents() -> List[Document]:
    """
    Load all documents from the configured documents directory.
    
    Returns:
        List of loaded documents
        
    Raises:
        DocumentLoadError: If documents directory doesn't exist or no documents found
    """
    docs_path = settings.documents_path
    
    # Validate directory exists
    if not docs_path.exists():
        error_msg = (
            f"Documents directory not found: {docs_path}\n"
            f"Please create the directory and add documents to it."
        )
        logger.error(error_msg)
        raise DocumentLoadError(error_msg)
    
    if not docs_path.is_dir():
        error_msg = f"Documents path is not a directory: {docs_path}"
        logger.error(error_msg)
        raise DocumentLoadError(error_msg)
    
    # Check if directory has any files
    files = list(docs_path.glob("**/*"))
    files = [f for f in files if f.is_file()]
    
    if not files:
        error_msg = (
            f"No documents found in: {docs_path}\n"
            f"Please add documents (txt, pdf, md, etc.) to this directory."
        )
        logger.warning(error_msg)
        raise DocumentLoadError(error_msg)
    
    logger.info(f"Found {len(files)} file(s) in {docs_path}")
    
    # Load documents
    try:
        reader = SimpleDirectoryReader(
            input_dir=str(docs_path),
            recursive=True,
            required_exts=None,  # Load all supported file types
        )
        documents = reader.load_data()
        
        if not documents:
            error_msg = f"No documents could be loaded from {docs_path}"
            logger.error(error_msg)
            raise DocumentLoadError(error_msg)
        
        logger.success(f"✅ Loaded {len(documents)} document(s) successfully")
        
        # Log document details
        for i, doc in enumerate(documents[:5]):  # Show first 5
            logger.debug(f"  Document {i+1}: {len(doc.text)} chars")
        
        if len(documents) > 5:
            logger.debug(f"  ... and {len(documents) - 5} more documents")
        
        return documents
        
    except Exception as e:
        error_msg = f"Failed to load documents from {docs_path}: {str(e)}"
        logger.error(error_msg)
        raise DocumentLoadError(error_msg) from e


if __name__ == "__main__":
    try:
        docs = load_documents()
        print(f"✅ Successfully loaded {len(docs)} documents")
        print(f"   Total characters: {sum(len(doc.text) for doc in docs):,}")
    except DocumentLoadError as e:
        print(f"❌ Error: {e}")
        exit(1)

