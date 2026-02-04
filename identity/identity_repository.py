from identity.vector_store import FaceVectorStore
from identity.identity_matcher import IdentityMatcher
from pathlib import Path
from loguru import logger


class IdentityRepository:
    """
    High-level access layer for identity management.
    """

    def __init__(self, vector_store_path: str = "data/face_embeddings/face_vectors"):
        """
        Initialize identity repository.
        
        Args:
            vector_store_path: Path to saved vector store (without extension)
        """
        self.vector_store = FaceVectorStore()
        self.vector_store_path = vector_store_path
        
        # Try to load existing embeddings
        try:
            if Path(f"{vector_store_path}.index").exists():
                self.vector_store.load(vector_store_path)
                num_users = self.vector_store.index.ntotal
                logger.success(f"✅ Loaded {num_users} enrolled user(s) from {vector_store_path}")
            else:
                logger.info("No existing face embeddings found - starting fresh")
        except Exception as e:
            logger.warning(f"Could not load existing embeddings: {e}")
        
        self.matcher = IdentityMatcher(self.vector_store)

    def identify(self, embedding):
        """
        Identify user from face embedding.
        """
        return self.matcher.match(embedding)

    def enroll(self, user_id, embedding):
        """
        Store a new user's face embedding.
        """
        self.vector_store.add(user_id, embedding)
