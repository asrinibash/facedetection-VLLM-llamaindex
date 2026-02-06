import numpy as np
from identity.vector_store import FaceVectorStore
from loguru import logger


class IdentityMatcher:
    def __init__(self, vector_store: FaceVectorStore, threshold: float = 0.3):
        """
        Identity matcher using similarity threshold.

        Args:
            vector_store (FaceVectorStore): FAISS vector store
            threshold (float): Distance threshold (lower = stricter matching)
                              Recommended for FaceNet:
                              - 0.5-0.6: Balanced (recommended)
                              - 0.7+: Lenient (may cause false positives)
        """
        self.vector_store = vector_store
        self.threshold = threshold

    def identify(self, embedding: np.ndarray):
        """
        Identify a person based on face embedding.

        Args:
            embedding (np.ndarray): 512-D face embedding

        Returns:
            dict: identity result
        """
        # Check if vector store has any embeddings
        if self.vector_store.index.ntotal == 0:
            logger.warning("Vector store is empty - no enrolled users")
            return {
                "status": "UNKNOWN",
                "user_id": None,
                "distance": -1.0,  # Use -1 to indicate no comparison was made
                "message": "No enrolled users in database"
            }
        
        try:
            distances, user_ids = self.vector_store.search(embedding, top_k=1)
            
            # Check if search returned results
            if len(distances) == 0 or len(user_ids) == 0:
                logger.warning("Search returned no results")
                return {
                    "status": "UNKNOWN",
                    "user_id": None,
                    "distance": -1.0,
                }
            
            distance = distances[0]
            user_id = user_ids[0]

            if user_id is None or distance > self.threshold:
                return {
                    "status": "UNKNOWN",
                    "user_id": None,
                    "distance": float(distance),
                }

            return {
                "status": "KNOWN",
                "user_id": user_id,
                "distance": float(distance),
            }
            
        except Exception as e:
            logger.error(f"Identity matching error: {e}")
            return {
                "status": "ERROR",
                "user_id": None,
                "distance": -1.0,
                "error": str(e)
            }
