import numpy as np
from identity.vector_store import FaceVectorStore


class IdentityMatcher:
    def __init__(self, vector_store: FaceVectorStore, threshold: float = 1.0):
        """
        Identity matcher using similarity threshold.

        Args:
            vector_store (FaceVectorStore): FAISS vector store
            threshold (float): Distance threshold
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
        distances, user_ids = self.vector_store.search(embedding, top_k=1)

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
