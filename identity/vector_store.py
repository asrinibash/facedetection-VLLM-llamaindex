import faiss
import numpy as np
import pickle
from typing import List


class FaceVectorStore:
    def __init__(self, dim: int = 512):
        """
        FAISS vector store for face embeddings.

        Args:
            dim (int): Dimension of face embedding (default 512)
        """
        self.dim = dim

        # L2 (Euclidean) distance index
        self.index = faiss.IndexFlatL2(dim)

        # Mapping from FAISS index -> user_id
        self.id_map: List[str] = []

    def add_embedding(self, user_id: str, embedding: np.ndarray):
        """
        Add a new face embedding.

        Args:
            user_id (str): Unique user identifier
            embedding (np.ndarray): 512-D face embedding
        """
        embedding = np.asarray(embedding).astype("float32").reshape(1, -1)
        self.index.add(embedding)
        self.id_map.append(user_id)

    def search(self, embedding: np.ndarray, top_k: int = 1):
        """
        Search nearest face embeddings.

        Args:
            embedding (np.ndarray): Query embedding
            top_k (int): Number of nearest neighbors

        Returns:
            distances, user_ids
        """
        embedding = np.asarray(embedding).astype("float32").reshape(1, -1)
        distances, indices = self.index.search(embedding, top_k)

        results = []
        for idx in indices[0]:
            if idx < len(self.id_map):
                results.append(self.id_map[idx])
            else:
                results.append(None)

        return distances[0], results

    def save(self, path: str):
        """
        Save FAISS index and ID mapping.
        """
        faiss.write_index(self.index, f"{path}.index")
        with open(f"{path}.ids", "wb") as f:
            pickle.dump(self.id_map, f)

    def load(self, path: str):
        """
        Load FAISS index and ID mapping.
        """
        self.index = faiss.read_index(f"{path}.index")
        with open(f"{path}.ids", "rb") as f:
            self.id_map = pickle.load(f)
