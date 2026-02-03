from pathlib import Path
from identity.vector_store import FaceVectorStore

STORE_PATH = Path("data/face_embeddings/face_index")


class IdentityRepository:
    def __init__(self):
        self.store = FaceVectorStore()
        self.store_path = STORE_PATH

        if self._exists():
            self.store.load(str(self.store_path))

    def _exists(self):
        return (
            self.store_path.with_suffix(".index").exists()
            and self.store_path.with_suffix(".ids").exists()
        )

    def add_identity(self, user_id, embedding):
        self.store.add_embedding(user_id, embedding)
        self.store.save(str(self.store_path))

    def search_identity(self, embedding):
        return self.store.search(embedding)
