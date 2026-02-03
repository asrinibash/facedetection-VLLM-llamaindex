from identity.vector_store import FaceVectorStore
from identity.identity_matcher import IdentityMatcher


class IdentityRepository:
    """
    High-level identity access layer.
    Coordinates vector storage and matching.
    """

    def __init__(self, db_path="data/users.db"):
        self.vector_store = FaceVectorStore()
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
