import cv2
import numpy as np
from fastapi import APIRouter, UploadFile, File, HTTPException

from vision.face_embedding import FaceEmbedder
from identity.identity_repository import IdentityRepository
from identity.identity_matcher import IdentityMatcher
from data.user_db import UserDatabase
from rag.query_engine import build_query_engine

router = APIRouter()

# --- Initialize services ONCE (important) ---
face_embedder = FaceEmbedder()
identity_repo = IdentityRepository()
identity_matcher = identity_repo = IdentityRepository()
user_db = UserDatabase()
query_engine = build_query_engine()


@router.post("/recognize")
async def recognize_user(file: UploadFile = File(...)):
    """
    Full pipeline:
    Image -> Face -> Identity -> User DB -> RAG Decision
    """

    # --- Read image ---
    image_bytes = await file.read()
    np_img = np.frombuffer(image_bytes, np.uint8)
    image = cv2.imdecode(np_img, cv2.IMREAD_COLOR)

    if image is None:
        raise HTTPException(status_code=400, detail="Invalid image")

    # --- Face embedding ---
    embedding = face_embedder.get_embedding(image)
    if embedding is None:
        return {
            "status": "NO_FACE_DETECTED",
            "message": "No face found in image",
        }

    # --- Identity matching ---
    identity_result = identity_matcher.identify(embedding)

    if identity_result["status"] == "UNKNOWN":
        return {
            "status": "UNKNOWN_USER",
            "message": "Face not recognized",
            "distance": identity_result["distance"],
        }

    user_id = identity_result["user_id"]

    # --- Fetch user details ---
    user = user_db.get_user(user_id)
    if user is None:
        raise HTTPException(status_code=404, detail="User not found in DB")

    # --- RAG decision ---
    question = (
        f"Is a user with role '{user['role']}' "
        f"and access level '{user['access_level']}' "
        f"allowed to proceed in the airport?"
    )

    rag_response = query_engine.query(question)

    return {
        "status": "KNOWN_USER",
        "user": user,
        "decision": str(rag_response),
        "confidence_distance": identity_result["distance"],
    }
