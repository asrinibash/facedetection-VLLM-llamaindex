"""API routes for face recognition and security clearance."""

import cv2
import numpy as np
from fastapi import APIRouter, UploadFile, File, HTTPException
from loguru import logger

from vision.face_recognition import FaceEmbedder
from identity.identity_repository import IdentityRepository
from data.user_db import UserDatabase
from rag.query_engine import build_query_engine, QueryEngineError

router = APIRouter()

# --- Initialize services ONCE (important) ---
try:
    face_embedder = FaceEmbedder()
    
    # IdentityRepository creates both vector_store and matcher internally
    identity_repo = IdentityRepository()
    
    user_db = UserDatabase()
    
    # Build query engine at startup
    logger.info("Initializing RAG query engine...")
    query_engine = build_query_engine()
    logger.success("✅ All services initialized successfully")
    
except QueryEngineError as e:
    logger.error(f"Failed to initialize query engine: {e}")
    logger.warning("Application will run without RAG functionality")
    query_engine = None
    
except Exception as e:
    logger.error(f"Failed to initialize services: {e}")
    raise


@router.post("/recognize")
async def recognize_user(file: UploadFile = File(...)):
    """
    Full pipeline: Image -> Face -> Identity -> User DB -> RAG Decision
    
    Args:
        file: Uploaded image file
        
    Returns:
        Recognition result with security decision
        
    Raises:
        HTTPException: For various error conditions
    """
    try:
        # --- Read and validate image ---
        logger.info(f"Processing uploaded file: {file.filename}")
        
        image_bytes = await file.read()
        
        if not image_bytes:
            raise HTTPException(
                status_code=400,
                detail="Empty file uploaded"
            )
        
        np_img = np.frombuffer(image_bytes, np.uint8)
        image = cv2.imdecode(np_img, cv2.IMREAD_COLOR)

        if image is None:
            raise HTTPException(
                status_code=400,
                detail="Invalid image format. Please upload a valid image file (jpg, png, etc.)"
            )

        # --- Face embedding ---
        try:
            embedding = face_embedder.get_embedding(image)
        except Exception as e:
            logger.error(f"Face embedding failed: {e}")
            raise HTTPException(
                status_code=500,
                detail=f"Face processing error: {str(e)}"
            )
        
        if embedding is None:
            logger.info("No face detected in image")
            return {
                "status": "NO_FACE_DETECTED",
                "message": "No face found in image. Please ensure the image contains a clear, visible face.",
            }

        # --- Identity matching ---
        try:
            identity_result = identity_repo.matcher.identify(embedding)
        except Exception as e:
            logger.error(f"Identity matching failed: {e}")
            raise HTTPException(
                status_code=500,
                detail=f"Identity matching error: {str(e)}"
            )

        if identity_result["status"] == "UNKNOWN":
            logger.warning(f"Unknown user detected (distance: {identity_result['distance']})")
            return {
                "status": "UNKNOWN_USER",
                "message": "Face not recognized in the system",
                "distance": identity_result["distance"],
            }

        user_id = identity_result["user_id"]
        logger.info(f"User identified: {user_id}")

        # --- Fetch user details ---
        try:
            user = user_db.get_user(user_id)
        except Exception as e:
            logger.error(f"Database query failed: {e}")
            raise HTTPException(
                status_code=500,
                detail=f"Database error: {str(e)}"
            )
        
        if user is None:
            logger.error(f"User {user_id} not found in database")
            raise HTTPException(
                status_code=404,
                detail=f"User {user_id} not found in database"
            )

        # --- RAG decision ---
        question = (
            f"Is a user with role '{user['role']}' "
            f"and access level '{user['access_level']}' "
            f"allowed to proceed in the airport?"
        )
        
        rag_decision = "RAG system unavailable - manual review required"
        
        if query_engine is not None:
            try:
                logger.info(f"Querying RAG for user: {user_id}")
                rag_response = query_engine.query(question)
                rag_decision = str(rag_response)
                logger.success("RAG query completed successfully")
                
            except QueryEngineError as e:
                logger.error(f"RAG query failed: {e}")
                rag_decision = f"RAG Error: {str(e)} - Manual review required"
                
            except Exception as e:
                logger.error(f"Unexpected RAG error: {e}")
                rag_decision = "RAG system error - Manual review required"
        else:
            logger.warning("RAG system not initialized - skipping security check")

        logger.success(f"Recognition complete for user: {user_id}")
        
        return {
            "status": "KNOWN_USER",
            "user": user,
            "decision": rag_decision,
            "confidence_distance": identity_result["distance"],
        }
        
    except HTTPException:
        # Re-raise HTTP exceptions as-is
        raise
        
    except Exception as e:
        # Catch any unexpected errors
        logger.exception(f"Unexpected error in recognize_user: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Internal server error: {str(e)}"
        )
