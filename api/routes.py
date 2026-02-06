"""API routes for face recognition and security clearance."""

import cv2
import numpy as np
from fastapi import APIRouter, UploadFile, File, HTTPException, Form
from pathlib import Path
from loguru import logger

from vision.face_recognition import FaceEmbedder
from identity.identity_repository import IdentityRepository
from data.user_db import UserDatabase
from rag.query_engine import build_query_engine, QueryEngineError


router = APIRouter()

# Initialize services at module level
try:
    face_embedder = FaceEmbedder()
    
    # IdentityRepository creates both vector_store and matcher internally
    identity_repo = IdentityRepository()
    
    user_db = UserDatabase()
    
    # Build query engine at startup
    logger.info("Initializing RAG query engine...")
    query_engine = build_query_engine()
    logger.success("✅ All services initialized successfully")
    
except Exception as e:
    logger.error(f"Failed to initialize services: {e}")
    face_embedder = None
    identity_repo = None
    user_db = None
    query_engine = None


@router.post("/enroll")
async def enroll_user(
    file: UploadFile = File(...),
    user_id: str = Form(...),
    name: str = Form(...),
    role: str = Form(...),
    access_level: str = Form(...)
):
    """
    Enroll a new user in the face recognition system.
    
    Args:
        file: Profile image containing user's face
        user_id: Unique user identifier
        name: Full name
        role: User role (e.g., "Engineer", "Manager")
        access_level: STANDARD | ELEVATED | RESTRICTED
    
    Returns:
        Enrollment confirmation with user details
    """
    logger.info(f"Enrollment request for user: {user_id}")
    
    try:
        # Validate access level
        valid_levels = ["STANDARD", "ELEVATED", "RESTRICTED"]
        if access_level not in valid_levels:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid access_level. Must be one of: {', '.join(valid_levels)}"
            )
        
        # Check if user already exists
        existing_user = user_db.get_user(user_id)
        if existing_user:
            logger.warning(f"User {user_id} already exists")
            raise HTTPException(
                status_code=409,
                detail=f"User '{user_id}' already exists in the system"
            )
        
        # Read and decode image
        logger.info(f"Processing uploaded file: {file.filename}")
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if image is None:
            logger.error("Failed to decode image")
            raise HTTPException(
                status_code=400,
                detail="Invalid image file. Please upload a valid JPEG or PNG image."
            )
        
        # Generate face embedding
        logger.info("Generating face embedding...")
        embedding = face_embedder.get_embedding(image)
        
        if embedding is None:
            logger.warning("No face detected in uploaded image")
            raise HTTPException(
                status_code=400,
                detail="No face detected in image. Please provide a clear frontal face photo."
            )
        
        logger.success(f"Face embedding generated: shape={embedding.shape}")
        
        # Check if this face already exists
        identity_result = identity_repo.matcher.identify(embedding)
        if identity_result["status"] == "KNOWN":
            existing_user = user_db.get_user(identity_result["user_id"])
            raise HTTPException(
                status_code=409,
                detail=f"This face is already enrolled as '{existing_user['name']}' (user_id: {identity_result['user_id']})"
            )   
        
        # Store embedding in vector database
        identity_repo.vector_store.add_embedding(user_id, embedding)
        logger.info(f"Embedding added to vector store")
        
        # Save vector store to disk
        vector_store_path = "data/face_embeddings/face_vectors"
        Path("data/face_embeddings").mkdir(parents=True, exist_ok=True)
        identity_repo.vector_store.save(vector_store_path)
        logger.success(f"Vector store saved to {vector_store_path}")
        
        # Store user metadata in SQLite
        user_db.add_user(user_id, name, role, access_level)
        logger.success(f"User metadata saved to database")
        
        logger.success(f"✅ User enrolled successfully: {user_id} ({name})")
        
        return {
            "status": "success",
            "message": f"User '{name}' enrolled successfully",
            "user": {
                "user_id": user_id,
                "name": name,
                "role": role,
                "access_level": access_level
            },
            "embedding_shape": list(embedding.shape)
        }
        
    except HTTPException:
        raise
        
    except Exception as e:
        logger.exception(f"Unexpected error during enrollment: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Internal server error: {str(e)}"
        )


@router.post("/recognize")
async def recognize_user(file: UploadFile = File(...)):
    """
    Recognize a user from their face and check security clearance.
    
    Args:
        file: Image file containing user's face
        
    Returns:
        Recognition result with user details and security decision
    """
    logger.info(f"Processing uploaded file: {file.filename}")
    
    try:
        # --- Image processing ---
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if image is None:
            logger.error("Failed to decode image")
            raise HTTPException(
                status_code=400,
                detail="Invalid image file"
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
                "status": "NO_FACE",
                "message": "No face detected in the image",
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
        
        # if query_engine is not None:
        #     try:
        #         logger.info(f"Querying RAG for user: {user_id}")
        #         rag_response = query_engine.query(question)
        #         rag_decision = str(rag_response)
        #         logger.success("RAG query completed successfully")
                
        #     except QueryEngineError as e:
        #         logger.error(f"RAG query failed: {e}")
        #         rag_decision = f"RAG Error: {str(e)} - Manual review required"
                
        #     except Exception as e:
        #         logger.error(f"Unexpected RAG error: {e}")
        #         rag_decision = "RAG system error - Manual review required"
        # else:
        #     logger.warning("RAG system not initialized - skipping security check")

        # logger.success(f"Recognition complete for user: {user_id}")
        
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
