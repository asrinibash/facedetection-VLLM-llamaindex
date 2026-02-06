import cv2
import numpy as np
import onnxruntime as ort
import torch
from facenet_pytorch import InceptionResnetV1
from pathlib import Path
from typing import Optional, Dict, List, Tuple
from loguru import logger


class SCRFDDetector:
    """
    SCRFD (Sample and Computation Redistribution for Face Detection) detector.
    Properly handles anchor-based detection outputs.
    """
    
    def __init__(self, model_path: str = "models/scrfd_2.5g.onnx", conf_thresh: float = 0.5, nms_thresh: float = 0.4):
        """
        Initialize SCRFD detector.
        
        Args:
            model_path: Path to SCRFD ONNX model
            conf_thresh: Confidence threshold
            nms_thresh: NMS threshold
        """
        self.conf_thresh = conf_thresh
        self.nms_thresh = nms_thresh
        self.input_size = (640, 640)  # SCRFD default
        
        if not Path(model_path).exists():
            raise FileNotFoundError(f"Model not found: {model_path}")
        
        try:
            self.session = ort.InferenceSession(
                model_path,
                providers=["CPUExecutionProvider"]
            )
            self.input_name = self.session.get_inputs()[0].name
            
            # Get output names
            self.output_names = [o.name for o in self.session.get_outputs()]
            
            logger.success(f"✅ SCRFD detector loaded: {model_path}")
            
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise
    
    def _preprocess(self, image: np.ndarray) -> Tuple[np.ndarray, float, float]:
        """Preprocess image and return scaling factors."""
        orig_h, orig_w = image.shape[:2]
        
        # Resize maintaining aspect ratio
        scale = min(self.input_size[0] / orig_w, self.input_size[1] / orig_h)
        new_w = int(orig_w * scale)
        new_h = int(orig_h * scale)
        
        resized = cv2.resize(image, (new_w, new_h))
        
        # Pad to input size
        padded = np.zeros((self.input_size[1], self.input_size[0], 3), dtype=np.uint8)
        padded[:new_h, :new_w] = resized
        
        # Normalize
        blob = padded.astype(np.float32)
        blob = (blob - 127.5) / 128.0  # SCRFD normalization
        
        # Transpose to CHW
        blob = np.transpose(blob, (2, 0, 1))
        blob = blob[np.newaxis, ...]
        
        return blob, scale, scale
    
    def _nms(self, boxes: np.ndarray, scores: np.ndarray) -> List[int]:
        """Non-maximum suppression."""
        x1 = boxes[:, 0]
        y1 = boxes[:, 1]
        x2 = boxes[:, 2]
        y2 = boxes[:, 3]
        
        areas = (x2 - x1 + 1) * (y2 - y1 + 1)
        order = scores.argsort()[::-1]
        
        keep = []
        while order.size > 0:
            i = order[0]
            keep.append(i)
            
            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])
            
            w = np.maximum(0.0, xx2 - xx1 + 1)
            h = np.maximum(0.0, yy2 - yy1 + 1)
            inter = w * h
            
            ovr = inter / (areas[i] + areas[order[1:]] - inter)
            
            inds = np.where(ovr <= self.nms_thresh)[0]
            order = order[inds + 1]
        
        return keep
    
    def detect_faces(self, image: np.ndarray) -> List[Dict]:
        """
        Detect faces in image.
        
        Args:
            image: BGR image from cv2
            
        Returns:
            List of face dictionaries with bbox, landmarks, score
        """
        if image is None or image.size == 0:
            logger.warning("Empty image")
            return []
        
        try:
            orig_h, orig_w = image.shape[:2]
            
            # Preprocess
            blob, scale_w, scale_h = self._preprocess(image)
            
            # Run inference
            outputs = self.session.run(self.output_names, {self.input_name: blob})
            
            # SCRFD outputs multiple scales, need to process all
            # Typical format: [score_8, score_16, score_32, bbox_8, bbox_16, bbox_32, kps_8, kps_16, kps_32]
            
            all_boxes = []
            all_scores = []
            all_landmarks = []
            
            # Process outputs (simplified - assumes 3 scales)
            num_scales = len(outputs) // 3
            
            for idx in range(num_scales):
                score_idx = idx
                bbox_idx = num_scales + idx
                kps_idx = num_scales * 2 + idx
                
                if score_idx >= len(outputs) or bbox_idx >= len(outputs):
                    continue
                
                scores = outputs[score_idx]
                bboxes = outputs[bbox_idx]
                
                # Reshape and filter
                scores = scores.reshape(-1)
                bboxes = bboxes.reshape(-1, 4)
                
                # Filter by confidence
                valid_idx = scores > self.conf_thresh
                
                if valid_idx.sum() > 0:
                    valid_scores = scores[valid_idx]
                    valid_boxes = bboxes[valid_idx]
                    
                    # Scale back to original image
                    valid_boxes[:, [0, 2]] /= scale_w
                    valid_boxes[:, [1, 3]] /= scale_h
                    
                    all_boxes.append(valid_boxes)
                    all_scores.append(valid_scores)
                    
                    # Get landmarks if available
                    if kps_idx < len(outputs):
                        kps = outputs[kps_idx].reshape(-1, 10)  # 5 points * 2 coords
                        valid_kps = kps[valid_idx]
                        valid_kps[:, 0::2] /= scale_w
                        valid_kps[:, 1::2] /= scale_h
                        all_landmarks.append(valid_kps)
            
            if len(all_boxes) == 0:
                logger.debug("No faces detected")
                return []
            
            # Concatenate all scales
            boxes = np.vstack(all_boxes)
            scores = np.concatenate(all_scores)
            
            # Apply NMS
            keep = self._nms(boxes, scores)
            
            # Build results
            faces = []
            for i in keep:
                face_dict = {
                    "bbox": boxes[i].tolist(),
                    "score": float(scores[i])
                }
                
                # Add landmarks if available
                if len(all_landmarks) > 0:
                    landmarks = np.vstack(all_landmarks)
                    lmk = landmarks[i].reshape(5, 2)
                    face_dict["landmarks"] = lmk
                
                faces.append(face_dict)
            
            return faces
            
        except Exception as e:
            logger.error(f"Detection failed: {e}")
            logger.exception(e)
            return []


# Keep the rest of the classes from face_recognition.py
class FaceAligner:
    """Align face using 5-point landmarks."""
    
    def __init__(self, output_size=(112, 112)):
        self.output_size = output_size
        self.reference_landmarks = np.array(
            [
                [38.2946, 51.6963],
                [73.5318, 51.5014],
                [56.0252, 71.7366],
                [41.5493, 92.3655],
                [70.7299, 92.2041],
            ],
            dtype=np.float32,
        )
    
    def align(self, image: np.ndarray, landmarks: np.ndarray) -> Optional[np.ndarray]:
        """Align face using affine transformation."""
        try:
            landmarks = np.array(landmarks, dtype=np.float32)
            
            if landmarks.shape[0] != 5:
                logger.warning(f"Expected 5 landmarks, got {landmarks.shape[0]}")
                return None
            
            transform_result = cv2.estimateAffinePartial2D(
                landmarks, 
                self.reference_landmarks, 
                method=cv2.LMEDS
            )
            
            if transform_result is None or transform_result[0] is None:
                return None
            
            aligned_face = cv2.warpAffine(
                image,
                transform_result[0],
                self.output_size,
                borderValue=0.0,
            )
            
            return aligned_face
            
        except Exception as e:
            logger.error(f"Alignment failed: {e}")
            return None


class FaceEmbedder:
    """Complete face recognition pipeline using FaceNet."""
    
    def __init__(
        self, 
        detection_model: str = "models/scrfd_2.5g.onnx",
        device: str = "cpu"
    ):
        logger.info("Initializing face recognition pipeline...")
        
        self.detector = SCRFDDetector(detection_model)
        self.aligner = FaceAligner(output_size=(160, 160))  # FaceNet uses 160x160
        self.device = torch.device(device)
        
        try:
            # Load pretrained FaceNet model (vggface2)
            self.model = InceptionResnetV1(pretrained='vggface2').eval().to(self.device)
            logger.success(f"✅ FaceNet (vggface2) loaded on {device}")
        except Exception as e:
            logger.error(f"Failed to load FaceNet model: {e}")
            raise
        
        logger.success("✅ Face recognition pipeline ready")
    
    def _preprocess_face(self, face_img: np.ndarray) -> torch.Tensor:
        """Preprocess aligned face for FaceNet embedding."""
        # FaceNet expects 160x160 (already done by aligner)
        face_img = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
        face_img = face_img.astype(np.float32)
        
        # FaceNet normalization: (x - 127.5) / 128.0
        face_img = (face_img - 127.5) / 128.0
        
        # Transpose to CHW format: (H, W, C) -> (C, H, W)
        face_img = np.transpose(face_img, (2, 0, 1))
        
        # Convert to PyTorch tensor and add batch dimension
        face_tensor = torch.from_numpy(face_img).unsqueeze(0).to(self.device)
        return face_tensor
    
    def get_embedding(self, image: np.ndarray) -> Optional[np.ndarray]:
        """Get face embedding from image."""
        try:
            faces = self.detector.detect_faces(image)
            
            if not faces:
                logger.debug("No face detected")
                return None
            
            face = faces[0]
            
            if "landmarks" not in face:
                logger.warning("No landmarks detected")
                return None
            
            aligned = self.aligner.align(image, face["landmarks"])
            
            if aligned is None:
                return None
            
            # Preprocess and get embedding
            face_tensor = self._preprocess_face(aligned)
            
            with torch.no_grad():
                embedding = self.model(face_tensor)
            
            # Convert to numpy and normalize
            embedding = embedding.cpu().numpy()[0]
            norm = np.linalg.norm(embedding)
            if norm > 0:
                embedding = embedding / norm
            
            logger.debug(f"Generated embedding: shape={embedding.shape}, norm={np.linalg.norm(embedding):.4f}")
            return embedding
            
        except Exception as e:
            logger.error(f"Failed to get embedding: {e}")
            logger.exception(e)
            return None
