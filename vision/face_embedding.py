import cv2
import numpy as np
import onnxruntime as ort
from vision.face_alignment import FaceAligner
from vision.face_detection import FaceDetector


class FaceEmbedder:
    def __init__(self, model_path="models/arcface.onnx"):
        self.session = ort.InferenceSession(
            model_path,
            providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name
        self.detector = FaceDetector()
        self.aligner = FaceAligner()

    def _preprocess(self, face_img):
        face_img = cv2.resize(face_img, (112, 112))
        face_img = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
        face_img = face_img.astype(np.float32) / 255.0
        face_img = np.transpose(face_img, (2, 0, 1))
        return face_img[np.newaxis, ...]

    def get_embedding(self, image):
        faces = self.detector.detect_faces(image)
        if not faces:
            return None

        face = faces[0]
        landmarks = face["landmarks"]

        aligned = self.aligner.align(image, landmarks)
        blob = self._preprocess(aligned)

        embedding = self.session.run(None, {self.input_name: blob})[0]
        embedding = embedding[0]
        embedding = embedding / np.linalg.norm(embedding)

        return embedding


if __name__ == "__main__":
    img = cv2.imread("test.jpg")
    embedder = FaceEmbedder()
    emb = embedder.get_embedding(img)

    if emb is not None:
        print("Embedding shape:", emb.shape)
    else:
        print("No face detected")
