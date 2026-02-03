import cv2
import numpy as np
import onnxruntime as ort


class FaceDetector:
    def __init__(self, model_path="models/scrfd_2.5g.onnx", input_size=(640, 640)):
        self.input_size = input_size
        self.session = ort.InferenceSession(
            model_path,
            providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name

    def _preprocess(self, image):
        img = cv2.resize(image, self.input_size)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = img.astype(np.float32) / 255.0
        img = np.transpose(img, (2, 0, 1))
        return img[np.newaxis, ...]

    def detect_faces(self, image, score_thresh=0.5):
        blob = self._preprocess(image)
        outputs = self.session.run(None, {self.input_name: blob})

        bboxes, scores, landmarks = outputs[:3]

        faces = []
        for i, score in enumerate(scores):
            if score < score_thresh:
                continue
            faces.append({
                "bbox": bboxes[i],
                "landmarks": landmarks[i],
                "score": float(score)
            })

        return faces


if __name__ == "__main__":
    img = cv2.imread("test.jpg")
    detector = FaceDetector()
    faces = detector.detect_faces(img)
    print("Faces:", len(faces))
