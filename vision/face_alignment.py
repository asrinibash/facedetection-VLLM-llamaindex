import cv2
import numpy as np


class FaceAligner:
    def __init__(self, output_size=(112, 112)):
        """
        Align face using 5-point landmarks.
        """
        self.output_size = output_size

        # Standard ArcFace reference points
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

    def align(self, image: np.ndarray, landmarks: np.ndarray):
        """
        Align face using affine transformation.

        Args:
            image (np.ndarray): Original image
            landmarks (np.ndarray): 5 facial landmarks

        Returns:
            np.ndarray: Aligned face image
        """
        landmarks = landmarks.astype(np.float32)

        transform = cv2.estimateAffinePartial2D(
            landmarks, self.reference_landmarks, method=cv2.LMEDS
        )[0]

        aligned_face = cv2.warpAffine(
            image,
            transform,
            self.output_size,
            borderValue=0.0,
        )

        return aligned_face


if __name__ == "__main__":
    print("FaceAligner ready")
