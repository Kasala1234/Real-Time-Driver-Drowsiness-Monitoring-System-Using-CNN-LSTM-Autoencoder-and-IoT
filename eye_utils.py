import cv2
import numpy as np

# dlib eye landmark indexes
LEFT_EYE = list(range(36, 42))
RIGHT_EYE = list(range(42, 48))


# =========================
# Extract eye regions
# =========================
def extract_eye(frame, eye_points):
    """
    Extracts and returns cropped eye image from frame
    """
    x_min = np.min(eye_points[:, 0])
    x_max = np.max(eye_points[:, 0])
    y_min = np.min(eye_points[:, 1])
    y_max = np.max(eye_points[:, 1])

    eye_img = frame[y_min:y_max, x_min:x_max]
    return eye_img


# =========================
# Preprocess eye for CNN
# =========================
def preprocess_eye(eye_img, target_size=(24, 24)):
    """
    Prepares eye image for CNN model
    """
    if eye_img.size == 0:
        return None

    eye_img = cv2.cvtColor(eye_img, cv2.COLOR_BGR2GRAY)
    eye_img = cv2.resize(eye_img, target_size)
    eye_img = eye_img.astype("float32") / 255.0
    eye_img = np.expand_dims(eye_img, axis=-1)
    eye_img = np.expand_dims(eye_img, axis=0)

    return eye_img


# =========================
# Get both eyes processed
# =========================
def get_processed_eyes(frame, landmarks):
    """
    Returns preprocessed left and right eye images
    """
    left_eye_points = landmarks[LEFT_EYE]
    right_eye_points = landmarks[RIGHT_EYE]

    left_eye_img = extract_eye(frame, left_eye_points)
    right_eye_img = extract_eye(frame, right_eye_points)

    left_eye_processed = preprocess_eye(left_eye_img)
    right_eye_processed = preprocess_eye(right_eye_img)

    return left_eye_processed, right_eye_processed