import dlib
import numpy as np
from scipy.spatial import distance

# =========================
# Landmark indexes (dlib 68)
# =========================
LEFT_EYE = list(range(36, 42))
RIGHT_EYE = list(range(42, 48))


# =========================
# Load face detector
# =========================
def load_face_detector():
    """
    Loads dlib frontal face detector
    """
    detector = dlib.get_frontal_face_detector()
    return detector


# =========================
# Load landmark predictor
# =========================
def load_landmark_predictor(model_path):
    """
    Loads shape_predictor_68_face_landmarks.dat
    """
    predictor = dlib.shape_predictor(model_path)
    return predictor


# =========================
# Get facial landmarks
# =========================
def get_landmarks(gray_frame, face, predictor):
    """
    Extracts 68 facial landmarks and returns as NumPy array
    """
    shape = predictor(gray_frame, face)
    coords = np.zeros((68, 2), dtype="int")

    for i in range(68):
        coords[i] = (shape.part(i).x, shape.part(i).y)

    return coords


# =========================
# Eye Aspect Ratio (EAR)
# =========================
def eye_aspect_ratio(eye):
    """
    Computes Eye Aspect Ratio (EAR)
    """
    A = distance.euclidean(eye[1], eye[5])
    B = distance.euclidean(eye[2], eye[4])
    C = distance.euclidean(eye[0], eye[3])

    ear = (A + B) / (2.0 * C)
    return ear


# =========================
# Get EAR from landmarks
# =========================
def compute_ear(landmarks):
    """
    Computes average EAR from both eyes
    """
    left_eye = landmarks[LEFT_EYE]
    right_eye = landmarks[RIGHT_EYE]

    left_ear = eye_aspect_ratio(left_eye)
    right_ear = eye_aspect_ratio(right_eye)

    avg_ear = (left_ear + right_ear) / 2.0
    return avg_ear