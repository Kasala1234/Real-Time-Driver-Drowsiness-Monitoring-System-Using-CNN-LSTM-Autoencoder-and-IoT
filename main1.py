import cv2
import numpy as np
from tensorflow.keras.models import load_model
import time
import serial   # 🔥 IOT

from utils.face_utils import (
    load_face_detector,
    load_landmark_predictor,
    get_landmarks,
    compute_ear
)
from utils.eye_utils import get_processed_eyes
from utils.preprocess import normalize_data

# =========================
# LOAD MODELS
# =========================
cnn_model = load_model("models/cnn_eye_model.h5")
lstm_model = load_model("models/lstm_sequence_model.h5")
autoencoder = load_model("models/autoencoder_drowsy.h5")

# =========================
# FACE MODULES
# =========================
detector = load_face_detector()
predictor = load_landmark_predictor(
    "landmarks/shape_predictor_68_face_landmarks.dat"
)

# =========================
# PARAMETERS
# =========================
CALIBRATION_TIME = 15
SEQ_LENGTH = 30
DROWSY_FRAMES_THRESHOLD = 8

EYE_CLOSED_THRESHOLD = 0.75
EAR_DROP_THRESHOLD = 0.20
HEAD_TILT_THRESHOLD = 6
AE_ANOMALY_THRESHOLD = 0.6

# =========================
# VARIABLES
# =========================
start_time = time.time()
baseline_ear_list = []
baseline_ear = None

ear_sequence = []
drowsy_count = 0
eyes_open_count = 0
driver_state = "NORMAL"

# =========================
# ARDUINO SERIAL (IOT)
# =========================
arduino = serial.Serial('COM3', 9600, timeout=1)  # 🔴 change COM if needed
time.sleep(2)

last_sent_state = None

# =========================
# START CAMERA
# =========================
cap = cv2.VideoCapture(0)
print("[INFO] Driver Monitoring Started")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = detector(gray)

    elapsed_time = int(time.time() - start_time)

    alert_text = "NO FACE"
    alert_color = (255, 255, 255)
    confidence = 0

    if len(faces) > 0:
        face = faces[0]
        landmarks = get_landmarks(gray, face, predictor)
        ear = compute_ear(landmarks)

        # =========================
        # CALIBRATION
        # =========================
        if elapsed_time <= CALIBRATION_TIME:
            alert_text = f"CALIBRATING ({elapsed_time}s)"
            alert_color = (255, 255, 0)
            baseline_ear_list.append(ear)

        # =========================
        # LIVE PREDICTION
        # =========================
        else:
            if baseline_ear is None:
                baseline_ear = np.mean(baseline_ear_list)

            ear_drop = (baseline_ear - ear) / baseline_ear

            # =========================
            # Eye Closure (FIXED)
            # =========================
            left_eye, right_eye = get_processed_eyes(frame, landmarks)
            cnn_score = 0
            if left_eye is not None:
                cnn_score += cnn_model.predict(left_eye, verbose=0)[0][0]
            if right_eye is not None:
                cnn_score += cnn_model.predict(right_eye, verbose=0)[0][0]
            cnn_score /= 2

            # CNN outputs OPEN prob → invert
            eyes_closed = cnn_score < EYE_CLOSED_THRESHOLD

            # Recovery
            if not eyes_closed:
                eyes_open_count += 1
            else:
                eyes_open_count = 0

            if eyes_open_count >= 5:
                driver_state = "NORMAL"
                drowsy_count = 0

            # =========================
            # Head Tilt
            # =========================
            left_eye_y = landmarks[36][1]
            right_eye_y = landmarks[45][1]
            head_tilt_detected = abs(left_eye_y - right_eye_y) > HEAD_TILT_THRESHOLD

            # =========================
            # LSTM
            # =========================
            ear_sequence.append(ear)
            if len(ear_sequence) > SEQ_LENGTH:
                ear_sequence.pop(0)

            lstm_score = 0
            if len(ear_sequence) == SEQ_LENGTH:
                seq = normalize_data(ear_sequence)
                seq = np.array(seq).reshape(1, SEQ_LENGTH, 1)
                lstm_score = lstm_model.predict(seq, verbose=0)[0][0]

            # =========================
            # Autoencoder
            # =========================
            ae_score = 0
            if ear_drop > EAR_DROP_THRESHOLD:
                ae_input = np.array([[ear]])
                ae_recon = autoencoder.predict(ae_input, verbose=0)
                ae_error = np.mean((ae_input - ae_recon) ** 2)
                ae_score = min(ae_error / 0.02, 1.0)

            # =========================
            # DROWSY SIGNAL
            # =========================
            drowsy_signal = 0
            if eyes_closed:
                drowsy_signal += 0.6
            if ear_drop > EAR_DROP_THRESHOLD:
                drowsy_signal += 0.3
            if head_tilt_detected:
                drowsy_signal += 0.2
            if ae_score > AE_ANOMALY_THRESHOLD:
                drowsy_signal += 0.3

            drowsy_signal += 0.2 * lstm_score
            drowsy_signal = min(drowsy_signal, 1.0)
            confidence = int(drowsy_signal * 100)

            if drowsy_signal > 0.6:
                drowsy_count += 1

            if drowsy_count >= DROWSY_FRAMES_THRESHOLD and eyes_closed:
                driver_state = "DROWSY"

            # =========================
            # DISPLAY + IOT
            # =========================
            if driver_state == "DROWSY":
                alert_text = "DROWSY ALERT!"
                alert_color = (0, 0, 255)

                if last_sent_state != "DROWSY":
                    arduino.write(b'D')   # 🔴 RED LED
                    last_sent_state = "DROWSY"
            else:
                alert_text = "NORMAL"
                alert_color = (0, 255, 0)

                if last_sent_state != "NORMAL":
                    arduino.write(b'N')   # 🟢 GREEN LED
                    last_sent_state = "NORMAL"

        cv2.rectangle(frame,
                      (face.left(), face.top()),
                      (face.right(), face.bottom()),
                      alert_color, 2)

    cv2.putText(frame, alert_text, (30, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, alert_color, 3)
    cv2.putText(frame, f"Confidence: {confidence}%",
                (30, 90),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, alert_color, 2)

    cv2.imshow("Driver Drowsiness Monitoring System", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
arduino.close()
cv2.destroyAllWindows()