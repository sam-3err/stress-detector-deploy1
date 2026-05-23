import numpy as np
import cv2
import os
import threading

os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array
import imutils


# =========================
# LOAD FACE DETECTOR
# =========================

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)


# =========================
# LOAD MODEL SAFELY
# =========================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

model_path = os.path.join(BASE_DIR, "_mini_XCEPTION.102-0.66.hdf5")

print("Loading model from:", model_path)

emotion_classifier = load_model(model_path, compile=False)


# =========================
# GLOBAL VARIABLES
# =========================

model_lock = threading.Lock()
cascade_lock = threading.Lock()

latest_stress_info = {
    "emotion": "Analyzing...",
    "stress_value": 0.0,
    "stress_label": "System Active",
    "emotion_probs": {}
}

EMOTIONS = [
    "angry",
    "disgust",
    "scared",
    "happy",
    "sad",
    "surprised",
    "neutral"
]


# =========================
# STRESS CALCULATION FROM EMOTION
# =========================

def get_stress_from_emotions(preds):
    # EMOTIONS = ["angry", "disgust", "scared", "happy", "sad", "surprised", "neutral"]
    # Weights define how much stress each emotion indicates
    weights = np.array([1.0, 0.8, 1.0, 0.0, 0.8, 0.4, 0.1])
    
    # Calculate weighted sum
    stress_value = np.sum(preds * weights)
    
    if stress_value >= 0.65:
        stress_label = "High Stress"
    elif stress_value >= 0.35:
        stress_label = "Moderate Stress"
    else:
        stress_label = "Low Stress"
        
    return stress_value, stress_label

def emotion_finder(face_bb, frame):
    x, y, w, h = face_bb
    img_h, img_w = frame.shape[:2]

    # Clip coordinates to valid image bounds
    x = max(0, min(x, img_w - 1))
    y = max(0, min(y, img_h - 1))
    w = max(1, min(w, img_w - x))
    h = max(1, min(h, img_h - y))

    roi = frame[y:y+h, x:x+w]
    if roi.size == 0 or w <= 0 or h <= 0:
        roi = cv2.resize(frame, (64, 64))
    else:
        roi = cv2.resize(roi, (64, 64))

    # Ensure ROI is grayscale and has 1 channel (img_to_array handles this)

    roi = roi.astype("float") / 255.0
    roi = img_to_array(roi)
    roi = np.expand_dims(roi, axis=0)

    # Use a threading lock to prevent concurrent prediction crashes in TensorFlow
    with model_lock:
        preds = emotion_classifier.predict(roi, verbose=0)[0]
        
    label = EMOTIONS[preds.argmax()]
    stress_val, stress_lbl = get_stress_from_emotions(preds)
    probs_dict = {EMOTIONS[i].title(): float(preds[i]) for i in range(len(EMOTIONS))}

    return label, stress_val, stress_lbl, probs_dict

# =========================
# STATIC IMAGE PROCESSING (FOR UPLOADS)
# =========================

def process_image_array(frame):
    # Resize frame to standard width to prevent OpenCV large-image vector boundary bugs
    frame = imutils.resize(frame, width=500)

    # Convert to grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detect faces
    with cascade_lock:
        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30)
        )

    info = {
        "emotion": "No Face Detected",
        "stress_value": 0.0,
        "stress_label": "Unknown",
        "emotion_probs": {e.title(): 0.0 for e in EMOTIONS}
    }

    if len(faces) > 0:
        for (x, y, w, h) in faces:
            label, stress_val, stress_lbl, probs_dict = emotion_finder((x, y, w, h), gray)
            info = {
                "emotion": label.title(),
                "stress_value": float(stress_val),
                "stress_label": stress_lbl,
                "emotion_probs": probs_dict
            }
            # Face rectangle
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            # Stop after first face for static upload
            break
    else:
        # Fallback: treat the entire image as the face if Haar cascade fails
        h, w = gray.shape
        label, stress_val, stress_lbl, probs_dict = emotion_finder((0, 0, w, h), gray)
        info = {
            "emotion": label.title(),
            "stress_value": float(stress_val),
            "stress_label": stress_lbl,
            "emotion_probs": probs_dict
        }
        # Draw a yellow border around the analyzed image region
        cv2.rectangle(frame, (0, 0), (w - 1, h - 1), (0, 255, 255), 2)

    global latest_stress_info
    latest_stress_info = info

    return frame, info
