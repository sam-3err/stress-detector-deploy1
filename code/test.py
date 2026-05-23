import numpy as np
import cv2
import os
import threading
import time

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
alt_face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_alt2.xml'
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
    "emotion_probs": {},
    "confidence": 0.0,
    "face_detected": False,
    "face_count": 0,
    "message": "Waiting for an image or webcam frame."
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
    confidence = float(np.max(preds))

    return label, stress_val, stress_lbl, probs_dict, confidence


def get_guidance(stress_label, emotion, confidence, face_detected):
    if not face_detected:
        return "No clear face was detected. Face the camera, improve lighting, and keep your face centered."
    if confidence < 0.45:
        return "The expression signal is weak. Try a front-facing image with steady lighting for a more reliable result."
    if stress_label == "High Stress":
        return "High stress indicators detected. Consider pausing, breathing slowly, drinking water, and taking a short break."
    if stress_label == "Moderate Stress":
        return "Moderate stress indicators detected. A short reset or relaxed breathing may help."
    return "Low stress indicators detected. Keep monitoring if you want a live trend."


def detect_faces(gray):
    equalized = cv2.equalizeHist(gray)
    detection_passes = [
        (face_cascade, gray, 1.1, 5, (45, 45)),
        (face_cascade, equalized, 1.08, 4, (35, 35)),
        (alt_face_cascade, equalized, 1.08, 4, (35, 35)),
        (face_cascade, equalized, 1.05, 3, (25, 25)),
    ]

    for cascade, image, scale_factor, min_neighbors, min_size in detection_passes:
        if cascade.empty():
            continue
        faces = cascade.detectMultiScale(
            image,
            scaleFactor=scale_factor,
            minNeighbors=min_neighbors,
            minSize=min_size
        )
        if len(faces) > 0:
            return sorted(faces, key=lambda box: box[2] * box[3], reverse=True)

    return []


def build_info(emotion, stress_val, stress_lbl, probs_dict, confidence, face_detected, face_count, face_box):
    top_emotions = sorted(
        [{"emotion": name, "probability": float(prob)} for name, prob in probs_dict.items()],
        key=lambda item: item["probability"],
        reverse=True
    )[:3]

    return {
        "emotion": emotion.title(),
        "stress_value": float(stress_val),
        "stress_label": stress_lbl,
        "emotion_probs": probs_dict,
        "confidence": float(confidence),
        "face_detected": bool(face_detected),
        "face_count": int(face_count),
        "face_box": face_box,
        "top_emotions": top_emotions,
        "message": get_guidance(stress_lbl, emotion, confidence, face_detected),
        "analysis_note": "Stress is estimated from facial emotion probabilities; it is not a medical diagnosis.",
        "processed_at": int(time.time())
    }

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
        faces = detect_faces(gray)

    info = {
        "emotion": "No Face Detected",
        "stress_value": 0.0,
        "stress_label": "Unknown",
        "emotion_probs": {e.title(): 0.0 for e in EMOTIONS},
        "confidence": 0.0,
        "face_detected": False,
        "face_count": 0,
        "face_box": None,
        "top_emotions": [],
        "message": "No clear face was detected. Face the camera, improve lighting, and keep your face centered.",
        "analysis_note": "Stress is estimated from facial emotion probabilities; it is not a medical diagnosis.",
        "processed_at": int(time.time())
    }

    if len(faces) > 0:
        x, y, w, h = faces[0]
        pad_x = int(w * 0.12)
        pad_y = int(h * 0.18)
        x1 = max(0, x - pad_x)
        y1 = max(0, y - pad_y)
        x2 = min(gray.shape[1], x + w + pad_x)
        y2 = min(gray.shape[0], y + h + pad_y)
        face_box = {"x": int(x1), "y": int(y1), "width": int(x2 - x1), "height": int(y2 - y1)}

        label, stress_val, stress_lbl, probs_dict, confidence = emotion_finder(
            (x1, y1, x2 - x1, y2 - y1),
            gray
        )
        info = build_info(
            label,
            stress_val,
            stress_lbl,
            probs_dict,
            confidence,
            True,
            len(faces),
            face_box
        )
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
    else:
        h, w = gray.shape
        cv2.rectangle(frame, (0, 0), (w - 1, h - 1), (0, 255, 255), 2)

    global latest_stress_info
    latest_stress_info = info

    return frame, info
