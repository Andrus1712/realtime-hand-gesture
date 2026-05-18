import time
import cv2
import mediapipe as mp
import joblib
from mediapipe.tasks.python import vision
from mediapipe.tasks import python

model = joblib.load("../data/model.pkl")

# 🔧 Configuración del modelo
base_options = python.BaseOptions(
    model_asset_path="../models/hand_landmarker.task"
)

options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=1,
    running_mode=vision.RunningMode.VIDEO
)

# Crear detector
detector = vision.HandLandmarker.create_from_options(options)

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    # Convertir a formato MediaPipe
    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb
    )

    # 🔍 Detectar manos
    timestamp = int(time.time() * 1000)
    result = detector.detect_for_video(mp_image, timestamp)

    if result.hand_landmarks:
        for hand_landmarks in result.hand_landmarks:
            features = []
            for lm in hand_landmarks:
                features.extend([lm.x, lm.y, lm.z])

            pred = model.predict([features])
            print("Gesto:", pred)

    cv2.imshow("Predicción", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break