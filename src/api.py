import joblib
import os
import base64
import numpy as np

import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

import cv2
from fastapi.middleware.cors import CORSMiddleware
from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.templating import Jinja2Templates
from fastapi.responses import HTMLResponse
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel

app = FastAPI()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

templates = Jinja2Templates(directory=os.path.join(BASE_DIR, "templates"))

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

model = joblib.load(os.path.join(BASE_DIR, "..", "data", "model.pkl"))

base_options = python.BaseOptions(
    model_asset_path=os.path.join(BASE_DIR, "..", "models", "hand_landmarker.task")
)

options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=1,
    running_mode=vision.RunningMode.IMAGE
)

detector = vision.HandLandmarker.create_from_options(options)


def normalize_landmarks(raw: list) -> np.ndarray:
    coords = np.array(raw).reshape(21, 3)
    coords -= coords[0].copy()
    scale = np.max(np.linalg.norm(coords, axis=1))
    if scale > 0:
        coords /= scale
    return coords.flatten()


class FrameData(BaseModel):
    image: str  # base64 encoded image


def process_frame(image_b64: str) -> str:
    header, encoded = image_b64.split(",", 1)
    img_bytes = base64.b64decode(encoded)
    img_array = np.frombuffer(img_bytes, dtype=np.uint8)
    frame = cv2.imdecode(img_array, cv2.IMREAD_COLOR)

    if frame is None:
        return "Error al leer imagen"

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = detector.detect(mp_image)

    if result.hand_landmarks:
        for hand_landmarks in result.hand_landmarks:
            raw = []
            for lm in hand_landmarks:
                raw.extend([lm.x, lm.y, lm.z])
            features = normalize_landmarks(raw)
            pred = model.predict([features])
            return str(pred[0])

    return "No hand"


@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse(request=request, name="index.html")


@app.post("/predict")
def predict(data: FrameData):
    print("Recibido frame", len(data.image), "bytes")
    return {"gesture": process_frame(data.image)}


@app.websocket("/ws")
async def websocket_predict(websocket: WebSocket):
    await websocket.accept()
    try:
        while True:
            image_b64 = await websocket.receive_text()
            gesture = await run_in_threadpool(process_frame, image_b64)
            await websocket.send_text(gesture)
    except WebSocketDisconnect:
        pass
    except Exception as e:
        await websocket.send_text("No hand")
