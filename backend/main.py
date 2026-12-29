from __future__ import annotations

import asyncio
import csv
import os
import threading
import time
import urllib.request
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from dotenv import load_dotenv
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from .gestures import MODEL_PATH, load_model, normalize_landmarks, train_model
from .spotify import SpotifyClient

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data" / "datasets" / "gestures.csv"
load_dotenv(ROOT / ".env")
app = FastAPI(title="GestureGroove API", version="1.0.0", description="Webcam hand gesture recognition and Spotify playback controls")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
spotify = SpotifyClient()
model = load_model()
HAND_MODEL_PATH = ROOT / "data" / "models" / "hand_landmarker.task"

def ensure_hand_model() -> Path:
    if HAND_MODEL_PATH.exists():
        return HAND_MODEL_PATH
    HAND_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    url = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
           "hand_landmarker/float16/1/hand_landmarker.task")
    temp_path = HAND_MODEL_PATH.with_suffix(".task.download")
    try:
        urllib.request.urlretrieve(url, temp_path)
        temp_path.replace(HAND_MODEL_PATH)
    except Exception as exc:
        temp_path.unlink(missing_ok=True)
        raise RuntimeError(f"Could not download the MediaPipe hand model: {exc}")
    return HAND_MODEL_PATH

def training_enabled_for(request: Request) -> bool:
    """Trainer endpoints are local-only even if a deployment is misconfigured."""
    if os.getenv("ENABLE_TRAINING_TOOLS", "false").lower() != "true":
        return False
    loopback_clients = {"127.0.0.1", "::1", "localhost"}
    return bool(request.client and request.client.host in loopback_clients
                and request.url.hostname in loopback_clients)

class PredictRequest(BaseModel):
    landmarks: list[list[float]] = Field(..., min_length=21, max_length=21)

class ControlRequest(BaseModel):
    gesture: str
    action: Literal["play_pause", "like", "next", "previous", "mute"]

class SampleRequest(BaseModel):
    label: str = Field(..., min_length=1, max_length=40, pattern=r"^[a-zA-Z0-9_-]+$")
    landmarks: list[list[float]] = Field(..., min_length=21, max_length=21)

class Camera:
    def __init__(self):
        self.cap = None
        self.lock = threading.Lock()
        self.hands = None
        self.mp = None
        self.hand_api = None
        self.last_error = None
        self.last_timestamp_ms = 0
        self.latest = {"gesture": "No hand", "confidence": 0.0, "metadata": {"hand_detected": False}}
        self.last_action = 0.0
        self.last_gesture = ""
        self.muted = False

    def _open(self):
        if self.cap is None or not self.cap.isOpened():
            self.cap = cv2.VideoCapture(int(os.getenv("CAMERA_INDEX", "0")))
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 540)
        return self.cap.isOpened()

    def _hands(self):
        if self.hands is None:
            try:
                import mediapipe as mp
                self.mp = mp
                if hasattr(mp, "solutions"):
                    self.hand_api = "solutions"
                    self.hands = mp.solutions.hands.Hands(static_image_mode=False, max_num_hands=1,
                        min_detection_confidence=0.65, min_tracking_confidence=0.55)
                else:
                    # MediaPipe 0.10.30+ removed the legacy mp.solutions API.
                    # The Tasks API needs a local .task model asset.
                    from mediapipe.tasks import python
                    from mediapipe.tasks.python import vision
                    model_path = ensure_hand_model()
                    options = vision.HandLandmarkerOptions(
                        base_options=python.BaseOptions(model_asset_path=str(model_path)),
                        running_mode=vision.RunningMode.VIDEO,
                        num_hands=1,
                        min_hand_detection_confidence=0.65,
                        min_hand_presence_confidence=0.5,
                        min_tracking_confidence=0.55,
                    )
                    self.hands = vision.HandLandmarker.create_from_options(options)
                    self.hand_api = "tasks"
            except Exception as exc:
                raise RuntimeError(f"MediaPipe could not initialize: {exc}")
        return self.hands

    @staticmethod
    def _draw_task_landmarks(frame, hand):
        """Draw the standard 21 point hand skeleton without legacy drawing_utils."""
        height, width = frame.shape[:2]
        points = [(int(p.x * width), int(p.y * height)) for p in hand]
        edges = ((0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),(5,9),
                 (9,10),(10,11),(11,12),(9,13),(13,14),(14,15),(15,16),
                 (13,17),(17,18),(18,19),(19,20),(0,17))
        for a, b in edges:
            cv2.line(frame, points[a], points[b], (82, 239, 180), 2, cv2.LINE_AA)
        for point in points:
            cv2.circle(frame, point, 3, (174, 242, 123), -1, cv2.LINE_AA)

    def read(self):
        with self.lock:
            if not self._open(): return None
            ok, frame = self.cap.read()
            if not ok: return None
            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            detector = self._hands()
            if self.hand_api == "solutions":
                result = detector.process(rgb)
                detected_hands = result.multi_hand_landmarks or []
                hand = detected_hands[0] if detected_hands else None
                points = hand.landmark if hand else None
                handedness = result.multi_handedness[0].classification[0].label if hand and result.multi_handedness else "Unknown"
            else:
                image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb)
                self.last_timestamp_ms = max(self.last_timestamp_ms + 1, int(time.monotonic() * 1000))
                result = detector.detect_for_video(image, self.last_timestamp_ms)
                detected_hands = result.hand_landmarks or []
                hand = detected_hands[0] if detected_hands else None
                points = hand
                handedness = "Unknown"
                if hand and result.handedness and result.handedness[0]:
                    handedness = result.handedness[0][0].category_name
            if hand:
                pts = [[p.x, p.y, p.z] for p in points]
                features = normalize_landmarks(pts)
                conf = 0.0; gesture = "Collect samples"
                if model is not None:
                    probs = model.predict_proba([features])[0]
                    idx = int(np.argmax(probs)); conf = float(probs[idx]); gesture = str(model.classes_[idx])
                self.latest = {"gesture": gesture, "confidence": round(conf, 3),
                               "metadata": {"hand_detected": True, "landmark_count": 21, "handedness": handedness}, "landmarks": pts}
                if self.hand_api == "solutions":
                    self.mp.solutions.drawing_utils.draw_landmarks(frame, hand, self.mp.solutions.hands.HAND_CONNECTIONS)
                else:
                    self._draw_task_landmarks(frame, hand)
            else:
                self.latest = {"gesture": "No hand", "confidence": 0.0, "metadata": {"hand_detected": False}}
            self.last_error = None
            return frame


camera = Camera()

@app.get("/api/health")
def health(request: Request):
    return {"status": "ok", "model_ready": model is not None, "spotify_configured": spotify.configured,
            "training_enabled": training_enabled_for(request),
            "model_path": str(MODEL_PATH.name)}

@app.get("/api/config")
def app_config(request: Request):
    return {"spotify_client_id": spotify.client_id,
            "spotify_redirect_uri": spotify.redirect_uri,
            "training_enabled": training_enabled_for(request)}

@app.get("/api/hand-model")
def hand_model_asset():
    try:
        return FileResponse(ensure_hand_model(), media_type="application/octet-stream", filename="hand_landmarker.task",
                            headers={"Cache-Control": "public, max-age=86400"})
    except RuntimeError as exc:
        raise HTTPException(503, str(exc))

@app.post("/predict")
def predict(payload: PredictRequest):
    try: features = normalize_landmarks(payload.landmarks)
    except ValueError as exc: raise HTTPException(422, str(exc))
    if model is None:
        return {"gesture": "untrained", "confidence": 0.0, "metadata": {"hand_detected": True, "landmark_count": 21, "model_ready": False}}
    probs = model.predict_proba([features])[0]; idx = int(np.argmax(probs))
    return {"gesture": str(model.classes_[idx]), "confidence": round(float(probs[idx]), 4),
            "metadata": {"hand_detected": True, "landmark_count": 21, "model_ready": True}}

@app.post("/control")
def control(payload: ControlRequest, authorization: str | None = Header(default=None)):
    try:
        current = spotify.action(payload.action, bearer_token(authorization))
        return {"status": "ok", "gesture": payload.gesture, "action": payload.action, "current_track": current}
    except PermissionError as exc: raise HTTPException(401, str(exc))
    except (ValueError, RuntimeError) as exc: raise HTTPException(400, str(exc))
    except Exception as exc: raise HTTPException(502, str(exc))

@app.post("/api/dataset/sample")
def save_sample(payload: SampleRequest, request: Request):
    if not training_enabled_for(request):
        raise HTTPException(403, "Training is available only from the local trainer")
    try: features = normalize_landmarks(payload.landmarks)
    except ValueError as exc: raise HTTPException(422, str(exc))
    DATASET.parent.mkdir(parents=True, exist_ok=True)
    new_file = not DATASET.exists()
    with DATASET.open("a", newline="") as f:
        writer = csv.writer(f)
        if new_file: writer.writerow(["label"] + [f"f{i}" for i in range(63)])
        writer.writerow([payload.label] + features)
    return {"status": "saved", "label": payload.label}

@app.get("/api/dataset/stats")
def dataset_stats():
    counts = {}
    if DATASET.exists():
        with DATASET.open() as f:
            for row in csv.DictReader(f): counts[row["label"]] = counts.get(row["label"], 0) + 1
    return {"samples": sum(counts.values()), "labels": counts, "model_ready": model is not None}

@app.post("/api/train")
def train(request: Request):
    global model
    if not training_enabled_for(request):
        raise HTTPException(403, "Training is available only from the local trainer")
    try: result = train_model(DATASET)
    except ValueError as exc: raise HTTPException(400, str(exc))
    model = load_model()
    return {"status": "trained", **result}

@app.get("/api/camera/status")
def camera_status():
    return {**{k: v for k, v in camera.latest.items() if k != "landmarks"}, "camera_error": camera.last_error}

@app.get("/api/camera/landmarks")
def camera_landmarks():
    return {"landmarks": camera.latest.get("landmarks"), "hand_detected": camera.latest["metadata"]["hand_detected"]}

@app.get("/video_feed")
def video_feed():
    def frames():
        while True:
            try:
                frame = camera.read()
            except Exception as exc:
                camera.last_error = str(exc)
                frame = None
            if frame is None:
                canvas = np.zeros((540, 960, 3), dtype=np.uint8)
                message = (camera.last_error or "CAMERA UNAVAILABLE - check permission / CAMERA_INDEX")[:90]
                cv2.putText(canvas, message, (25, 270), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 190, 80), 2)
                frame = canvas
            status = camera.latest
            cv2.rectangle(frame, (0, 0), (frame.shape[1], 44), (18, 22, 32), -1)
            cv2.putText(frame, f"{status['gesture'].replace('_', ' ').upper()}  {status['confidence']:.0%}", (18, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (82, 239, 180), 2)
            ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
            if ok: yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buf.tobytes() + b"\r\n"
            time.sleep(0.035)
    return StreamingResponse(frames(), media_type="multipart/x-mixed-replace; boundary=frame")

@app.get("/api/spotify/status")
def spotify_status(authorization: str | None = Header(default=None)):
    try: return {"connected": True, **spotify.current_track(bearer_token(authorization))}
    except PermissionError as exc: raise HTTPException(401, str(exc))
    except RuntimeError as exc: raise HTTPException(502, str(exc))

def bearer_token(authorization: str | None) -> str:
    if not authorization or not authorization.lower().startswith("bearer "):
        raise PermissionError("Connect your Spotify account first")
    return authorization[7:].strip()

@app.get("/auth/callback")
def pkce_callback_page():
    # The browser completes Spotify's PKCE callback; no user token is kept by the server.
    return FileResponse(ROOT / "frontend" / "index.html")

from fastapi.staticfiles import StaticFiles
app.mount("/", StaticFiles(directory=ROOT / "frontend", html=True), name="frontend")
