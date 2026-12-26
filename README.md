# GestureGroove

GestureGroove is a local, webcam based music controller. MediaPipe extracts 21 hand landmarks (using the Tasks API on newer MediaPipe versions), the app normalizes them into 63 features, and a Random Forest trained on your own samples classifies gestures. A FastAPI service exposes inference, dataset, training, camera and Spotify endpoints. The single page dashboard shows the live annotated camera, gesture confidence, playback status and sample collection controls.

## Features

- Live webcam stream with MediaPipe hand skeleton and landmark tracking. The first camera start downloads the official Hand Landmarker task model into `data/models/hand_landmarker.task` if it is not already present.
- Wrist-relative, hand-span normalized 21 × (x, y, z) landmark features.
- Record labeled examples from the UI and train a scikit-learn Random Forest.
- `POST /predict` and `POST /control` APIs.
- Spotify Authorization Code OAuth with refresh token handling.
- Gesture mappings: open palm → play/pause; thumbs up → like; two fingers → next; swipe left → previous; pinch → mute/unmute.
- Confidence threshold and cooldown for hands-free playback actions.
- Dataset and model remain local in `data/`.

## Quick start

Use Python 3.10 or 3.11 for the broadest MediaPipe wheel support.

```bash
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
cp .env.example .env
uvicorn backend.main:app --reload
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000). The webcam is opened by the Python process, so the camera must be attached to the machine running the server. Set `CAMERA_INDEX=1` in `.env` if the default camera is not the right one.

### Spotify setup

1. Create an app in the [Spotify Developer Dashboard](https://developer.spotify.com/dashboard).
2. Add `http://127.0.0.1:8000/auth/callback` as an allowed Redirect URI.
3. Put the app's client ID and client secret in `.env`.
4. Restart the server and choose **Connect Spotify**. Sign in and approve playback and library permissions.
5. Start Spotify on an available playback device. Spotify playback endpoints require an active Premium account and active device in supported regions.

Do not commit `.env`. The OAuth token is held in server memory and is cleared when the process restarts; reconnect after a restart.

## Collect and train

The dashboard's **Teach your hands** section captures landmarks directly from the live camera. For each label, collect at least 2 examples; 15–30 varied samples per gesture is a better starting point. Vary distance, rotation and lighting while keeping the gesture recognizable. Then choose **Train model**. The held-out accuracy and per-class report are returned by the API; with a very small dataset this metric is only a rough signal. Samples append to `data/datasets/gestures.csv` and the model is saved to `data/models/gesture_rf.joblib`.

Swipe left is treated as a learned pose label in this MVP. A stronger project extension is temporal swipe detection using landmark history and wrist velocity, since a swipe is a movement rather than a static hand shape. Add more samples and evaluate across separate recording sessions before relying on gesture controls.

## API

### `POST /predict`

```json
{"landmarks": [[0.4, 0.5, 0.0], "... 20 more [x,y,z] points ..."]}
```

Returns `{ "gesture": "open_palm", "confidence": 0.93, "metadata": {"hand_detected": true, "landmark_count": 21, "model_ready": true} }`. The request must contain 21 numeric coordinate triples. Before training, the gesture is `untrained`.

### `POST /control`

```json
{"gesture":"open_palm", "action":"play_pause"}
```

Supported actions: `play_pause`, `like`, `next`, `previous`, `mute`. Returns `{ "status": "ok", "gesture": ..., "action": ..., "current_track": ... }`.

### Supporting endpoints

- `GET /api/health` — service, model and Spotify readiness.
- `GET /video_feed` — MJPEG webcam feed.
- `GET /api/camera/status` and `GET /api/camera/landmarks` — current inference and hand points.
- `POST /api/dataset/sample` — save one labeled landmark sample.
- `GET /api/dataset/stats` — count samples by label.
- `POST /api/train` — train and persist the classifier.
- `GET /auth/login`, `GET /auth/callback`, `GET /api/spotify/status` — Spotify OAuth and playback state.

## Project layout

```text
backend/main.py       FastAPI, webcam, MediaPipe, API and automatic gesture controls
backend/gestures.py   normalization, training and model loading
backend/spotify.py    OAuth and Spotify Web API client
frontend/             dashboard UI, styles and browser API client
data/datasets/        locally recorded labeled samples (created at runtime)
data/models/          trained model artifact (created at runtime)
```

## Project quality notes

- Camera capture runs server-side through OpenCV; if deploying remotely, run it where the webcam is attached or replace the source with a browser WebRTC stream.
- Keep one user per local server for this MVP: OAuth state and token are in memory, and the shared camera/model are process-wide.
- For a portfolio extension, add temporal gesture windows for swipe, a validation split by capture session, configurable confidence/cooldown, persistent encrypted token storage, and automated tests for normalization and action routing.
