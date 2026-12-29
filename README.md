# GestureGroove

GestureGroove is a browser-camera music controller with local model training. MediaPipe runs in the visitor’s browser and extracts 21 hand landmarks; only the 63 normalized coordinates are sent to FastAPI for inference. The Random Forest is trained on the developer’s machine; the dataset stays local, and only the trained model artifact is deployed for inference. Spotify uses per-browser Authorization Code with PKCE, so each visitor connects their own account and the server does not keep a shared visitor token.

## Features

- Browser webcam with MediaPipe hand skeleton and landmark tracking. Video frames stay in the browser; landmark coordinates are sent to the local API.
- Browser-local audio files and optional Spotify Authorization Code with PKCE. Each browser holds its own short-lived Spotify tokens; the backend does not use one shared Spotify login.
- Visitors can choose audio files from their own device; the files are played in-browser and are never uploaded to the server.
- Swipe-left is detected from motion history; the four static poses use the locally trained Random Forest.
- Wrist-relative, hand-span normalized 21 × (x, y, z) landmark features.
- Record labeled examples from the UI and train a scikit-learn Random Forest.
- `POST /predict` and `POST /control` APIs.
- Gesture mappings: open palm → play/pause; thumbs up → like; two fingers → next; swipe left → previous; pinch → mute/unmute.
- Confidence threshold and cooldown for hands-free playback actions.
- Raw training samples stay local; the trained model artifact can be deployed for visitor inference.

## Quick start

Use Python 3.12 or 3.13; the deployed model was trained with scikit-learn 1.10.0.

```bash
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
cp .env.example .env
uvicorn backend.main:app --reload
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000). This is **Visitor Mode**: choose **Enable camera**, allow webcam access, then choose **Local files** to play songs from your device, or connect Spotify where available. The local file player supports the same gesture controls and keeps chosen files in the browser. For local dataset capture and training, open [http://127.0.0.1:8000/?mode=trainer](http://127.0.0.1:8000/?mode=trainer). That panel appears only when `ENABLE_TRAINING_TOOLS=true`. The visitor’s browser owns the camera; the Python process does not capture visitor video. The first camera start downloads the official Hand Landmarker task model to `data/models/hand_landmarker.task` for serving to browsers.

### Spotify setup

1. Create an app in the [Spotify Developer Dashboard](https://developer.spotify.com/dashboard).
2. Add `http://127.0.0.1:8000/auth/callback` as an allowed Redirect URI.
3. Put the app's Client ID in `.env`. This browser PKCE flow does not use a Client Secret.
4. Restart the server and choose **Connect Spotify**. Sign in and approve playback and library permissions.
5. Start Spotify on an available playback device. Spotify playback endpoints require an active Premium account and active device in supported regions.

For this browser PKCE flow, only the Spotify Client ID is used; never place a Client Secret in frontend code. The browser keeps its own tokens in session storage. Do not commit `.env`.

## Collect and train locally

In local Trainer Mode (`/?mode=trainer`), the **Teach your hands** section is intended for the project owner. It captures landmarks directly from the browser camera and appends only landmark coordinates to the local dataset. For each label, collect at least 2 examples; 15–30 varied samples per gesture is a better starting point. Vary distance, rotation and lighting while keeping the gesture recognizable. Then choose **Train model**. The held-out accuracy and per-class report are returned by the API; with a very small dataset this metric is only a rough signal. Samples append to `data/datasets/gestures.csv` and the model is saved to `data/models/gesture_rf.joblib`.

Swipe left is detected from a rolling history of palm-center positions because it is a movement, not a static pose. The Random Forest trains on open palm, thumbs up, two fingers and pinch. Add samples and evaluate across separate recording sessions before relying on gesture controls.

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

Send the visitor's own access token in `Authorization: Bearer <access_token>`. Supported actions: `play_pause`, `like`, `next`, `previous`, `mute`. Returns `{ "status": "ok", "gesture": ..., "action": ..., "current_track": ... }`.

### Supporting endpoints

- `GET /api/config` — public Client ID, redirect URI and local-training visibility.
- `GET /api/hand-model` — serves the MediaPipe task asset to the browser.

- `GET /api/health` — service, model and training-tool readiness.
- `POST /api/dataset/sample` — save one labeled landmark sample.
- `GET /api/dataset/stats` — count samples by label.
- `POST /api/train` — train and persist the classifier.
- `GET /auth/callback`, `GET /api/spotify/status` — PKCE return page and per-user playback state. PKCE token exchange happens in the browser.

## Project layout

```text
backend/main.py       FastAPI prediction, local dataset/training and Spotify proxy APIs
backend/gestures.py   normalization, training and model loading
backend/spotify.py    stateless Spotify Web API client
frontend/             browser camera, MediaPipe, PKCE and dashboard UI
data/datasets/        locally recorded labeled samples (created at runtime)
data/models/          trained model artifact (created at runtime)
```

## Local training and public deployment

- Keep `ENABLE_TRAINING_TOOLS=true` on your local development server. Set it to `false` on a public deployment: visitors see Visitor Mode, and dataset/train write endpoints reject requests.
- The trained model artifact can be committed/deployed as `data/models/gesture_rf.joblib`; keep `data/datasets/gestures.csv` private and local. Train on your machine, then deploy the model artifact with the API.
- For a hosted site, serve the API and page from the same HTTPS origin, add that exact `/auth/callback` URL to Spotify, and provide the public Client ID as an environment variable.
- Spotify Personal/Development access currently limits an app to five authorized users per Client ID. Wider public access requires the appropriate Spotify access tier. A public website cannot bypass that Spotify limit.
- Swipe detection uses temporal palm movement; tune the threshold for different cameras and hand distances. Validate gestures across multiple recording sessions before relying on automatic playback actions.

## Container deployment

A `Dockerfile` is included for a generic container host. It packages the trained Random Forest artifact but excludes `.env`, the raw `data/datasets/` CSV, and the local training skill. The container defaults to `ENABLE_TRAINING_TOOLS=false`; trainer API writes also require a loopback request and a loopback host, so remote visitors cannot train even if the setting is accidentally changed.

Build locally after training:

```bash
docker build -t gesturegroove .
docker run --rm -p 8000:8000 \
  -e SPOTIFY_CLIENT_ID=your_client_id \
  -e SPOTIFY_REDIRECT_URI=https://your-domain/auth/callback \
  -e ENABLE_TRAINING_TOOLS=false \
  gesturegroove
```

For a hosted service, provide the same environment variables in its settings, use the host's HTTPS domain as `SPOTIFY_REDIRECT_URI`, and add that exact callback to the Spotify Developer Dashboard. Camera use requires the deployed site to be HTTPS. The Spotify Developer app owner must meet Spotify's Premium requirement for Web API requests; without that, Spotify playback calls return 403 even though the site can be deployed.

Without Spotify Premium, deploy and demonstrate local audio mode. Visitors choose their own files; there are no bundled copyrighted tracks or server uploads. The Render blueprint uses its free web-service plan, which may sleep when idle and take time to wake up.
