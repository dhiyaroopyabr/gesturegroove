import { startCamera } from "./camera.js";

const $ = id => document.getElementById(id);
const LABELS = { open_palm: "Open palm", thumbs_up: "Thumbs up", two_fingers: "Two fingers", pinch: "Pinch" };
const ACTIONS = { open_palm: "play_pause", thumbs_up: "like", two_fingers: "next", pinch: "mute" };
const trainerMode = new URLSearchParams(location.search).get("mode") === "trainer";
let config = null, latestLandmarks = null, cameraStarted = false;
let lastTriggeredGesture = null, lastActionAt = 0, lastPredictionAt = 0, motionGestureUntil = 0, tokenData = readTokens(), lastTrackId = null;
let localFiles = [], localUrls = [], localIndex = 0, localLiked = false;
const localAudio = $("localAudio");
const hasLocalPlaylist = () => localFiles.length > 0;

function readTokens() { try { return JSON.parse(sessionStorage.getItem("gg_spotify_tokens") || "null"); } catch { return null; } }
function saveTokens(value) { tokenData = value; if (value) sessionStorage.setItem("gg_spotify_tokens", JSON.stringify(value)); else sessionStorage.removeItem("gg_spotify_tokens"); }
function toast(message, bad = false) {
  const node = $("toast"); node.textContent = message; node.style.borderColor = bad ? "#704238" : ""; node.style.color = bad ? "#ffd3c7" : "";
  node.classList.add("show"); clearTimeout(toast.timer); toast.timer = setTimeout(() => node.classList.remove("show"), 3400);
}
async function api(path, options = {}) {
  const res = await fetch(path, { ...options, headers: { ...(options.body ? { "Content-Type": "application/json" } : {}), ...(options.headers || {}) } });
  let data = {}; try { data = await res.json(); } catch {}
  if (!res.ok) throw new Error(data.detail || data.error || `Request failed (${res.status})`);
  return data;
}
function fmt(ms) { const s = Math.max(0, Math.floor((ms || 0) / 1000)); return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`; }
function randomText(bytes = 48) { const data = crypto.getRandomValues(new Uint8Array(bytes)); return [...data].map(v => v.toString(16).padStart(2, "0")).join(""); }
function base64url(bytes) { return btoa(String.fromCharCode(...new Uint8Array(bytes))).replaceAll("+", "-").replaceAll("/", "_").replace(/=+$/, ""); }

async function spotifyLogin() {
  if (tokenData) { saveTokens(null); renderDisconnected(); toast("Spotify disconnected from this browser"); return; }
  if (!config?.spotify_client_id) { toast("Add SPOTIFY_CLIENT_ID to .env, then restart the app", true); return; }
  const verifier = randomText(48), state = randomText(24);
  const digest = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(verifier));
  const challenge = base64url(digest);
  sessionStorage.setItem("gg_spotify_verifier", verifier); sessionStorage.setItem("gg_spotify_state", state);
  const query = new URLSearchParams({ client_id: config.spotify_client_id, response_type: "code", redirect_uri: config.spotify_redirect_uri,
    scope: "user-read-playback-state user-modify-playback-state user-library-modify", state, code_challenge_method: "S256", code_challenge: challenge });
  window.location.assign(`https://accounts.spotify.com/authorize?${query}`);
}
async function completeSpotifyCallback() {
  const query = new URLSearchParams(location.search), code = query.get("code"), state = query.get("state");
  if (query.has("error")) { history.replaceState({}, "", location.pathname); toast(`Spotify sign-in cancelled: ${query.get("error")}`, true); return; }
  if (!code) return;
  const verifier = sessionStorage.getItem("gg_spotify_verifier"), expectedState = sessionStorage.getItem("gg_spotify_state");
  history.replaceState({}, "", location.pathname);
  if (!verifier || !state || state !== expectedState) { toast("Spotify sign-in state did not match. Please connect again.", true); return; }
  const body = new URLSearchParams({ client_id: config.spotify_client_id, grant_type: "authorization_code", code,
    redirect_uri: config.spotify_redirect_uri, code_verifier: verifier });
  sessionStorage.removeItem("gg_spotify_verifier"); sessionStorage.removeItem("gg_spotify_state");
  const response = await fetch("https://accounts.spotify.com/api/token", { method: "POST", headers: { "Content-Type": "application/x-www-form-urlencoded" }, body });
  const data = await response.json(); if (!response.ok) throw new Error(data.error_description || data.error || "Spotify token exchange failed");
  saveTokens({ ...data, expires_at: Date.now() + data.expires_in * 1000 }); toast("Spotify connected to this browser");
}
async function validAccessToken() {
  if (!tokenData?.access_token) return null;
  if (tokenData.expires_at > Date.now() + 45000) return tokenData.access_token;
  if (!tokenData.refresh_token) { saveTokens(null); throw new Error("Spotify session expired. Connect again."); }
  const body = new URLSearchParams({ client_id: config.spotify_client_id, grant_type: "refresh_token", refresh_token: tokenData.refresh_token });
  const response = await fetch("https://accounts.spotify.com/api/token", { method: "POST", headers: { "Content-Type": "application/x-www-form-urlencoded" }, body });
  const data = await response.json(); if (!response.ok) { saveTokens(null); throw new Error("Spotify session expired. Please connect again."); }
  saveTokens({ ...data, refresh_token: data.refresh_token || tokenData.refresh_token, expires_at: Date.now() + data.expires_in * 1000 });
  return tokenData.access_token;
}
function authHeaders(token) { return { Authorization: `Bearer ${token}` }; }
function renderDisconnected() {
  if (hasLocalPlaylist()) { renderLocalTrack(); return; }
  $("connectLabel").textContent = "Connect Spotify"; $("connectBtn").classList.remove("is-connected"); $("connectNote").style.display = "block";
  $("soundWave").classList.remove("playing"); $("trackContent").innerHTML = '<div class="album-placeholder"><span>♫</span><i></i></div><div class="track-info"><div class="track-title">A quiet moment</div><div class="track-artist">Connect Spotify to begin</div></div>';
  $("progressBar").style.width = "0%"; $("elapsed").textContent = "0:00"; $("remaining").textContent = "0:00";
}
function updateLocalProgress() {
  const duration = Number.isFinite(localAudio.duration) ? localAudio.duration : 0, current = localAudio.currentTime || 0;
  $("progressBar").style.width = `${duration ? Math.min(100, current / duration * 100) : 0}%`;
  $("elapsed").textContent = fmt(current * 1000); $("remaining").textContent = fmt(duration * 1000);
}
function renderLocalTrack() {
  if (!hasLocalPlaylist()) return;
  const file = localFiles[localIndex], track = $("trackContent");
  track.innerHTML = '<div class="album-placeholder"><span>♫</span><i></i></div><div class="track-info"><div class="track-title"></div><div class="track-artist"></div></div>';
  track.querySelector(".track-title").textContent = file.name.replace(/\.[^.]+$/, "") || file.name;
  track.querySelector(".track-artist").textContent = `Local file · ${localIndex + 1} of ${localFiles.length}`;
  $("connectNote").style.display = "block";
  $("connectNote").innerHTML = '<span>♫</span> Playing from this device · files stay in your browser';
  $("playButton").textContent = localAudio.paused ? "▶" : "Ⅱ";
  $("soundWave").classList.toggle("playing", !localAudio.paused);
  $("likeButton").textContent = localLiked ? "♥" : "♡";
  $("likeButton").classList.toggle("is-liked", localLiked);
  $("muteButton").textContent = localAudio.muted ? "×" : "⌁";
  updateLocalProgress();
}
async function playLocalTrack(index, autoplay = true) {
  if (!hasLocalPlaylist()) return;
  localIndex = (index + localFiles.length) % localFiles.length; localLiked = false;
  localAudio.src = localUrls[localIndex]; localAudio.load(); renderLocalTrack();
  if (autoplay) { try { await localAudio.play(); } catch { toast("Press Play to start this local file", true); } }
  renderLocalTrack();
}
async function runLocalAction(action) {
  if (action === "play_pause") {
    if (localAudio.paused) { try { await localAudio.play(); } catch { toast("Choose a local audio file first", true); return; } }
    else localAudio.pause();
  } else if (action === "next") await playLocalTrack(localIndex + 1);
  else if (action === "previous") {
    if (localAudio.currentTime > 3) localAudio.currentTime = 0;
    else await playLocalTrack(localIndex - 1);
  } else if (action === "like") {
    localLiked = !localLiked; toast(localLiked ? "Liked for this browser session" : "Like removed");
  } else if (action === "mute") {
    localAudio.muted = !localAudio.muted; toast(localAudio.muted ? "Local audio muted" : "Local audio unmuted");
  }
  renderLocalTrack();
}
function renderTrack(data) {
  $("connectLabel").textContent = "Spotify connected · Disconnect"; $("connectBtn").classList.add("is-connected"); $("connectNote").style.display = "none";
  $("soundWave").classList.toggle("playing", !!data.is_playing); $("playButton").textContent = data.is_playing ? "Ⅱ" : "▶";
  const track = data.track;
  if (!track) { $("trackContent").innerHTML = '<div class="album-placeholder"><span>♫</span><i></i></div><div class="track-info"><div class="track-title">Nothing playing</div><div class="track-artist">Start Spotify on an available device</div></div>'; return; }
  if (track.id !== lastTrackId) {
    lastTrackId = track.id;
    const art = track.image ? `<img src="${track.image}" alt="Album artwork">` : '<span>♫</span><i></i>';
    $("trackContent").innerHTML = `<div class="album-placeholder">${art}</div><div class="track-info"><div class="track-title"></div><div class="track-artist"></div></div>`;
    $("trackContent").querySelector(".track-title").textContent = track.name;
    $("trackContent").querySelector(".track-artist").textContent = `${track.artists.join(", ")} · ${track.album}`;
  }
  const pct = track.duration_ms ? Math.min(100, track.progress_ms / track.duration_ms * 100) : 0;
  $("progressBar").style.width = `${pct}%`; $("elapsed").textContent = fmt(track.progress_ms); $("remaining").textContent = fmt(track.duration_ms);
}
async function refreshSpotify() {
  if (!tokenData) return;
  try { const token = await validAccessToken(); renderTrack(await api("/api/spotify/status", { headers: authHeaders(token) })); }
  catch (error) { if (error.message.includes("401")) saveTokens(null); toast(error.message, true); }
}
async function sendAction(action, gesture = "manual") {
  if (hasLocalPlaylist()) { await runLocalAction(action); return; }
  const token = await validAccessToken(); if (!token) { toast("Connect Spotify to control playback", true); return; }
  try {
    const result = await api("/control", { method: "POST", headers: authHeaders(token), body: JSON.stringify({ gesture, action }) });
    renderTrack({ connected: true, ...result.current_track });
    toast(`${action.replaceAll("_", " ")} sent to Spotify`);
  } catch (error) { toast(error.message, true); }
}
function setGesture(name, confidence = 0) {
  $("gestureName").textContent = (name || "No hand").replaceAll("_", " ");
  $("confidence").textContent = `${Math.round(confidence * 100)}%`; $("confidenceBar").style.width = `${Math.round(confidence * 100)}%`;
  $("handState").textContent = name ? "Hand detected · tracking" : "Searching for hand";
}
async function predict(points) {
  const now = performance.now(); if (now - lastPredictionAt < 130) return; lastPredictionAt = now;
  try {
    const result = await api("/predict", { method: "POST", body: JSON.stringify({ landmarks: points }) });
    if (performance.now() > motionGestureUntil) setGesture(result.gesture, result.confidence);
    if (result.metadata?.model_ready && result.confidence >= 0.80 && ACTIONS[result.gesture] && (tokenData || hasLocalPlaylist()) &&
        result.gesture !== lastTriggeredGesture && performance.now() - lastActionAt >= 1200) {
      lastTriggeredGesture = result.gesture; lastActionAt = performance.now();
      void sendAction(ACTIONS[result.gesture], result.gesture);
    }
  } catch (error) { $("handState").textContent = error.message; }
}
async function startBrowserCamera() {
  const button = $("startCameraBtn"); button.disabled = true; button.textContent = "Starting camera…";
  $("cameraLabel").textContent = "Starting"; $("cameraDot").classList.remove("active");
  $("videoHint").classList.add("loading");
  try {
    await startCamera({ video: $("cameraVideo"), canvas: $("landmarkCanvas"),
      onFrame: (points) => {
        if (!points) { latestLandmarks = null; lastTriggeredGesture = null; setGesture("No hand"); return; }
        latestLandmarks = points; void predict(points);
      },
      onSwipe: () => {
        motionGestureUntil = performance.now() + 900; setGesture("swipe_left", 1);
        if ((tokenData || hasLocalPlaylist()) && lastTriggeredGesture !== "swipe_left" && performance.now() - lastActionAt >= 1200) {
          lastTriggeredGesture = "swipe_left"; lastActionAt = performance.now(); void sendAction("previous", "swipe_left");
        } else if (!tokenData && !hasLocalPlaylist()) toast("Swipe left detected · choose local files or connect Spotify");
      },
      onError: error => { $("cameraLabel").textContent = "Camera error"; $("videoHint").classList.remove("loading"); $("videoHint").innerHTML = `<span>Camera error</span><small></small><button id="startCameraBtn" class="capture-btn">Try again</button>`; $("videoHint").querySelector("small").textContent = error.message; $("startCameraBtn").addEventListener("click", startBrowserCamera); }
    });
    cameraStarted = true; $("cameraLabel").textContent = "Live · on device"; $("cameraDot").classList.add("active"); $("videoHint").style.display = "none"; $("systemText").textContent = "Camera live · processing on device";
  } catch { button.disabled = false; button.textContent = "Enable camera ↗"; }
}
function clock() { $("clock").textContent = new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", hour12: false }); }
function updateDataset(ds) {
  $("sampleTotal").textContent = ds.samples;
  const rows = Object.entries(ds.labels || {});
  $("datasetRows").innerHTML = rows.length ? rows.map(([label, count]) => `<div class="dataset-row"><i></i><span>${LABELS[label] || label}</span><span>${count} samples</span></div>`).join("") : '<div class="empty-data">No samples yet. Choose a static pose and capture it.</div>';
  const trainable = rows.length >= 2 && rows.every(([, count]) => count >= 2);
  $("trainBtn").disabled = !trainable;
  $("trainDescription").textContent = trainable ? "Your local samples are ready for a Random Forest fit." : "Capture at least two samples for each of two static gesture labels.";
  $("trainHeadline").textContent = ds.model_ready ? "Model is active" : trainable ? "Dataset is ready" : "Ready when you are";
}
async function refresh() {
  try {
    const health = await api("/api/health");
    $("modelText").textContent = health.model_ready ? "Random forest · ready" : "Model not trained";
    $("modeLabel").textContent = trainerMode && health.training_enabled ? "Local trainer" : "Visitor mode";
    if (health.training_enabled) {
      const modeToggle = $("modeToggle"); modeToggle.style.display = "inline";
      modeToggle.href = trainerMode ? "/" : "/?mode=trainer";
      modeToggle.textContent = trainerMode ? "Visitor preview ↗" : "Local trainer ↗";
    } else $("modeToggle").style.display = "none";
    if (!cameraStarted) { $("systemText").textContent = health.model_ready ? "Model ready · camera off" : "Ready for camera"; }
    $("systemDot").style.background = health.model_ready ? "var(--green2)" : "#8fbd79";
    if (!health.training_enabled || !trainerMode) $("trainingSection").style.display = "none";
    else { $("trainingSection").style.display = "block"; updateDataset(await api("/api/dataset/stats")); }
    if (hasLocalPlaylist()) renderLocalTrack(); else if (tokenData) await refreshSpotify(); else renderDisconnected();
  } catch { $("systemText").textContent = "API unavailable"; }
}

$("connectBtn").addEventListener("click", () => spotifyLogin().catch(error => toast(error.message, true)));
$("localFilesBtn").addEventListener("click", () => $("localFilesInput").click());
$("localFilesInput").addEventListener("change", event => {
  for (const url of localUrls) URL.revokeObjectURL(url);
  localFiles = [...(event.target.files || [])].filter(file => file.type.startsWith("audio/") || /\.(mp3|wav|ogg|oga|m4a|aac|flac|opus)$/i.test(file.name));
  event.target.value = "";
  localUrls = localFiles.map(file => URL.createObjectURL(file)); localIndex = 0; localLiked = false;
  if (!localFiles.length) { toast("Choose one or more audio files", true); return; }
  $("localFilesBtn").textContent = `♫ Local files (${localFiles.length})`;
  void playLocalTrack(0); toast(`${localFiles.length} local file${localFiles.length === 1 ? "" : "s"} ready`);
});
localAudio.addEventListener("timeupdate", updateLocalProgress);
localAudio.addEventListener("loadedmetadata", updateLocalProgress);
localAudio.addEventListener("play", renderLocalTrack);
localAudio.addEventListener("pause", renderLocalTrack);
localAudio.addEventListener("ended", () => { if (localFiles.length > 1) void playLocalTrack(localIndex + 1); else renderLocalTrack(); });
$("startCameraBtn").addEventListener("click", startBrowserCamera);
document.querySelectorAll("[data-action]").forEach(button => button.addEventListener("click", () => sendAction(button.dataset.action)));
$("captureBtn").addEventListener("click", async () => {
  if (!latestLandmarks) { toast("Show your hand in the camera frame first", true); return; }
  const label = $("labelSelect").value;
  try { await api("/api/dataset/sample", { method: "POST", body: JSON.stringify({ label, landmarks: latestLandmarks }) });
    $("captureHint").textContent = `Captured ${LABELS[label]} · vary hand angle and distance for stronger training.`;
    toast(`${LABELS[label]} sample captured`); await refresh();
  } catch (error) { toast(error.message, true); }
});
$("trainBtn").addEventListener("click", async () => {
  const button = $("trainBtn"); button.disabled = true; button.textContent = "Training…";
  try { const result = await api("/api/train", { method: "POST" });
    $("accuracyLine").textContent = `Held-out accuracy ${Math.round(result.accuracy * 100)}% · ${result.samples} local samples`;
    toast(`Local model trained · ${Math.round(result.accuracy * 100)}% held-out accuracy`); await refresh();
  } catch (error) { toast(error.message, true); }
  finally { button.innerHTML = 'Train model <span>↗</span>'; await refresh(); }
});

async function boot() {
  clock(); setInterval(clock, 30000);
  try {
    config = await api("/api/config");
    await completeSpotifyCallback();
    if (!config.spotify_client_id) $("connectLabel").textContent = "Set up Spotify";
    await refresh(); setInterval(refresh, 3000);
  } catch (error) { toast(error.message, true); }
}
boot();
