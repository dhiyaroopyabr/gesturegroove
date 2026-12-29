import { FilesetResolver, HandLandmarker } from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.35/vision_bundle.mjs";

const EDGES = [[0,1],[1,2],[2,3],[3,4],[0,5],[5,6],[6,7],[7,8],[5,9],[9,10],[10,11],[11,12],[9,13],[13,14],[14,15],[15,16],[13,17],[17,18],[18,19],[19,20],[0,17]];

export async function startCamera({ video, canvas, onFrame, onSwipe, onError }) {
  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 960 }, height: { ideal: 540 }, facingMode: "user" },
      audio: false,
    });
    video.srcObject = stream;
    await video.play();
    const wasm = await FilesetResolver.forVisionTasks(
      "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.35/wasm"
    );
    const detector = await HandLandmarker.createFromOptions(wasm, {
      baseOptions: { modelAssetPath: "/api/hand-model" },
      runningMode: "VIDEO",
      numHands: 1,
      minHandDetectionConfidence: 0.65,
      minHandPresenceConfidence: 0.55,
      minTrackingConfidence: 0.5,
    });
    const ctx = canvas.getContext("2d");
    let lastTime = -1;
    let swipePoints = [];
    let swipeCooldownUntil = 0;
    const loop = () => {
      if (video.readyState >= HTMLMediaElement.HAVE_CURRENT_DATA && video.currentTime !== lastTime) {
        lastTime = video.currentTime;
        const result = detector.detectForVideo(video, performance.now());
        const hand = result.landmarks?.[0];
        canvas.width = video.videoWidth || 960;
        canvas.height = video.videoHeight || 540;
        ctx.clearRect(0, 0, canvas.width, canvas.height);
        if (hand) {
          ctx.lineWidth = Math.max(2, canvas.width / 480);
          ctx.strokeStyle = "#aef27b";
          ctx.fillStyle = "#e6ffd5";
          for (const [a, b] of EDGES) {
            ctx.beginPath(); ctx.moveTo(hand[a].x * canvas.width, hand[a].y * canvas.height);
            ctx.lineTo(hand[b].x * canvas.width, hand[b].y * canvas.height); ctx.stroke();
          }
          for (const point of hand) {
            ctx.beginPath(); ctx.arc(point.x * canvas.width, point.y * canvas.height, Math.max(3, canvas.width / 180), 0, Math.PI * 2); ctx.fill();
          }
          // Match the mirrored camera preview and the landmark convention used by local training.
          const points = hand.map(p => [1 - p.x, p.y, p.z]);
          onFrame(points, result.handedness?.[0]?.[0]?.categoryName || "Unknown");
          const now = performance.now();
          const palm = [0, 5, 9, 13, 17].reduce((sum, i) => sum + (1 - hand[i].x), 0) / 5;
          const vertical = [0, 5, 9, 13, 17].reduce((sum, i) => sum + hand[i].y, 0) / 5;
          swipePoints.push({ x: palm, y: vertical, t: now });
          swipePoints = swipePoints.filter(point => now - point.t <= 500);
          if (now >= swipeCooldownUntil && swipePoints.length >= 4) {
            const first = swipePoints[0], dx = palm - first.x, dy = vertical - first.y;
            if (now - first.t >= 150 && dx < -0.15 && Math.abs(dy) < 0.22) {
              onSwipe(); swipeCooldownUntil = now + 1200; swipePoints = [];
            }
          }
        } else {
          swipePoints = [];
          onFrame(null, null);
        }
      }
      requestAnimationFrame(loop);
    };
    requestAnimationFrame(loop);
    return () => { detector.close(); stream.getTracks().forEach(track => track.stop()); };
  } catch (error) {
    stream?.getTracks().forEach(track => track.stop());
    onError(error);
    throw error;
  }
}
