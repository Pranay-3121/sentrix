"""
vision.py — YOLOv8 detection, ByteTrack tracking, heatmap,
            motion gating, zone management, tiled detection,
            LLM count fallback.
"""
import cv2
import numpy as np
from ultralytics import YOLO
import base64
import time
from datetime import datetime
from dotenv import load_dotenv
load_dotenv()

model = YOLO("yolov8s.pt")
# UPDATE: now that torch is confirmed using CUDA (RTX 2050, 4GB VRAM), we've
# moved up from yolov8n -> yolov8s for real-time streams. yolov8s is ~2x
# slower than nano but meaningfully more accurate, and should still run
# comfortably in real-time on a 4GB card. If fps drops noticeably or you
# see CUDA out-of-memory errors, step back down to yolov8n.pt. Going
# straight to yolov8m/l/x for LIVE video on 4GB VRAM risks reintroducing
# the original freezing problem — those remain reserved for the static
# image-upload path (_get_image_model below) where speed doesn't matter.

# Heavier model reserved ONLY for static image uploads (run_detection_tiled),
# where higher accuracy matters more than speed and there's no real-time
# constraint. Loaded lazily on first use so app startup stays fast and you
# don't pay yolov8x's load time/VRAM cost unless someone actually uploads
# an image.
_image_model = None


def _get_image_model() -> YOLO:
    global _image_model
    if _image_model is None:
        _image_model = YOLO("yolov8x.pt")
    return _image_model



DENSITY_THRESHOLDS = {"low": 5, "medium": 15, "high": 30}

heatmap_accumulator = {}
tracker_state       = {}
zones               = {}        # stream_id -> list of zone dicts (0-1000 pct space)
prev_frames         = {}        # stream_id -> prev gray frame for motion detection


def reset_stream_state(stream_id: str):
    """
    FIX: clear ALL leftover per-stream state (motion baseline, tracker,
    heatmap) before a stream/upload starts. Without this, re-uploading a
    file with the same name (e.g. "vid.mp4" -> stream_id "video_vid.mp4")
    reuses a STALE prev_frames entry from a previous run still sitting in
    memory (these dicts are global and never cleared between runs in the
    same Flask process). detect_motion() would then diff the new video's
    first frames against an old unrelated frame, frequently returning
    False even with real motion present, causing process_frame() to be
    skipped for many frames in a row -> frozen/identical feed frame and no
    new analysis being triggered ("only rule-based" / stuck symptom).
    Call this once, right when a stream_id starts (webcam/RTSP/video).
    """
    motion_key = stream_id + "_app"
    prev_frames.pop(motion_key, None)
    tracker_state.pop(stream_id, None)
    heatmap_accumulator.pop(stream_id, None)


# ── Zone helpers ──────────────────────────────────────────────────────────────
def set_zones(stream_id: str, zone_list: list):
    zones[stream_id] = zone_list


def resolve_pts(zone: dict, frame_w: int, frame_h: int) -> list:
    """Convert 0-1000 pct coords to actual pixel coords for this frame size."""
    return [(int(x * frame_w / 1000), int(y * frame_h / 1000))
            for x, y in zone["pts"]]


def point_in_zone(cx: int, cy: int, pixel_pts: list) -> bool:
    if len(pixel_pts) < 3:
        return False
    poly = np.array(pixel_pts, dtype=np.int32)
    return cv2.pointPolygonTest(poly, (float(cx), float(cy)), False) >= 0


def get_zone_violations(cx: int, cy: int, stream_id: str,
                        frame_w: int, frame_h: int) -> list:
    violated = []
    for zone in zones.get(stream_id, []):
        if not zone.get("alert", True):
            continue
        pixel_pts = resolve_pts(zone, frame_w, frame_h)
        if point_in_zone(cx, cy, pixel_pts):
            violated.append(zone["name"])
    return violated


# ── Tracker ───────────────────────────────────────────────────────────────────
class TrackInfo:
    def __init__(self, track_id: int):
        self.id        = track_id
        self.positions = []
        self.first_seen = datetime.now()
        self.last_seen  = datetime.now()
        self.missing    = 0

    @property
    def dwell_seconds(self) -> float:
        return (self.last_seen - self.first_seen).total_seconds()

    @property
    def direction(self) -> str | None:
        if len(self.positions) < 4:
            return None
        dx = self.positions[-1][0] - self.positions[-4][0]
        dy = self.positions[-1][1] - self.positions[-4][1]
        if abs(dx) < 3 and abs(dy) < 3:
            return "stationary"
        angle = np.degrees(np.arctan2(-dy, dx))
        if -45  <= angle < 45:   return "→"
        if 45   <= angle < 135:  return "↑"
        if -135 <= angle < -45:  return "↓"
        return "←"

    def update(self, cx: int, cy: int):
        self.positions.append((cx, cy))
        if len(self.positions) > 60:
            self.positions.pop(0)
        self.last_seen = datetime.now()


class TrackerState:
    def __init__(self):
        self.tracks = {}

    def get_or_create(self, tid: int) -> TrackInfo:
        if tid not in self.tracks:
            self.tracks[tid] = TrackInfo(tid)
        return self.tracks[tid]

    def cleanup(self, active_ids: set, max_missing: int = 30):
        for tid in list(self.tracks.keys()):
            if tid not in active_ids:
                self.tracks[tid].missing += 1
                if self.tracks[tid].missing > max_missing:
                    del self.tracks[tid]
            else:
                self.tracks[tid].missing = 0


# ── Motion detection ──────────────────────────────────────────────────────────
def detect_motion(frame: np.ndarray, stream_id: str,
                  threshold: int = 25, min_area: int = 800) -> bool:
    """Fast frame-diff motion check at 320x180. Returns True if motion detected."""
    gray = cv2.cvtColor(cv2.resize(frame, (320, 180)), cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (9, 9), 0)

    if stream_id not in prev_frames or prev_frames[stream_id] is None:
        prev_frames[stream_id] = gray
        return True

    diff = cv2.absdiff(prev_frames[stream_id], gray)
    prev_frames[stream_id] = gray
    _, thresh = cv2.threshold(diff, threshold, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return sum(cv2.contourArea(c) for c in contours) > min_area


# ── Heatmap ───────────────────────────────────────────────────────────────────
# PERF FIX: timing showed heatmap rendering costing 50-90ms/frame — MORE
# than YOLO inference itself (20-50ms with GPU+yolov8s), making it the
# actual bottleneck, not detection. Root cause: update_heatmap/render_heatmap
# operated on a full-frame-resolution float32 array every frame (e.g. an
# 8MB array for 1920x1080), running cv2.normalize/applyColorMap/addWeighted
# at full res regardless of how few detections existed.
#
# Fix: accumulate the heatmap on a small FIXED internal resolution
# (HEATMAP_RES), then upscale only the final colored overlay back to frame
# size before blending. Visual result is effectively identical (heatmaps
# are inherently blurry/diffuse, so the resolution drop isn't visible) but
# all the per-frame math now runs on a tiny array instead of the full frame.
HEATMAP_RES = (160, 90)  # internal (w, h) — ~54x fewer pixels than 1080p


def update_heatmap(frame_shape: tuple, detections: list,
                   stream_id: str = "default") -> np.ndarray:
    h, w = frame_shape[:2]
    hm_w, hm_h = HEATMAP_RES
    existing = heatmap_accumulator.get(stream_id)
    if existing is None or existing.shape != (hm_h, hm_w):
        heatmap_accumulator[stream_id] = np.zeros((hm_h, hm_w), dtype=np.float32)
    heatmap = heatmap_accumulator[stream_id]
    sx, sy = hm_w / w, hm_h / h
    for (x1, y1, x2, y2) in detections:
        cx = max(0, min(int(((x1 + x2) // 2) * sx), hm_w - 1))
        cy = max(0, min(int(((y1 + y2) // 2) * sy), hm_h - 1))
        cv2.circle(heatmap, (cx, cy), 4, 2.0, -1)  # smaller radius to match scaled-down canvas
    heatmap *= 0.96
    return heatmap


def render_heatmap_overlay(frame: np.ndarray,
                           heatmap: np.ndarray) -> np.ndarray:
    norm    = cv2.normalize(heatmap, None, 0, 255, cv2.NORM_MINMAX)
    colored = cv2.applyColorMap(norm.astype(np.uint8), cv2.COLORMAP_JET)
    # Upscale the small colored overlay UP to frame size (cheap — colored
    # is tiny) instead of computing the heatmap at full resolution.
    colored = cv2.resize(colored, (frame.shape[1], frame.shape[0]),
                         interpolation=cv2.INTER_LINEAR)
    return cv2.addWeighted(frame, 0.7, colored, 0.3, 0)


# ── Anomaly detection ─────────────────────────────────────────────────────────
def detect_anomaly(count: int, history: list) -> tuple[bool, str | None]:
    if not history or len(history) < 8:
        return False, None
    recent = history[-8:]
    avg    = sum(recent) / len(recent)
    if avg == 0:
        return False, None
    if count / avg > 2.2:
        return True, f"Crowd spike ({count} vs {avg:.1f})"
    if count == 0 and avg > 5:
        return True, f"Crowd dispersal (avg {avg:.1f})"
    return False, None


# ── Density label ─────────────────────────────────────────────────────────────
def get_density_label(count: int) -> tuple[str, tuple]:
    if count <= DENSITY_THRESHOLDS["low"]:
        return "Low",      (0, 200, 0)
    elif count <= DENSITY_THRESHOLDS["medium"]:
        return "Medium",   (0, 165, 255)
    elif count <= DENSITY_THRESHOLDS["high"]:
        return "High",     (0, 60, 255)
    else:
        return "Critical", (0, 0, 220)


# ── Detection ─────────────────────────────────────────────────────────────────
def run_detection_tiled(frame: np.ndarray,
                        conf_threshold: float = 0.2) -> list:
    """Tiled 640x640 detection — best for dense crowd images."""
    img_model  = _get_image_model()  # FIX: use yolov8x for accuracy on static images
    h, w       = frame.shape[:2]
    detections = []
    seen       = set()
    tile_size, overlap = 640, 80
    step = tile_size - overlap

    for y in range(0, max(h - overlap, 1), step):
        for x in range(0, max(w - overlap, 1), step):
            x2, y2 = min(x + tile_size, w), min(y + tile_size, h)
            tile   = frame[y:y2, x:x2]
            if tile.shape[0] < 32 or tile.shape[1] < 32:
                continue
            results = img_model(tile, classes=[0], verbose=False, conf=conf_threshold)[0]
            for box in results.boxes:
                if float(box.conf[0]) < conf_threshold:
                    continue
                bx1, by1, bx2, by2 = map(int, box.xyxy[0])
                fx1, fy1 = bx1 + x, by1 + y
                fx2, fy2 = bx2 + x, by2 + y
                key = ((fx1 + fx2) // 50, (fy1 + fy2) // 50)
                if key in seen:
                    continue
                seen.add(key)
                detections.append((fx1, fy1, fx2, fy2))
    return detections


def run_detection_tracked(frame: np.ndarray,
                          conf_threshold: float = 0.3) -> list:
    """Fast tracked detection for video/webcam/RTSP."""
    h, w    = frame.shape[:2]
    small   = cv2.resize(frame, (640, 360))
    scale_x = w / 640
    scale_y = h / 360
    results = model.track(
        small, classes=[0], verbose=False,
        conf=conf_threshold, persist=True,
        tracker="bytetrack.yaml"
    )[0]
    detections = []
    if results.boxes.id is not None:
        for box, tid in zip(results.boxes, results.boxes.id):
            if float(box.conf[0]) < conf_threshold:
                continue
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            detections.append((
                int(x1 * scale_x), int(y1 * scale_y),
                int(x2 * scale_x), int(y2 * scale_y),
                int(tid)
            ))
    else:
        for box in results.boxes:
            if float(box.conf[0]) < conf_threshold:
                continue
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            detections.append((
                int(x1 * scale_x), int(y1 * scale_y),
                int(x2 * scale_x), int(y2 * scale_y), -1
            ))
    return detections


# ── LLM count fallback ────────────────────────────────────────────────────────
def llm_estimate_count(frame: np.ndarray) -> int | None:
    """Ask LLM to estimate crowd count when YOLO returns 0."""
    try:
        import httpx, os, re
        _, buffer = cv2.imencode(".jpg", cv2.resize(frame, (512, 512)),
                                 [cv2.IMWRITE_JPEG_QUALITY, 70])
        img_b64  = base64.b64encode(buffer).decode("utf-8")
        response = httpx.post(
            "https://openrouter.ai/api/v1/chat/completions",
            headers={"Authorization": f"Bearer {os.getenv('OPENROUTER_API_KEY')}",
                     "Content-Type": "application/json"},
            json={"model": os.getenv("MODEL", "openai/gpt-4o-mini"),
                  "max_tokens": 50,
                  "messages": [{"role": "user", "content": [
                      {"type": "image_url",
                       "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}},
                      {"type": "text",
                       "text": "Count the people in this image. You MUST reply with ONLY a single digit number like 500 or 1000. No words."}
                  ]}]},
            timeout=20
        )
        resp_data = response.json()
        text      = resp_data["choices"][0]["message"]["content"].strip().lower()
        print(f"[LLM count] {text}")
        nums = re.findall(r'[0-9]+', text)
        if nums:
            return int(nums[0])
        word_map = {
            "thousands": 1000, "hundreds": 200, "hundred": 100,
            "dozens": 36, "many": 50, "few": 3, "several": 5,
            "crowded": 500, "packed": 500,
        }
        for word, val in word_map.items():
            if word in text:
                return val
        return None
    except Exception as e:
        print(f"[LLM count error] {e}")
        return None


# ── Draw helpers ──────────────────────────────────────────────────────────────
def draw_zones(annotated: np.ndarray, stream_id: str):
    h, w    = annotated.shape[:2]
    overlay = annotated.copy()
    for zone in zones.get(stream_id, []):
        pixel_pts = resolve_pts(zone, w, h)
        pts_arr   = np.array(pixel_pts, dtype=np.int32)
        col       = tuple(zone.get("color", [0, 120, 255]))
        cv2.fillPoly(overlay, [pts_arr], col)
        cv2.polylines(annotated, [pts_arr], True, col, 2)
        cx = int(np.mean([p[0] for p in pixel_pts]))
        cy = int(np.mean([p[1] for p in pixel_pts]))
        cv2.putText(annotated, zone["name"], (cx - 20, cy),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.addWeighted(overlay, 0.25, annotated, 0.75, 0, annotated)


def draw_track(annotated: np.ndarray, track: TrackInfo,
               color: tuple, box: tuple):
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
    pts    = track.positions
    for i in range(1, len(pts)):
        alpha = i / len(pts)
        c     = tuple(int(ch * alpha) for ch in color)
        cv2.line(annotated, pts[i - 1], pts[i], c, 1)
    if len(pts) >= 4:
        dx  = pts[-1][0] - pts[-4][0]
        dy  = pts[-1][1] - pts[-4][1]
        mag = max(1, (dx ** 2 + dy ** 2) ** 0.5)
        if mag > 3:
            ex = int(cx + (dx / mag) * 25)
            ey = int(cy + (dy / mag) * 25)
            cv2.arrowedLine(annotated, (cx, cy), (ex, ey),
                            (0, 255, 255), 2, tipLength=0.4)
    dwell = track.dwell_seconds
    label = f"#{track.id}"
    if dwell > 5:
        label += f" {int(dwell)}s"
    cv2.rectangle(annotated, (x1, y1 - 18),
                  (x1 + len(label) * 8 + 4, y1), (20, 20, 20), -1)
    cv2.putText(annotated, label, (x1 + 2, y1 - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)


def draw_hud(annotated: np.ndarray, count: int, density_label: str,
             color: tuple, is_anomaly: bool, anomaly_msg: str | None,
             count_source: str = "YOLO", zone_alerts: list = None):
    cv2.rectangle(annotated, (0, 0), (340, 110), (10, 10, 10), -1)
    cv2.putText(annotated, f"People: {count} [{count_source}]", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
    cv2.putText(annotated, f"Density: {density_label}", (10, 62),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    cv2.putText(annotated, datetime.now().strftime("%H:%M:%S"), (10, 92),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 180, 180), 1)
    fh       = annotated.shape[0]
    y_offset = fh - 10
    if is_anomaly and anomaly_msg:
        cv2.rectangle(annotated, (0, fh - 40),
                      (annotated.shape[1], fh), (0, 0, 180), -1)
        cv2.putText(annotated, f"ANOMALY: {anomaly_msg}", (10, fh - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        y_offset = fh - 50
    if zone_alerts:
        for zname in set(zone_alerts):
            cv2.rectangle(annotated, (0, y_offset - 25),
                          (annotated.shape[1], y_offset + 5), (0, 0, 150), -1)
            cv2.putText(annotated, f"ZONE BREACH: {zname}", (10, y_offset),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 100, 255), 2)
            y_offset -= 30


# ── Main process functions ────────────────────────────────────────────────────
def process_frame(frame: np.ndarray, show_heatmap: bool = True,
                  stream_id: str = "default", history: list = None,
                  is_image: bool = False) -> tuple:
    if history is None:
        history = []

    h, w         = frame.shape[:2]
    count_source = "YOLO"
    track_data   = []
    all_alerts   = []

    if is_image:
        # Full tiled detection + LLM fallback
        detections = run_detection_tiled(frame, conf_threshold=0.2)
        count      = len(detections)
        if count == 0:
            llm_count = llm_estimate_count(frame)
            if llm_count:
                count        = llm_count
                detections   = []
                count_source = "LLM"
    else:
        # Motion-gated tracked detection
        if stream_id not in tracker_state:
            tracker_state[stream_id] = TrackerState()
        ts  = tracker_state[stream_id]
        raw = run_detection_tracked(frame, conf_threshold=0.3)

        detections = []
        active_ids = set()
        for x1, y1, x2, y2, tid in raw:
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            detections.append((x1, y1, x2, y2))
            if tid >= 0:
                track = ts.get_or_create(tid)
                track.update(cx, cy)
                active_ids.add(tid)
                track_data.append((tid, (x1, y1, x2, y2)))
                violations = get_zone_violations(cx, cy, stream_id, w, h)
                all_alerts.extend(violations)
        ts.cleanup(active_ids)
        count = len(detections)

    density_label, color = get_density_label(count)
    is_anomaly, anomaly_msg = detect_anomaly(count, history)
    annotated = frame.copy()

    # Draw zones
    draw_zones(annotated, stream_id)

    # Heatmap
    if show_heatmap and detections:
        heatmap   = update_heatmap(frame.shape, detections, stream_id)
        annotated = render_heatmap_overlay(annotated, heatmap)

    # Bounding boxes
    for (x1, y1, x2, y2) in detections:
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

    # Tracks
    if not is_image:
        ts = tracker_state.get(stream_id)
        if ts:
            for tid, box in track_data:
                track = ts.tracks.get(tid)
                if track:
                    draw_track(annotated, track, color, box)

    unique_alerts   = list(set(all_alerts))
    combined_anomaly = is_anomaly or bool(unique_alerts)
    combined_msg    = anomaly_msg or ""
    if unique_alerts:
        zone_msg     = "Zone breach: " + ", ".join(unique_alerts)
        combined_msg = (combined_msg + " | " + zone_msg) if combined_msg else zone_msg

    draw_hud(annotated, count, density_label, color,
             combined_anomaly, combined_msg or None, count_source, unique_alerts)

    return annotated, count, density_label, combined_anomaly, combined_msg or None


def frame_to_base64(frame: np.ndarray) -> str:
    _, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
    return base64.b64encode(buffer).decode("utf-8")


def process_image_file(path: str, show_heatmap: bool = True) -> tuple:
    frame = cv2.imread(path)
    if frame is None:
        return None, 0, "Unknown", False, None
    return process_frame(frame, show_heatmap=show_heatmap, is_image=True)