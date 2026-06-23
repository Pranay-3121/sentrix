from dotenv import load_dotenv
load_dotenv()

from flask import Flask, render_template, request, jsonify
import cv2
import threading
import time
import os
import base64
import numpy as np
from vision import process_frame, process_image_file, frame_to_base64, reset_stream_state
from reasoning import analyze_scene, quick_alert_reasoning

app = Flask(__name__, template_folder="../templates")
app.config["UPLOAD_FOLDER"] = "data/uploads"
os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)
os.makedirs("data/outputs", exist_ok=True)

streams       = {}
latest_frames = {}
latest_stats  = {}
count_history = {}
alert_log     = []
analysis_log  = []
stream_lock   = threading.Lock()
SHOW_HEATMAP  = True

# ── Global analysis rate limiter ──────────────────────────────────────────────
# Prevents LLM calls more than once every N seconds across ALL streams
# TOKEN-SAVING: raised from 3.0 -> 8.0s. With LLM-first analysis (reasoning.py
# now tries Gemini/Groq/OpenRouter on every triggered analysis, not just as
# enrichment), call frequency matters more than before — this is the single
# biggest lever for reducing total API volume without losing responsiveness
# to genuine anomalies (which still bypass via is_anomaly in should_analyze).
ANALYSIS_MIN_INTERVAL = 8.0
_last_analysis_time   = 0.0
_analysis_lock        = threading.Lock()


def can_analyze() -> bool:
    """Returns True if enough time has passed since last analysis."""
    global _last_analysis_time
    with _analysis_lock:
        now = time.time()
        if now - _last_analysis_time >= ANALYSIS_MIN_INTERVAL:
            _last_analysis_time = now
            return True
        return False


def stream_worker(stream_id: str, source):
    is_video = isinstance(source, str) and source.endswith((".mp4", ".avi", ".mov"))
    is_rtsp  = isinstance(source, str) and source.startswith("rtsp")

    # FIX: clear stale per-stream state (motion baseline, tracker, heatmap)
    # left over from a PREVIOUS run with this same stream_id. Without this,
    # re-uploading a video with the same filename (-> same stream_id) reused
    # an old prev_frames entry still sitting in vision.py's global dicts,
    # causing detect_motion() to diff against an unrelated stale frame and
    # frequently misfire — this was the root cause of the frozen-frame /
    # stuck-on-rule-based bug.
    reset_stream_state(stream_id)

    if is_rtsp:
        cap = cv2.VideoCapture(source, cv2.CAP_FFMPEG)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        cap.set(cv2.CAP_PROP_FPS, 15)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 360)
    else:
        cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        with stream_lock:
            streams[stream_id]["active"] = False
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0 or fps > 60:
        fps = 25
    frame_delay  = max(1.0 / fps, 0.05)
    frame_skip   = 4 if is_video else 5
    frame_count  = 0
    history      = []

    # Per-stream analysis state
    analysis_frames       = []
    last_analysis_density = None
    last_analysis_count   = 0
    last_alert_type       = None
    last_alert_time       = 0.0
    last_periodic_time    = 0.0   # for periodic analysis even on calm scenes
    ALERT_COOLDOWN        = 30
    # TOKEN-SAVING: raised from 20s -> 45s. A calm, unchanging scene doesn't
    # need an LLM check-in every 20s — genuine changes (count jumps,
    # density changes, anomalies) still trigger immediately regardless of
    # this timer; this only governs the "nothing changed but let's check
    # anyway" heartbeat.
    PERIODIC_INTERVAL     = 45

    while True:
        with stream_lock:
            if not streams.get(stream_id, {}).get("active"):
                break

        ret, frame = cap.read()
        if not ret:
            if is_rtsp:
                cap.release()
                time.sleep(1)
                cap = cv2.VideoCapture(source, cv2.CAP_FFMPEG)
                continue
            if is_video:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                time.sleep(0.3)
                continue
            continue

        frame_count += 1
        if frame_count % frame_skip != 0:
            time.sleep(frame_delay)
            continue

        # RTSP: flush stale buffer frames
        if is_rtsp:
            for _ in range(3):
                cap.grab()

        # Motion gate — FIX: previously this could fully freeze the displayed
        # feed (latest_frames never updated) if detect_motion() returned
        # False for a stretch of frames, with zero recovery path. Two changes:
        #   1. Motion gating now only applies to LIVE sources (webcam/RTSP),
        #      where it's meant to save CPU on an idle scene. For uploaded
        #      video files we always want to actually display playback, so
        #      videos skip the gate entirely.
        #   2. Even when gated, we still push the raw frame to latest_frames
        #      below (just skip the expensive YOLO/analysis work) so the UI
        #      never shows a fully dead, unchanging image.
        from vision import detect_motion
        has_motion = True
        if not is_video:
            has_motion = detect_motion(frame, stream_id + "_app")

        if not has_motion:
            # Still show live playback even when no motion — just skip
            # the heavy detection/analysis pipeline for this frame.
            b64 = frame_to_base64(frame)
            with stream_lock:
                latest_frames[stream_id] = b64
                latest_stats[stream_id] = latest_stats.get(stream_id, {
                    "count": 0, "density": "Low",
                    "is_anomaly": False, "anomaly_msg": ""
                })
            time.sleep(frame_delay)
            continue

        # Keep rolling window of frames for analysis
        if len(analysis_frames) < 20:
            analysis_frames.append(frame.copy())

        annotated, count, density, is_anomaly, anomaly_msg = process_frame(
            frame, show_heatmap=SHOW_HEATMAP,
            stream_id=stream_id, history=history
        )

        history.append(count)
        if len(history) > 50:
            history.pop(0)

        b64   = frame_to_base64(annotated)
        stats = {
            "count":       count,
            "density":     density,
            "is_anomaly":  is_anomaly,
            "anomaly_msg": anomaly_msg or ""
        }

        with stream_lock:
            latest_frames[stream_id] = b64
            latest_stats[stream_id]  = stats
            hist = count_history.setdefault(stream_id, [])
            hist.append(count)
            if len(hist) > 200:
                hist.pop(0)

        # Debounced alerts
        if is_anomaly and anomaly_msg:
            now        = time.time()
            alert_type = "spike" if "spike" in anomaly_msg.lower() else "dispersal"
            if alert_type != last_alert_type or (now - last_alert_time) > ALERT_COOLDOWN:
                if can_analyze():
                    alert_text = quick_alert_reasoning(count, density, anomaly_msg)
                    with stream_lock:
                        alert_log.insert(0, {
                            "time":      time.strftime("%H:%M:%S"),
                            "stream_id": stream_id,
                            "message":   alert_text,
                        })
                        if len(alert_log) > 50:
                            alert_log.pop()
                    last_alert_type = alert_type
                    last_alert_time = now

        # Smart LLM analysis — gated by global 8s cooldown (see
        # ANALYSIS_MIN_INTERVAL above)
        now_t           = time.time()
        density_changed = density != last_analysis_density
        # TOKEN-SAVING: widened from >=5 -> >=8. Avoids firing on small
        # YOLO detection flicker (e.g. count bouncing 10/11/9/12 due to
        # brief occlusion) while still catching genuine crowd surges.
        count_jumped    = abs(count - last_analysis_count) >= 8
        first_run       = last_analysis_density is None
        periodic_due    = (now_t - last_periodic_time) >= PERIODIC_INTERVAL
        should_analyze  = first_run or density_changed or count_jumped or is_anomaly or periodic_due

        if should_analyze and analysis_frames and can_analyze():
            mid_frame = analysis_frames[len(analysis_frames) // 2]
            avg_count = int(sum(history[-10:]) / len(history[-10:])) if history else count
            analysis  = analyze_scene(
                mid_frame, avg_count, density, is_anomaly, anomaly_msg,
                source_type="stream", history=list(history),
                stream_id=stream_id  # FIX: pass real stream_id, was missing
                                     # before, causing every stream to share
                                     # a single "default" LLM-call cache key
            )
            analysis["stream_id"] = stream_id
            analysis["trigger"]   = (
                "anomaly"        if is_anomaly      else
                "density_change" if density_changed else
                "count_jump"
            )
            with stream_lock:
                analysis_log.insert(0, analysis)
                if len(analysis_log) > 20:
                    analysis_log.pop()
            last_analysis_density = density
            last_analysis_count   = count
            last_periodic_time    = time.time()
            analysis_frames       = []

        time.sleep(frame_delay)

    cap.release()
    with stream_lock:
        streams[stream_id]["active"] = False


# ── Routes ────────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/stream/start", methods=["POST"])
def start_stream():
    data        = request.json
    source_type = data.get("type")
    stream_id   = data.get("stream_id", "main")

    if source_type == "webcam":
        source = int(data.get("device_index", 0))
        test   = cv2.VideoCapture(source, cv2.CAP_DSHOW)
        if not test.isOpened():
            return jsonify({"error": "Webcam not accessible"}), 400
        test.release()
    elif source_type == "rtsp":
        source = data.get("url")
    elif source_type == "video":
        source = data.get("path")
    else:
        return jsonify({"error": "Invalid type"}), 400

    with stream_lock:
        streams[stream_id] = {"active": True}
    threading.Thread(target=stream_worker,
                     args=(stream_id, source), daemon=True).start()
    return jsonify({"status": "started", "stream_id": stream_id})


@app.route("/api/stream/stop", methods=["POST"])
def stop_stream():
    data = request.json
    sid  = data.get("stream_id")
    with stream_lock:
        if sid in streams:
            streams[sid]["active"] = False
    return jsonify({"status": "stopped"})


@app.route("/api/frame/<stream_id>")
def get_frame(stream_id):
    with stream_lock:
        frame = latest_frames.get(stream_id)
        stats = latest_stats.get(stream_id)
    if not frame:
        return jsonify({"error": "No frame"}), 404
    return jsonify({"frame": frame, "stats": stats})


@app.route("/api/stats")
def get_stats():
    with stream_lock:
        return jsonify({
            "alerts":   alert_log[:10],
            "analyses": analysis_log[:5],
            "history":  {sid: list(h) for sid, h in count_history.items()}
        })


@app.route("/api/analyze/<stream_id>", methods=["POST"])
def manual_analyze(stream_id):
    with stream_lock:
        frame_b64 = latest_frames.get(stream_id)
        stats     = latest_stats.get(stream_id)
    if not frame_b64:
        return jsonify({"error": "No frame"}), 404
    img    = cv2.imdecode(
        np.frombuffer(base64.b64decode(frame_b64), np.uint8),
        cv2.IMREAD_COLOR
    )
    # Manual trigger always bypasses cooldown
    result = analyze_scene(
        img, stats["count"], stats["density"],
        stats["is_anomaly"], stats["anomaly_msg"],
        source_type="stream",
        stream_id=stream_id  # FIX: pass real stream_id here too
    )
    with stream_lock:
        analysis_log.insert(0, result)
        if len(analysis_log) > 20:
            analysis_log.pop()
    return jsonify(result)


@app.route("/api/upload/image", methods=["POST"])
def upload_image():
    file = request.files["file"]
    path = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
    file.save(path)
    annotated, count, density, is_anomaly, anomaly_msg = process_image_file(path)
    if annotated is None:
        return jsonify({"error": "Could not process image"}), 500
    b64      = frame_to_base64(annotated)
    analysis = analyze_scene(
        cv2.imread(path), count, density,
        is_anomaly, anomaly_msg, source_type="image"
    )
    return jsonify({
        "frame":    b64,
        "stats":    {"count": count, "density": density},
        "analysis": analysis
    })


@app.route("/api/upload/video", methods=["POST"])
def upload_video():
    file      = request.files["file"]
    path      = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
    file.save(path)
    stream_id = f"video_{file.filename}"
    with stream_lock:
        streams[stream_id] = {"active": True}
    threading.Thread(target=stream_worker,
                     args=(stream_id, path), daemon=True).start()
    return jsonify({"stream_id": stream_id})


@app.route("/api/toggle_heatmap", methods=["POST"])
def toggle_heatmap():
    global SHOW_HEATMAP
    SHOW_HEATMAP = not SHOW_HEATMAP
    return jsonify({"heatmap": SHOW_HEATMAP})


@app.route("/api/zones/<stream_id>", methods=["GET"])
def get_zones(stream_id):
    from vision import zones
    return jsonify(zones.get(stream_id, []))


@app.route("/api/zones/<stream_id>", methods=["POST"])
def set_zones_route(stream_id):
    from vision import set_zones
    set_zones(stream_id, request.json)
    return jsonify({"status": "ok"})


@app.route("/api/zones/<stream_id>", methods=["DELETE"])
def clear_zones(stream_id):
    from vision import zones
    zones[stream_id] = []
    return jsonify({"status": "cleared"})


if __name__ == "__main__":
    app.run(debug=True, threaded=True, port=5000)