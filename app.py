"""Aplikasi demo Flask untuk deteksi dan penghitungan orang CCTV (model C_freeze)."""
from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path

import cv2
from flask import Flask, Response, jsonify, render_template, request

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models_final"
UPLOAD_DIR = BASE_DIR / "uploads"
UPLOAD_DIR.mkdir(exist_ok=True)

if str(MODELS_DIR) not in sys.path:
    sys.path.insert(0, str(MODELS_DIR))

from cctv_counter import CCTVCounter, draw  # noqa: E402

SYSTEM_KEY = "C_freeze"
ALLOWED_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
JPEG_QUALITY = 82

CONFIG = json.loads((MODELS_DIR / "config.json").read_text(encoding="utf-8"))
MODEL_INFO = {
    "system": SYSTEM_KEY,
    "imgsz": CONFIG["imgsz"],
    **CONFIG["systems"][SYSTEM_KEY],
}

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 512 * 1024 * 1024  # 512 MB batas unggah video

infer_lock = threading.Lock()
_counter: CCTVCounter | None = None

state_lock = threading.Lock()
stream_stopped_evt = threading.Event()
stream_stopped_evt.set()

state: dict = {
    "gen": 0,
    "running": False,
    "source_type": None,
    "target": None,
    "label": "Belum ada sumber aktif",
    "total": 0,
    "body": 0,
    "head_only": 0,
    "fps": 0.0,
    "error": None,
}


def get_counter() -> CCTVCounter:
    """Lazy singleton untuk model YOLO (wajib dipanggil di dalam infer_lock)."""
    global _counter
    if _counter is None:
        _counter = CCTVCounter(MODELS_DIR, SYSTEM_KEY)
    return _counter


def open_capture(source_type: str, target: int | str) -> cv2.VideoCapture:
    if source_type == "camera":
        idx = int(target)
        if sys.platform.startswith("win"):
            cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
            if not cap.isOpened():
                cap.release()
                cap = cv2.VideoCapture(idx)
        else:
            cap = cv2.VideoCapture(idx)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap
    return cv2.VideoCapture(str(target))


def stop_current_stream() -> None:
    with state_lock:
        state["gen"] += 1
        state["running"] = False
    # Tunggu generator lama melepas kamera di thread-nya sendiri (aman untuk DirectShow).
    stream_stopped_evt.wait(timeout=2.0)


def _clear_old_uploads(keep: Path | None = None) -> None:
    for p in UPLOAD_DIR.glob("active_video.*"):
        if keep is None or p.resolve() != keep.resolve():
            try:
                p.unlink()
            except OSError:
                pass


@app.get("/")
def index():
    return render_template("index.html", model_info=MODEL_INFO)


@app.get("/status")
def status():
    with state_lock:
        return jsonify(dict(state))


@app.post("/start")
def start():
    mode = (request.form.get("mode") or "").strip().lower()
    if mode not in {"camera", "video"}:
        return jsonify({"ok": False, "error": "Pilih mode 'camera' atau 'video'."}), 400

    stop_current_stream()

    if mode == "camera":
        raw_idx = (request.form.get("camera_index") or "0").strip()
        try:
            idx = int(raw_idx)
        except ValueError:
            return jsonify({"ok": False, "error": "Indeks kamera harus berupa angka 0 sampai 9."}), 400
        if not 0 <= idx <= 9:
            return jsonify({"ok": False, "error": "Indeks kamera harus di antara 0 sampai 9."}), 400

        cap = open_capture("camera", idx)
        ok = cap.isOpened() and cap.read()[0]
        cap.release()
        if not ok:
            msg = f"Kamera {idx} tidak ditemukan atau tidak dapat dibuka."
            with state_lock:
                state.update({"source_type": None, "target": None, "label": "Gagal membuka kamera", "error": msg})
            return jsonify({"ok": False, "error": msg}), 400

        source_type, target, label = "camera", idx, f"Kamera {idx}"
    else:
        upload = request.files.get("video")
        if upload is None or not upload.filename:
            return jsonify({"ok": False, "error": "Silakan pilih file video terlebih dahulu."}), 400
        orig_name = Path(upload.filename).name
        ext = Path(orig_name).suffix.lower()
        if ext not in ALLOWED_EXTENSIONS:
            allowed = ", ".join(sorted(ALLOWED_EXTENSIONS))
            return jsonify({"ok": False, "error": f"Format video tidak didukung. Gunakan: {allowed}."}), 400

        save_path = UPLOAD_DIR / f"active_video{ext}"
        _clear_old_uploads(keep=save_path)
        upload.save(save_path)

        cap = open_capture("video", save_path)
        ok = cap.isOpened() and cap.read()[0]
        cap.release()
        if not ok:
            try:
                save_path.unlink()
            except OSError:
                pass
            msg = "File video tidak valid atau gagal didekode OpenCV."
            with state_lock:
                state.update({"source_type": None, "target": None, "label": "Video gagal dibuka", "error": msg})
            return jsonify({"ok": False, "error": msg}), 400

        source_type, target, label = "video", str(save_path), f"Video: {orig_name}"

    with state_lock:
        state["gen"] += 1
        gen = state["gen"]
        state.update(
            {
                "running": True,
                "source_type": source_type,
                "target": target,
                "label": label,
                "total": 0,
                "body": 0,
                "head_only": 0,
                "fps": 0.0,
                "error": None,
            }
        )
    return jsonify({"ok": True, "gen": gen, "label": label})


@app.post("/stop")
def stop():
    stop_current_stream()
    with state_lock:
        state.update(
            {
                "running": False,
                "label": "Dihentikan",
                "total": 0,
                "body": 0,
                "head_only": 0,
                "fps": 0.0,
                "error": None,
            }
        )
    return jsonify({"ok": True})


def _generate_frames(req_gen: int, source_type: str, target: int | str):
    stream_stopped_evt.clear()
    cap = open_capture(source_type, target)
    try:
        if not cap.isOpened():
            with state_lock:
                if state["gen"] == req_gen:
                    state["running"] = False
                    state["error"] = "Gagal membuka sumber video/kamera."
            return

        vid_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if not 1.0 <= vid_fps <= 120.0:
            vid_fps = 25.0
        t_video_start = time.perf_counter()
        frame_idx = 0
        ema_fps = 0.0

        while True:
            with state_lock:
                if not state["running"] or state["gen"] != req_gen:
                    break

            if source_type == "video":
                # shortcut: frame-skip real-time pacing on CPU, switch to async queue if every frame must be logged
                expected_idx = int((time.perf_counter() - t_video_start) * vid_fps)
                if frame_idx < expected_idx:
                    skips = min(expected_idx - frame_idx, 12)
                    for _ in range(skips):
                        if not cap.grab():
                            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                            t_video_start = time.perf_counter()
                            frame_idx = 0
                            break
                        frame_idx += 1
                elif frame_idx > expected_idx:
                    wait_s = min((frame_idx - expected_idx) / vid_fps, 0.1)
                    time.sleep(wait_s)

            ok, frame = cap.read()
            if not ok:
                if source_type == "video":
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    t_video_start = time.perf_counter()
                    frame_idx = 0
                    ok, frame = cap.read()
                    if not ok:
                        with state_lock:
                            if state["gen"] == req_gen:
                                state["running"] = False
                                state["error"] = "Tidak dapat membaca frame dari file video."
                        break
                else:
                    with state_lock:
                        if state["gen"] == req_gen:
                            state["running"] = False
                            state["error"] = "Koneksi kamera terputus."
                    break
            frame_idx += 1

            t0 = time.perf_counter()
            with infer_lock:
                det = get_counter()(frame)
            vis = draw(frame, det, SYSTEM_KEY)
            dt = max(time.perf_counter() - t0, 1e-6)
            inst_fps = 1.0 / dt
            ema_fps = inst_fps if ema_fps == 0.0 else (0.75 * ema_fps + 0.25 * inst_fps)

            with state_lock:
                if state["gen"] == req_gen:
                    state["total"] = det["total"]
                    state["body"] = len(det["body_boxes"])
                    state["head_only"] = len(det["occluded_heads"])
                    state["fps"] = round(ema_fps, 1)

            encoded_ok, buf = cv2.imencode(".jpg", vis, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
            if not encoded_ok:
                continue
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + buf.tobytes() + b"\r\n"
            )
    finally:
        cap.release()
        stream_stopped_evt.set()


@app.get("/stream")
def stream():
    req_gen = request.args.get("gen", type=int)
    with state_lock:
        if (
            req_gen is None
            or req_gen != state["gen"]
            or not state["running"]
            or state["source_type"] is None
            or state["target"] is None
        ):
            return ("Tidak ada stream aktif.", 404)
        source_type = state["source_type"]
        target = state["target"]

    return Response(
        _generate_frames(req_gen, source_type, target),
        mimetype="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0"},
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)
