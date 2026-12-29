"""Aplikasi demo Flask untuk deteksi dan penghitungan orang CCTV (multi-model YOLOv8s)."""
from __future__ import annotations

import gc
import json
import sys
import threading
import time
from pathlib import Path

import cv2
import torch
from flask import Flask, Response, jsonify, render_template, request

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models_final"
UPLOAD_DIR = BASE_DIR / "uploads"
UPLOAD_DIR.mkdir(exist_ok=True)

if str(MODELS_DIR) not in sys.path:
    sys.path.insert(0, str(MODELS_DIR))

from cctv_counter import CCTVCounter, draw  # noqa: E402

ALLOWED_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
MAX_STREAM_WIDTH = 960
JPEG_QUALITY = 75
MAX_STREAM_FPS = 20.0
MIN_INFER_INTERVAL = 1.0 / 15.0

DEFAULT_MAX_SEPI = 12
DEFAULT_MAX_SEDANG = 20

MODEL_DESCRIPTIONS = {
    "D": ("D: Hybrid COCO + C_reg", "Fusi 2 model (akurasi TEST tertinggi, beban ~2x model tunggal)"),
    "C_freeze": ("C_freeze: Frozen Backbone", "1 model (rekomendasi VALID, ~2x lebih ringan di CPU)"),
    "C_reg": ("C_reg: Frozen + Augmentasi", "1 model dengan augmentasi warna & mixup"),
    "C": ("C: Unfrozen Person + Head", "1 model tanpa freeze backbone (domain kamera latih)"),
    "B": ("B: Person Saja", "1 model baseline tanpa deteksi kepala teroklusi"),
    "A": ("A: Pretrained COCO", "1 model bawaan COCO tanpa fine-tuning CCTV"),
}
SYSTEM_ORDER = ["D", "C_freeze", "C_reg", "C", "B", "A"]

CONFIG = json.loads((MODELS_DIR / "config.json").read_text(encoding="utf-8"))


def _build_available_systems() -> dict[str, dict]:
    available: dict[str, dict] = {}
    coco_file = MODELS_DIR / CONFIG["coco_weights"]
    keys = [k for k in SYSTEM_ORDER if k in CONFIG["systems"]]
    keys.extend(k for k in CONFIG["systems"] if k not in keys)
    for key in keys:
        spec = CONFIG["systems"][key]
        weights_ok = (MODELS_DIR / spec["weights"]).is_file()
        needs_coco = spec.get("conf_coco") is not None
        if not weights_ok or (needs_coco and not coco_file.is_file()):
            continue
        label, note = MODEL_DESCRIPTIONS.get(key, (f"Sistem {key}", "Model YOLOv8s dari config.json"))
        available[key] = {
            "system": key,
            "label": label,
            "note": note,
            "imgsz": CONFIG["imgsz"],
            **spec,
        }
    return available


AVAILABLE_SYSTEMS = _build_available_systems()
if not AVAILABLE_SYSTEMS:
    raise RuntimeError(f"Tidak ada bobot model valid di {MODELS_DIR}.")
DEFAULT_SYSTEM = "D" if "D" in AVAILABLE_SYSTEMS else next(iter(AVAILABLE_SYSTEMS))

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 512 * 1024 * 1024  # 512 MB batas unggah video

infer_lock = threading.Lock()
_counter: CCTVCounter | None = None
_counter_system: str | None = None

state_lock = threading.Lock()
stream_stopped_evt = threading.Event()
stream_stopped_evt.set()

state: dict = {
    "gen": 0,
    "running": False,
    "source_type": None,
    "target": None,
    "label": "Belum ada sumber aktif",
    "system": DEFAULT_SYSTEM,
    "show_boxes": True,
    "max_sepi": DEFAULT_MAX_SEPI,
    "max_sedang": DEFAULT_MAX_SEDANG,
    "total": 0,
    "body": 0,
    "head_only": 0,
    "crowd_status": "Belum Aktif",
    "fps": 0.0,
    "error": None,
}


def classify_crowd(total: int, max_sepi: int, max_sedang: int) -> str:
    if total <= max_sepi:
        return "Sepi"
    if total <= max_sedang:
        return "Sedang"
    return "Ramai"


def _release_counter_unlocked() -> None:
    global _counter, _counter_system
    if _counter is not None:
        _counter = None
        _counter_system = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def get_counter(system_key: str) -> CCTVCounter:
    """Lazy single-model cache (wajib dipanggil di dalam infer_lock)."""
    global _counter, _counter_system
    if _counter is None or _counter_system != system_key:
        _release_counter_unlocked()
        _counter = CCTVCounter(MODELS_DIR, system_key)
        _counter_system = system_key
    return _counter


def _public_state() -> dict:
    with state_lock:
        snap = {k: v for k, v in state.items() if k != "target"}
        snap["model_info"] = AVAILABLE_SYSTEMS[state["system"]]
        return snap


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


def _parse_bool(val) -> bool | None:
    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        low = val.strip().lower()
        if low in {"true", "1", "yes", "on"}:
            return True
        if low in {"false", "0", "no", "off"}:
            return False
    return None


def _parse_int(val, name: str) -> int:
    if isinstance(val, bool):
        raise ValueError(f"{name} harus berupa bilangan bulat.")
    try:
        parsed = int(str(val).strip())
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} harus berupa bilangan bulat.") from exc
    return parsed


def _resize_for_stream(frame):
    h, w = frame.shape[:2]
    if w <= MAX_STREAM_WIDTH:
        return frame, 1.0, 1.0, False
    scale = MAX_STREAM_WIDTH / float(w)
    new_w = MAX_STREAM_WIDTH
    new_h = max(1, int(round(h * scale)))
    resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return resized, new_w / float(w), new_h / float(h), True


def _render_frame(frame, det: dict | None, show_boxes: bool, system_key: str):
    vis, sx, sy, copied = _resize_for_stream(frame)
    if not show_boxes or det is None:
        return vis
    if not copied:
        vis = vis.copy()
    if sx == 1.0 and sy == 1.0:
        return draw(vis, det, system_key)

    scaled_det = {
        "total": det["total"],
        "body_boxes": [(x1 * sx, y1 * sy, x2 * sx, y2 * sy) for x1, y1, x2, y2 in det["body_boxes"]],
        "occluded_heads": [(x1 * sx, y1 * sy, x2 * sx, y2 * sy) for x1, y1, x2, y2 in det["occluded_heads"]],
    }
    for boxes, color, thick in (
        (scaled_det["body_boxes"], (40, 200, 80), 2),
        (scaled_det["occluded_heads"], (0, 140, 255), 2),
    ):
        for x1, y1, x2, y2 in boxes:
            cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), color, thick)
    text = f"{system_key} total={scaled_det['total']} (head-only={len(scaled_det['occluded_heads'])})"
    cv2.putText(vis, text, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 0, 0), 5, cv2.LINE_AA)
    cv2.putText(vis, text, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2, cv2.LINE_AA)
    return vis


def _update_metrics(req_gen: int, det: dict, fps_value: float) -> None:
    with state_lock:
        if state["gen"] == req_gen and state["running"]:
            total = int(det["total"])
            state["total"] = total
            state["body"] = len(det["body_boxes"])
            state["head_only"] = len(det["occluded_heads"])
            state["crowd_status"] = classify_crowd(total, state["max_sepi"], state["max_sedang"])
            state["fps"] = round(fps_value, 1)


@app.get("/")
def index():
    return render_template(
        "index.html",
        available_systems=list(AVAILABLE_SYSTEMS.values()),
        initial_state=_public_state(),
        default_max_sepi=DEFAULT_MAX_SEPI,
        default_max_sedang=DEFAULT_MAX_SEDANG,
    )


@app.get("/status")
def status():
    return jsonify(_public_state())


@app.post("/settings")
def update_settings():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        data = request.form.to_dict()

    with state_lock:
        new_system = state["system"]
        new_show_boxes = state["show_boxes"]
        new_max_sepi = state["max_sepi"]
        new_max_sedang = state["max_sedang"]

    if "system" in data and data["system"] is not None:
        cand = str(data["system"]).strip()
        if cand not in AVAILABLE_SYSTEMS:
            return jsonify({"ok": False, "error": f"Model '{cand}' tidak tersedia."}), 400
        new_system = cand

    if "show_boxes" in data and data["show_boxes"] is not None:
        parsed_bool = _parse_bool(data["show_boxes"])
        if parsed_bool is None:
            return jsonify({"ok": False, "error": "Nilai show_boxes tidak valid."}), 400
        new_show_boxes = parsed_bool

    has_sepi = "max_sepi" in data and data["max_sepi"] is not None
    has_sedang = "max_sedang" in data and data["max_sedang"] is not None
    if has_sepi or has_sedang:
        try:
            if has_sepi:
                new_max_sepi = _parse_int(data["max_sepi"], "Batas Sepi")
            if has_sedang:
                new_max_sedang = _parse_int(data["max_sedang"], "Batas Sedang")
        except ValueError as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400
        if new_max_sepi < 0 or new_max_sedang > 9999 or new_max_sedang <= new_max_sepi:
            return jsonify(
                {
                    "ok": False,
                    "error": "Batas tidak valid: pastikan 0 <= batas Sepi < batas Sedang <= 9999.",
                }
            ), 400

    with state_lock:
        state["system"] = new_system
        state["show_boxes"] = new_show_boxes
        state["max_sepi"] = new_max_sepi
        state["max_sedang"] = new_max_sedang
        if state["running"]:
            state["crowd_status"] = classify_crowd(state["total"], new_max_sepi, new_max_sedang)
        else:
            state["crowd_status"] = "Belum Aktif"
        is_running = state["running"]

    # Lepas cache model lama segera bila idle agar RAM/VRAM kembali bersih.
    if not is_running and _counter_system is not None and _counter_system != new_system:
        with infer_lock:
            if _counter_system != new_system:
                _release_counter_unlocked()

    return jsonify({"ok": True, "state": _public_state()})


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
                state.update(
                    {
                        "source_type": None,
                        "target": None,
                        "label": "Gagal membuka kamera",
                        "crowd_status": "Belum Aktif",
                        "error": msg,
                    }
                )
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
                state.update(
                    {
                        "source_type": None,
                        "target": None,
                        "label": "Video gagal dibuka",
                        "crowd_status": "Belum Aktif",
                        "error": msg,
                    }
                )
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
                "crowd_status": classify_crowd(0, state["max_sepi"], state["max_sedang"]),
                "fps": 0.0,
                "error": None,
            }
        )
    return jsonify({"ok": True, "gen": gen, "label": label, "state": _public_state()})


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
                "crowd_status": "Belum Aktif",
                "fps": 0.0,
                "error": None,
            }
        )
    return jsonify({"ok": True, "state": _public_state()})


def _generate_frames(req_gen: int, source_type: str, target: int | str):
    stream_stopped_evt.clear()
    cap = open_capture(source_type, target)

    # shortcut: single-slot latest-frame worker agar RAM stabil dan video tidak macet di CPU;
    # ganti ke antrean terurut bila setiap frame wajib tercatat.
    worker_lock = threading.Lock()
    slot: dict = {"frame": None, "det": None}
    frame_ready = threading.Event()
    worker_stop = threading.Event()
    worker_thread: threading.Thread | None = None

    def _infer_worker() -> None:
        ema_fps = 0.0
        while not worker_stop.is_set():
            if not frame_ready.wait(timeout=0.2):
                continue
            frame_ready.clear()
            if worker_stop.is_set():
                break
            with worker_lock:
                work_frame = slot["frame"]
                slot["frame"] = None
            if work_frame is None:
                continue

            with state_lock:
                if not state["running"] or state["gen"] != req_gen:
                    break
                sys_key = state["system"]

            t0 = time.perf_counter()
            try:
                with infer_lock, torch.inference_mode():
                    det = get_counter(sys_key)(work_frame)
            except Exception as exc:
                with state_lock:
                    if state["gen"] == req_gen:
                        state["error"] = f"Gagal menjalankan model {sys_key}: {exc}"
                continue

            dt = max(time.perf_counter() - t0, 1e-6)
            inst_fps = 1.0 / dt
            ema_fps = inst_fps if ema_fps == 0.0 else (0.75 * ema_fps + 0.25 * inst_fps)
            with worker_lock:
                slot["det"] = det
            _update_metrics(req_gen, det, ema_fps)

            # Batasi laju inferensi maksimum pada GPU cepat agar konsumsi daya terkendali.
            sleep_s = MIN_INFER_INTERVAL - dt
            if sleep_s > 0:
                worker_stop.wait(timeout=sleep_s)

    try:
        if not cap.isOpened():
            with state_lock:
                if state["gen"] == req_gen:
                    state["running"] = False
                    state["crowd_status"] = "Belum Aktif"
                    state["error"] = "Gagal membuka sumber video/kamera."
            return

        vid_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if not 1.0 <= vid_fps <= 120.0:
            vid_fps = 25.0
        stream_fps = min(vid_fps, MAX_STREAM_FPS) if source_type == "video" else MAX_STREAM_FPS
        min_frame_interval = 1.0 / stream_fps
        t_video_start = time.perf_counter()
        frame_idx = 0
        first_frame = True

        while True:
            t_loop = time.perf_counter()
            with state_lock:
                if not state["running"] or state["gen"] != req_gen:
                    break
                cur_system = state["system"]
                cur_show_boxes = state["show_boxes"]

            if source_type == "video" and not first_frame:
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
                                state["crowd_status"] = "Belum Aktif"
                                state["error"] = "Tidak dapat membaca frame dari file video."
                        break
                else:
                    with state_lock:
                        if state["gen"] == req_gen:
                            state["running"] = False
                            state["crowd_status"] = "Belum Aktif"
                            state["error"] = "Koneksi kamera terputus."
                    break
            frame_idx += 1

            if first_frame:
                first_frame = False
                t0 = time.perf_counter()
                with infer_lock, torch.inference_mode():
                    det = get_counter(cur_system)(frame)
                dt = max(time.perf_counter() - t0, 1e-6)
                with worker_lock:
                    slot["det"] = det
                _update_metrics(req_gen, det, 1.0 / dt)
                worker_thread = threading.Thread(target=_infer_worker, daemon=True)
                worker_thread.start()
            else:
                with worker_lock:
                    slot["frame"] = frame
                    det = slot["det"]
                frame_ready.set()

            vis = _render_frame(frame, det, cur_show_boxes, cur_system)
            encoded_ok, buf = cv2.imencode(".jpg", vis, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
            if encoded_ok:
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + buf.tobytes() + b"\r\n"
                )

            wait_s = min_frame_interval - (time.perf_counter() - t_loop)
            if wait_s > 0:
                time.sleep(wait_s)
    finally:
        worker_stop.set()
        frame_ready.set()
        if worker_thread is not None:
            worker_thread.join(timeout=2.0)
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
