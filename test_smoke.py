"""Self-check aplikasi demo Flask, pengaturan live, dan inferensi multi-model."""
from __future__ import annotations

import io
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

import app as demo_app


def _sample_frame() -> np.ndarray:
    img_dir = demo_app.BASE_DIR.parent / "dataset" / "test" / "images"
    candidates = sorted(img_dir.glob("*.jpg")) + sorted(img_dir.glob("*.png"))
    if candidates:
        frame = cv2.imread(str(candidates[0]))
        if frame is not None:
            return frame
    return np.zeros((480, 640, 3), dtype=np.uint8)


def _write_temp_video(frame: np.ndarray, path: Path, n_frames: int = 12) -> None:
    h, w = frame.shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (w, h))
    assert writer.isOpened(), "Gagal membuat video uji sementara"
    for _ in range(n_frames):
        writer.write(frame)
    writer.release()


def main() -> None:
    assert demo_app.MODELS_DIR == demo_app.BASE_DIR / "models_final"
    assert demo_app.classify_crowd(0, 12, 20) == "Sepi"
    assert demo_app.classify_crowd(12, 12, 20) == "Sepi"
    assert demo_app.classify_crowd(13, 12, 20) == "Sedang"
    assert demo_app.classify_crowd(20, 12, 20) == "Sedang"
    assert demo_app.classify_crowd(21, 12, 20) == "Ramai"
    print("[OK] Logika classify_crowd")

    frame = _sample_frame()

    # 1. Uji inferensi langsung dengan model default (D)
    with demo_app.infer_lock:
        counter = demo_app.get_counter(demo_app.DEFAULT_SYSTEM)
        det = counter(frame)
    assert isinstance(det["total"], int) and det["total"] >= 0
    vis_on = demo_app._render_frame(frame, det, True, demo_app.DEFAULT_SYSTEM)
    vis_off = demo_app._render_frame(frame, det, False, demo_app.DEFAULT_SYSTEM)
    assert vis_on.shape[1] <= demo_app.MAX_STREAM_WIDTH
    assert vis_off.shape == vis_on.shape
    print(f"[OK] Inferensi langsung Sistem {demo_app.DEFAULT_SYSTEM}: total={det['total']}, width={vis_on.shape[1]}")

    client = demo_app.app.test_client()

    # 2. Uji route GET / (landmark semantik + bebas em-dash) dan GET /status
    r_home = client.get("/")
    html = r_home.get_data(as_text=True)
    assert r_home.status_code == 200
    assert "\u2014" not in html, "Ditemukan karakter em-dash pada HTML"
    for landmark in ("<header", "<nav", "<main", "<footer", 'id="model-select"', 'id="toggle-boxes"', 'id="max-sepi"'):
        assert landmark in html, f"Elemen tidak ditemukan: {landmark}"
    assert f"Sistem {demo_app.DEFAULT_SYSTEM}" in html
    r_status = client.get("/status")
    assert r_status.status_code == 200
    assert r_status.get_json()["crowd_status"] == "Belum Aktif"
    print("[OK] Route GET /, landmark semantik, 0 em-dash, dan GET /status")

    # 3. Uji validasi POST /settings (model tidak dikenal & batas terbalik)
    assert client.post("/settings", json={"system": "TIDAK_ADA"}).status_code == 400
    assert client.post("/settings", json={"max_sepi": 25, "max_sedang": 10}).status_code == 400
    assert client.post("/settings", json={"max_sepi": -1, "max_sedang": 5}).status_code == 400
    print("[OK] Validasi POST /settings -> HTTP 400 untuk input tidak valid")

    # 4. Uji perubahan pengaturan valid sebelum streaming
    alt_sys = "C_freeze" if "C_freeze" in demo_app.AVAILABLE_SYSTEMS else demo_app.DEFAULT_SYSTEM
    r_set = client.post(
        "/settings",
        json={"system": alt_sys, "show_boxes": False, "max_sepi": 5, "max_sedang": 15},
    )
    assert r_set.status_code == 200 and r_set.get_json()["ok"] is True
    st = r_set.get_json()["state"]
    assert st["system"] == alt_sys and st["show_boxes"] is False
    assert st["max_sepi"] == 5 and st["max_sedang"] == 15
    print(f"[OK] POST /settings ganti model={alt_sys}, show_boxes=False, batas=5/15")

    # 5. Uji validasi POST /start tanpa file
    r_bad = client.post("/start", data={"mode": "video"})
    assert r_bad.status_code == 400 and "error" in r_bad.get_json()
    print("[OK] Validasi POST /start tanpa file -> HTTP 400")

    # 6. Uji end-to-end upload video -> MJPEG stream (box off) -> toggle box on -> status -> stop
    with tempfile.TemporaryDirectory() as tmp:
        vid_path = Path(tmp) / "smoke.mp4"
        _write_temp_video(frame, vid_path)
        payload = {
            "mode": "video",
            "video": (io.BytesIO(vid_path.read_bytes()), "smoke.mp4"),
        }
        r_start = client.post("/start", data=payload, content_type="multipart/form-data")
        start_json = r_start.get_json()
        assert r_start.status_code == 200 and start_json["ok"] is True, start_json
        gen = start_json["gen"]

        r_stream = client.get(f"/stream?gen={gen}", buffered=False)
        assert r_stream.status_code == 200
        assert "multipart/x-mixed-replace" in r_stream.content_type
        chunk1 = next(r_stream.response)
        assert b"Content-Type: image/jpeg" in chunk1 and b"\xff\xd8" in chunk1

        r_live_toggle = client.post("/settings", json={"show_boxes": True})
        assert r_live_toggle.status_code == 200 and r_live_toggle.get_json()["state"]["show_boxes"] is True
        chunk2 = next(r_stream.response)
        assert b"\xff\xd8" in chunk2

        st_live = client.get("/status").get_json()
        assert st_live["crowd_status"] in {"Sepi", "Sedang", "Ramai"}, st_live
        r_stream.close()
        time.sleep(0.1)
        print(f"[OK] Stream MJPEG + live toggle box OK (crowd_status={st_live['crowd_status']})")

    # 7. Stop & kembalikan pengaturan default
    r_stop = client.post("/stop")
    assert r_stop.status_code == 200 and r_stop.get_json()["state"]["crowd_status"] == "Belum Aktif"
    client.post(
        "/settings",
        json={
            "system": demo_app.DEFAULT_SYSTEM,
            "show_boxes": True,
            "max_sepi": demo_app.DEFAULT_MAX_SEPI,
            "max_sedang": demo_app.DEFAULT_MAX_SEDANG,
        },
    )

    for p in demo_app.UPLOAD_DIR.glob("active_video.*"):
        p.unlink()
    print("[OK] Smoke test selesai")


if __name__ == "__main__":
    main()
