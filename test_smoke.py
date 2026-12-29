"""Self-check aplikasi demo Flask dan inferensi model C_freeze."""
from __future__ import annotations

import io
import tempfile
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


def _write_temp_video(frame: np.ndarray, path: Path, n_frames: int = 10) -> None:
    h, w = frame.shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (w, h))
    assert writer.isOpened(), "Gagal membuat video uji sementara"
    for _ in range(n_frames):
        writer.write(frame)
    writer.release()


def main() -> None:
    assert demo_app.MODELS_DIR == demo_app.BASE_DIR / "models_final"
    frame = _sample_frame()

    # 1. Uji inferensi langsung dengan CCTVCounter C_freeze + draw
    with demo_app.infer_lock:
        counter = demo_app.get_counter()
        det = counter(frame)
    assert isinstance(det["total"], int) and det["total"] >= 0
    vis = demo_app.draw(frame, det, demo_app.SYSTEM_KEY)
    assert vis.shape == frame.shape and vis.dtype == frame.dtype
    print(f"[OK] Inferensi langsung C_freeze: total={det['total']}, head_only={len(det['occluded_heads'])}")

    client = demo_app.app.test_client()

    # 2. Uji route GET / dan GET /status
    r_home = client.get("/")
    assert r_home.status_code == 200
    assert b"C_freeze" in r_home.data
    r_status = client.get("/status")
    assert r_status.status_code == 200
    assert isinstance(r_status.get_json(), dict)
    print("[OK] Route GET / dan GET /status")

    # 3. Uji validasi POST /start mode video tanpa file
    r_bad = client.post("/start", data={"mode": "video"})
    assert r_bad.status_code == 400 and "error" in r_bad.get_json()
    print("[OK] Validasi POST /start tanpa file -> HTTP 400")

    # 4. Uji end-to-end upload video -> MJPEG stream -> stop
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
        chunk = next(r_stream.response)
        assert b"Content-Type: image/jpeg" in chunk
        assert b"\xff\xd8" in chunk
        r_stream.close()
        print("[OK] Stream MJPEG menghasilkan frame JPEG valid")

    r_stop = client.post("/stop")
    assert r_stop.status_code == 200 and r_stop.get_json()["ok"] is True

    # Bersihkan file video uji di folder uploads/
    for p in demo_app.UPLOAD_DIR.glob("active_video.*"):
        p.unlink()
    print("[OK] Smoke test selesai")


if __name__ == "__main__":
    main()
