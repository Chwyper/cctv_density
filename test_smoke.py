"""Self-check aplikasi demo Flask, Head-Verified Body Recovery, dan inferensi multi-model."""
from __future__ import annotations

import io
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

import app as demo_app
import cctv_counter as cc


def _sample_frame() -> tuple[np.ndarray, bool]:
    img_dir = demo_app.BASE_DIR.parent / "dataset" / "test" / "images"
    candidates = sorted(img_dir.glob("*.jpg")) + sorted(img_dir.glob("*.png"))
    if candidates:
        frame = cv2.imread(str(candidates[0]))
        if frame is not None:
            return frame, True
    return np.zeros((480, 640, 3), dtype=np.uint8), False


def _write_temp_video(frame: np.ndarray, path: Path, n_frames: int = 12) -> None:
    h, w = frame.shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (w, h))
    assert writer.isOpened(), "Gagal membuat video uji sementara"
    for _ in range(n_frames):
        writer.write(frame)
    writer.release()


def _test_core_counter_logic() -> None:
    # Core invariants dari notebook v6
    assert cc.deteksi_dan_hitung_orang([], [(10, 10, 40, 40), (60, 10, 90, 40)])["total"] == 2
    res_occ = cc.deteksi_dan_hitung_orang([(100, 100, 200, 400)], [(130, 105, 170, 150), (135, 92, 168, 130)])
    assert res_occ["total"] == 2 and len(res_occ["occluded_heads"]) == 1
    assert len(cc.merge_person_boxes([(100, 100, 200, 400)], [0.85], [(105, 104, 195, 240)], [0.70])[0]) == 1
    assert len(cc.merge_person_boxes([(100, 150, 200, 450)], [0.90], [(105, 90, 195, 360)], [0.80])[0]) == 2

    # Synthetic Head-Verified Body Recovery fixture:
    # - person A (0.85): confirmed body
    # - person B (0.45) + matching head (0.35): must be promoted to body (count stays 2!)
    # - false person C (0.45) with NO head: must be rejected (no ghost person added!)
    xyxy = np.array(
        [
            [10, 10, 110, 310],     # person A (high conf)
            [200, 20, 300, 320],    # person B (medium conf, matches head)
            [230, 30, 270, 75],     # head B (conf 0.35 >= 0.20)
            [500, 50, 600, 350],    # false person C (medium conf, no head)
        ],
        dtype=float,
    )
    conf = np.array([0.85, 0.45, 0.35, 0.45], dtype=float)
    cls = np.array([cc.PERSON, cc.PERSON, cc.HEAD, cc.PERSON], dtype=int)

    det_no_rec = cc.count_people((xyxy, conf, cls), conf_p=0.75, conf_h=0.20, body_floor=None)
    assert det_no_rec["total"] == 2
    assert len(det_no_rec["body_boxes"]) == 1 and len(det_no_rec["occluded_heads"]) == 1

    det_rec = cc.count_people((xyxy, conf, cls), conf_p=0.75, conf_h=0.20, body_floor=0.25)
    assert det_rec["total"] == 2, f"Count must be invariant, got {det_rec['total']}"
    assert len(det_rec["body_boxes"]) == 2 and len(det_rec["occluded_heads"]) == 0
    assert len(det_rec["scores"]) == 2
    print("[OK] Core invariants & Head-Verified Body Recovery (unit test)")


def _test_adaptive_draw_and_overlay() -> None:
    small = np.zeros((480, 640, 3), dtype=np.uint8)
    det = {"total": 12, "body_boxes": [(100, 120, 220, 340)], "occluded_heads": [(300, 140, 340, 180)]}
    vis_text = cc.draw(small, det, "C_freeze", show_text=True)
    assert vis_text.shape == small.shape and vis_text.dtype == small.dtype
    assert vis_text[8:40, 8:200].sum() > 0, "draw(show_text=True) harus menggambar label teks"

    # Pada web demo, _render_frame memanggil draw(..., show_text=False): area teks kiri atas harus tetap bersih
    vis_web = demo_app._render_frame(small, det, True, "C_freeze")
    assert vis_web.shape == small.shape
    assert vis_web[8:40, 8:90].sum() == 0, "Frame web tidak boleh memuat teks status orang/kepala"
    assert vis_web[120:340, 100:220].sum() > 0, "Kotak deteksi tubuh harus tetap tergambar"

    vis_loading = demo_app._render_frame(small, None, True, "D")
    assert vis_loading.shape == small.shape and not np.array_equal(vis_loading, small)
    print("[OK] draw(show_text=False) tanpa teks status di video & overlay loading model")


def _test_median_stabilization() -> None:
    with demo_app.state_lock:
        demo_app.recent_totals.clear()
        demo_app.count_history.clear()
        demo_app._last_history_ts = 0.0
        demo_app.state.update({"gen": 999, "running": True, "system": "D", "max_sepi": 12, "max_sedang": 20})
    for val in (10, 10, 25, 10):
        demo_app._update_metrics(999, "D", {"total": val, "body_boxes": [], "occluded_heads": []}, 5.0)
    with demo_app.state_lock:
        status_after = demo_app.state["crowd_status"]
        hist_len = len(demo_app.count_history)
        demo_app.recent_totals.clear()
        demo_app.count_history.clear()
        demo_app._last_history_ts = 0.0
        demo_app.state.update({"gen": 0, "running": False, "crowd_status": "Belum Aktif"})
    assert status_after == "Sepi", f"Expected median-stabilized 'Sepi', got {status_after}"
    assert hist_len >= 1, "count_history harus merekam titik untuk grafik live"
    print("[OK] Stabilisasi median crowd_status & pencatatan history grafik live")


def main() -> None:
    assert demo_app.MODELS_DIR == demo_app.BASE_DIR / "models_final"
    assert demo_app.classify_crowd(0, 12, 20) == "Sepi"
    assert demo_app.classify_crowd(12, 12, 20) == "Sepi"
    assert demo_app.classify_crowd(13, 12, 20) == "Sedang"
    assert demo_app.classify_crowd(20, 12, 20) == "Sedang"
    assert demo_app.classify_crowd(21, 12, 20) == "Ramai"
    print("[OK] Logika classify_crowd")

    _test_core_counter_logic()
    _test_adaptive_draw_and_overlay()
    _test_median_stabilization()

    frame, is_real = _sample_frame()

    # 1. Uji inferensi langsung dengan model default (D) & count-invariance C_freeze di gambar nyata
    with demo_app.infer_lock:
        counter_d = demo_app.get_counter(demo_app.DEFAULT_SYSTEM)
        det_d = counter_d(frame)
    assert isinstance(det_d["total"], int) and det_d["total"] >= 0
    vis_on = demo_app._render_frame(frame, det_d, True, demo_app.DEFAULT_SYSTEM)
    vis_off = demo_app._render_frame(frame, det_d, False, demo_app.DEFAULT_SYSTEM)
    assert vis_on.shape[1] <= demo_app.MAX_STREAM_WIDTH and vis_off.shape == vis_on.shape
    print(f"[OK] Inferensi langsung Sistem {demo_app.DEFAULT_SYSTEM}: total={det_d['total']}, body={len(det_d['body_boxes'])}, head_only={len(det_d['occluded_heads'])}")

    if is_real and "C_freeze" in demo_app.AVAILABLE_SYSTEMS:
        with demo_app.infer_lock:
            c_old = cc.CCTVCounter(demo_app.MODELS_DIR, "C_freeze", body_floor=None)
            c_new = cc.CCTVCounter(demo_app.MODELS_DIR, "C_freeze", body_floor=0.25)
            d_old = c_old(frame)
            d_new = c_new(frame)
        assert d_new["total"] == d_old["total"], f"Total drift: {d_old['total']} vs {d_new['total']}"
        assert len(d_new["body_boxes"]) >= len(d_old["body_boxes"])
        print(
            f"[OK] C_freeze body recovery pada gambar nyata: total={d_new['total']} "
            f"(body {len(d_old['body_boxes'])}->{len(d_new['body_boxes'])}, "
            f"head_only {len(d_old['occluded_heads'])}->{len(d_new['occluded_heads'])})"
        )

    client = demo_app.app.test_client()

    # 2. Uji route GET / (landmark semantik + bebas em-dash pada HTML & README) dan GET /status
    r_home = client.get("/")
    html = r_home.get_data(as_text=True)
    readme_text = (demo_app.BASE_DIR / "README.md").read_text(encoding="utf-8")
    assert r_home.status_code == 200
    assert "\u2014" not in html, "Ditemukan karakter em-dash pada HTML"
    assert "\u2014" not in readme_text, "Ditemukan karakter em-dash pada README.md"
    for landmark in ("<header", "<nav", "<main", "<footer", 'id="model-select"', 'id="toggle-boxes"', 'id="max-sepi"', 'id="crowd-chart"'):
        assert landmark in html, f"Elemen tidak ditemukan: {landmark}"
    assert "Video / Foto" in html
    assert "display: none !important" in html
    assert f"Sistem {demo_app.DEFAULT_SYSTEM}" in html
    r_status = client.get("/status")
    assert r_status.status_code == 200
    st0 = r_status.get_json()
    assert st0["crowd_status"] == "Belum Aktif" and st0["history"] == []
    print("[OK] Route GET /, landmark semantik, 0 em-dash (HTML & README), dan GET /status")

    # 3. Uji validasi POST /settings dan POST /start
    assert client.post("/settings", json={"system": "TIDAK_ADA"}).status_code == 400
    assert client.post("/settings", json={"max_sepi": 25, "max_sedang": 10}).status_code == 400
    assert client.post("/settings", json={"max_sepi": -1, "max_sedang": 5}).status_code == 400
    assert client.post("/start", data={"mode": "video"}).status_code == 400
    print("[OK] Validasi POST /settings & POST /start tanpa file -> HTTP 400")

    # 4. Uji end-to-end FOTO STATIS -> stream JPEG -> live ganti model -> stop
    alt_sys = "C_freeze" if "C_freeze" in demo_app.AVAILABLE_SYSTEMS else demo_app.DEFAULT_SYSTEM
    ok_jpg, jpg_buf = cv2.imencode(".jpg", frame)
    assert ok_jpg
    r_img_start = client.post(
        "/start",
        data={"mode": "video", "video": (io.BytesIO(jpg_buf.tobytes()), "sample.jpg")},
        content_type="multipart/form-data",
    )
    img_start_json = r_img_start.get_json()
    assert r_img_start.status_code == 200 and img_start_json["ok"] is True, img_start_json
    assert img_start_json["label"].startswith("Foto:")
    r_img_stream = client.get(f"/stream?gen={img_start_json['gen']}", buffered=False)
    assert r_img_stream.status_code == 200
    chunk_img1 = next(r_img_stream.response)
    assert b"Content-Type: image/jpeg" in chunk_img1 and b"\xff\xd8" in chunk_img1
    r_sw_img = client.post("/settings", json={"system": alt_sys})
    assert r_sw_img.status_code == 200 and r_sw_img.get_json()["state"]["system"] == alt_sys
    chunk_img2 = next(r_img_stream.response)
    assert b"\xff\xd8" in chunk_img2
    r_img_stream.close()
    assert client.post("/stop").status_code == 200
    print(f"[OK] Stream foto statis + live ganti model ke {alt_sys}")

    # 5. Uji perubahan pengaturan sebelum streaming video
    r_set = client.post(
        "/settings",
        json={"system": alt_sys, "show_boxes": False, "max_sepi": 5, "max_sedang": 15},
    )
    assert r_set.status_code == 200 and r_set.get_json()["state"]["show_boxes"] is False

    # 6. Uji end-to-end upload video -> MJPEG stream (box off) -> toggle box on -> ganti model -> stop
    with tempfile.TemporaryDirectory() as tmp:
        vid_path = Path(tmp) / "smoke.mp4"
        _write_temp_video(frame, vid_path)
        payload = {"mode": "video", "video": (io.BytesIO(vid_path.read_bytes()), "smoke.mp4")}
        r_start = client.post("/start", data=payload, content_type="multipart/form-data")
        start_json = r_start.get_json()
        assert r_start.status_code == 200 and start_json["ok"] is True, start_json

        r_stream = client.get(f"/stream?gen={start_json['gen']}", buffered=False)
        assert r_stream.status_code == 200
        assert "multipart/x-mixed-replace" in r_stream.content_type
        chunk1 = next(r_stream.response)
        assert b"Content-Type: image/jpeg" in chunk1 and b"\xff\xd8" in chunk1

        st_after_first = client.get("/status").get_json()
        assert st_after_first["crowd_status"] in {"Sepi", "Sedang", "Ramai"}, st_after_first
        assert isinstance(st_after_first["history"], list) and len(st_after_first["history"]) >= 1, st_after_first

        assert client.post("/settings", json={"show_boxes": True}).status_code == 200
        assert client.post("/settings", json={"system": demo_app.DEFAULT_SYSTEM}).status_code == 200
        chunk2 = next(r_stream.response)
        assert b"\xff\xd8" in chunk2

        st_live = client.get("/status").get_json()
        assert st_live["crowd_status"] in {"Sepi", "Sedang", "Ramai"}, st_live
        r_stream.close()
        time.sleep(0.1)
        print(f"[OK] Stream MJPEG video + history={len(st_after_first['history'])} + live toggle box + live model switch OK (crowd_status={st_live['crowd_status']})")

    # 7. Stop & kembalikan pengaturan default
    r_stop = client.post("/stop")
    stop_st = r_stop.get_json()["state"]
    assert r_stop.status_code == 200 and stop_st["crowd_status"] == "Belum Aktif" and stop_st["history"] == []
    client.post(
        "/settings",
        json={
            "system": demo_app.DEFAULT_SYSTEM,
            "show_boxes": True,
            "max_sepi": demo_app.DEFAULT_MAX_SEPI,
            "max_sedang": demo_app.DEFAULT_MAX_SEDANG,
        },
    )

    for pattern in ("active_video.*", "active_media.*"):
        for p in demo_app.UPLOAD_DIR.glob(pattern):
            p.unlink()
    print("[OK] Smoke test selesai")


if __name__ == "__main__":
    main()
