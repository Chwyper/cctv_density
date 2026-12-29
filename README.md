# Demo Deteksi & Penghitungan Orang CCTV (Flask + YOLOv8s)

Aplikasi web demo berbasis Flask untuk mendeteksi dan menghitung jumlah orang dari kamera lokal maupun file video, menggunakan model terbaik hasil eksperimen v6 yaitu **`C_freeze`** (`models_final/model_Cfreeze_best.pt`).

Model ini memadukan deteksi `person` dan `head` dengan pencocokan 1-ke-1 (algoritma Hungarian) di `models_final/cctv_counter.py`, sehingga orang yang terhalang dan hanya terlihat kepalanya tetap dihitung sebagai 1 orang.

## Prasyarat

- [`uv`](https://docs.astral.sh/uv/) terpasang di komputer.
- Python 3.12 atau 3.13 (akan diunduh otomatis oleh `uv` jika belum tersedia).

## Cara Menjalankan

```bash
uv run python app.py
```

Setelah server berjalan, buka `http://127.0.0.1:5000` di browser, lalu pilih mode **Kamera** atau **Video** dan tekan **Mulai Deteksi**.

Catatan:
- Pada mode CPU, pemutaran video memakai *frame-skip* agar mendekati waktu nyata. Untuk FPS penuh, jalankan dengan GPU CUDA.
- Warna kotak hijau menandakan tubuh (`person`), sedangkan oranye menandakan deteksi hanya kepala (oklusi).

## Pengujian Cepat

```bash
uv run python test_smoke.py
```

## Struktur Utama

- `app.py`: server Flask dan endpoint streaming MJPEG (`/`, `/start`, `/stop`, `/status`, `/stream`).
- `templates/index.html`: antarmuka web satu halaman.
- `models_final/`: bobot model, `config.json`, dan modul inferensi `cctv_counter.py`.
- `test_smoke.py`: pengujian otomatis inferensi `C_freeze` dan alur upload/stream video.
