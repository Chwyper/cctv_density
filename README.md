# Demo Deteksi & Penghitungan Orang CCTV (Flask + YOLOv8s)

Aplikasi web demo berbasis Flask untuk mendeteksi dan menghitung jumlah orang dari kamera lokal maupun file video dengan antarmuka biru-putih yang ringan. Model bawaan adalah **Sistem `D` (Hybrid)** (`yolov8s_coco.pt` + `model_Creg_best.pt`) dan dapat diganti langsung dari antarmuka web ke model lain yang tersedia di `models_final/` (`D`, `C_freeze`, `C_reg`, `C`, `B`, `A`).

## Fitur Utama

- **Pemilihan sumber uji:** kamera lokal (indeks 0-9) atau unggah file video (MP4, AVI, MOV, MKV, WEBM).
- **Pemilih model langsung:** ganti model antar sistem di `models_final/` tanpa restart server. Hanya satu model aktif yang disimpan di memori (cache lama dibersihkan otomatis saat berganti model).
- **Toggle kotak deteksi (bounding box):** sembunyikan kotak dan label saat hanya membutuhkan angka hitungan.
- **Batas status kepadatan:** atur batas maksimum orang untuk kategori **Sepi**, **Sedang**, dan **Ramai** (default empiris proyek: Sepi 0-12, Sedang 13-20, Ramai >= 21).
- **Optimasi efisiensi:** inferensi berjalan pada worker *latest-frame* (tanpa antrean frame menumpuk), `torch.inference_mode()`, resolusi stream dibatasi maksimum lebar `960 px` (JPEG quality `75`), dan polling `/status` berhenti saat stream idle atau tab browser tersembunyi.

## Prasyarat

- [`uv`](https://docs.astral.sh/uv/) terpasang di komputer.
- Python 3.12 atau 3.13 (akan diunduh otomatis oleh `uv` jika belum tersedia).
- File bobot model yang ingin digunakan tersedia di `models_final/` (untuk Sistem `D` wajib ada `yolov8s_coco.pt` dan `model_Creg_best.pt`).

## Cara Menjalankan

```bash
uv run python app.py
```

Setelah server berjalan, buka `http://127.0.0.1:5000` di browser, pilih mode **Kamera** atau **Video**, lalu tekan **Mulai Deteksi**.

Catatan:
- Sistem `D` menjalankan 2 jaringan YOLOv8s per frame (~2x beban model tunggal). Pada CPU tanpa GPU, pilih `C_freeze` dari dropdown **Model** jika ingin laju deteksi lebih ringan.
- Warna kotak hijau menandakan tubuh (`person`), sedangkan oranye menandakan deteksi hanya kepala (oklusi).

## Pengujian Cepat

```bash
uv run python test_smoke.py
```

## Struktur Utama

- `app.py`: server Flask, endpoint `/settings`, dan streaming MJPEG dengan worker *latest-frame*.
- `templates/index.html`: antarmuka web biru-putih satu halaman.
- `models_final/`: bobot model, `config.json`, dan modul inferensi `cctv_counter.py`.
- `test_smoke.py`: pengujian otomatis `classify_crowd`, validasi `/settings`, pergantian model, toggle box, dan stream MJPEG.
