# Demo Deteksi & Penghitungan Orang CCTV (Flask + YOLOv8s)

Aplikasi web demo berbasis Flask untuk mendeteksi dan menghitung jumlah orang dari kamera lokal, file video, maupun foto CCTV dengan antarmuka biru-putih yang ringan. Model bawaan adalah **Sistem `D` (Hybrid)** (`yolov8s_coco.pt` + `model_Creg_best.pt`) dan dapat diganti langsung dari antarmuka web ke model lain yang tersedia di `models_final/` (`D`, `C_freeze`, `C_reg`, `C`, `B`, `A`).

## Fitur Utama

- **Pemilihan sumber uji:** kamera lokal (indeks 0-9 dengan negosiasi HD 720p dan *warmup* auto-exposure), unggah file video (MP4, AVI, MOV, MKV, WEBM), atau unggah foto CCTV statis (JPG, JPEG, PNG, WEBP, BMP).
- **Head-Verified Body Recovery (`body_floor=0.25`):** mempromosikan kotak `person` berkepercayaan menengah yang cocok 1-ke-1 dengan kepala tanpa pasangan. Jumlah total orang (`total`) tetap sama persis dengan benchmark v6 (`MAE VALID/TEST` tidak berubah), sementara tubuh yang terlihat tidak lagi salah dilabeli sebagai kotak oranye *head-only*.
- **Pemilih model langsung bebas *stale box*:** ganti model antar sistem di `models_final/` tanpa restart server. Hanya satu model aktif yang disimpan di memori, dan kotak dari model lama tidak pernah ditampilkan di bawah label model baru.
- **Stabilitas status kepadatan:** kategori **Sepi**, **Sedang**, dan **Ramai** (default: Sepi 0-12, Sedang 13-20, Ramai >= 21) distabilkan dengan median bergulir 5 frame agar tidak berkedip akibat fluktuasi 1 frame.
- **Status & grafik live di web:** teks jumlah orang/kepala tidak lagi menumpuk di frame video (video hanya menampilkan kotak deteksi), sedangkan status kepadatan, jumlah tubuh/kepala, dan grafik live (hingga 60 titik terbaru dengan garis batas Sepi/Sedang) ditampilkan di antarmuka web.
- **Toggle kotak deteksi (bounding box):** sembunyikan kotak saat hanya membutuhkan angka hitungan dan grafik.
- **Optimasi efisiensi:** inferensi langsung per frame tanpa `stream=True`, batas `batch=1` aman memori, `torch.inference_mode()`, tuning thread CPU saat startup, worker *latest-frame* tanpa batas throttle buatan 15 FPS di GPU, resolusi stream dibatasi lebar `960 px` (JPEG quality `75`), dan foto statis tidak membebani CPU saat idle.

## Prasyarat

- [`uv`](https://docs.astral.sh/uv/) terpasang di komputer.
- Python 3.12 atau 3.13 (akan diunduh otomatis oleh `uv` jika belum tersedia).
- GPU NVIDIA (opsional): `torch` dan `torchvision` di `pyproject.toml` diambil dari indeks resmi PyTorch build CUDA 12.6 (driver NVIDIA >= 560) di Windows dan Linux, sehingga `uv run` otomatis memakai GPU. Tanpa GPU, aplikasi tetap berjalan di CPU. Cek dengan `uv run python -c "import torch; print(torch.cuda.is_available())"`.
- File bobot model yang ingin digunakan tersedia di `models_final/` (untuk Sistem `D` wajib ada `yolov8s_coco.pt` dan `model_Creg_best.pt`).

## Cara Menjalankan

```bash
uv run python app.py
```

Setelah server berjalan, buka `http://127.0.0.1:5000` di browser, pilih mode **Kamera** atau **Video / Foto**, lalu tekan **Mulai Deteksi**.

Catatan:
- Sistem `D` menjalankan 2 jaringan YOLOv8s per frame (~2x beban model tunggal). Pada CPU tanpa GPU, pilih `C_freeze` dari dropdown **Model** jika ingin laju deteksi lebih ringan.
- Warna kotak hijau menandakan tubuh (`person`), sedangkan oranye menandakan deteksi hanya kepala (oklusi).

## Pengujian Cepat

```bash
uv run python test_smoke.py
```

## Struktur Utama

- `app.py`: server Flask, endpoint `/settings`, mode foto statis, dan streaming MJPEG dengan worker *latest-frame*.
- `templates/index.html`: antarmuka web biru-putih satu halaman.
- `models_final/`: bobot model, `config.json`, dan modul inferensi `cctv_counter.py` (mencakup *Head-Verified Body Recovery* dan `draw()` adaptif).
- `test_smoke.py`: pengujian otomatis logika pencocokan, *body recovery*, stabilisasi median, upload foto/video, pergantian model, toggle box, dan stream MJPEG.
