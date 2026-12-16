# Laporan Teknis MLOps: Implementasi Pipeline Deteksi Rambu Lalu Lintas Indonesia Menggunakan YOLOv8 dan YOLO11

**Tim:** LAVIER — Kelompok 8  
**Repository:** [github.com/raihanaadelia41/mlops-kelompok-08](https://github.com/raihanaadelia41/mlops-kelompok-08)  
**Aplikasi Demo Publik:** [Deteksi Rambu Lalu Lintas Indonesia (Streamlit)](https://mlops-kelompok-08-q6invb6tbeun2qthhbvmhb.streamlit.app/)  

| Nama | NIM | GitHub | Peran Utama |
|---|---|---|---|
| Lidia Natasyah Marpaung | 123450015 | `@LidiaNatasyah` | Dokumentasi K2, Model Registry (K3), Retraining & Model Card (K7) |
| Vania Claresta | 123450029 | `@vaniaclrstaa` | Serving FastAPI, Containerisasi Docker & Aplikasi Streamlit (K4) |
| Raihana Adelia Putri | 123450041 | `@raihanaadelia41` | Inisiasi Repo, Deployment Streamlit, CI/CD & Automated Testing (K5) |
| Iqfina Haula Halika | 123450076 | `@iqfinahalika` | Monitoring, Telemetry API & Drift Detection (K6), Dokumentasi README |
| Arielva Simon Siahaan | 123450105 | `@arielvaa` | Data Versioning & Validation (K1), Experiment Tracking & Optuna (K2) |

---

## 1. Masalah dan Tujuan Proyek

### 1.1 Latar Belakang Masalah
Pemahaman terhadap rambu lalu lintas sangat penting agar pengguna jalan dapat mengambil keputusan berkendara yang aman sesuai aturan. Penelitian Yanto dan Lu (2019) di DKI Jakarta terhadap 100 pengendara pada 37 rambu peringatan menunjukkan bahwa tingkat pemahaman pada **22 dari 37 rambu masih berada di bawah 67%** (dengan catatan hasil tersebut tidak digeneralisasikan untuk seluruh populasi Indonesia). Untuk mendukung media edukasi pengenalan rambu lalu lintas secara otomatis melalui citra, dibutuhkan sistem *object detection* yang mampu melokalisasi sekaligus mengklasifikasikan rambu secara akurat dan cepat.

### 1.2 Rumusan Masalah & Tujuan
Proyek ini menjawab empat kebutuhan utama:
1. Mengembangkan model deteksi 30 kelas rambu lalu lintas Indonesia menggunakan **YOLOv8** dan **YOLO11**.
2. Membandingkan performa dan efisiensi antararsitektur serta hasil *hyperparameter tuning* secara adil pada dataset yang sama.
3. Menerapkan siklus **MLOps end-to-end** (versioning data, experiment tracking, model registry, serving, CI/CD, drift monitoring, dan retraining).
4. Mengukur kestabilan dan kemampuan generalisasi model ketika menghadapi *batch* data baru.

### 1.3 Target Metrik Promosi Model
Berdasarkan `Proposal-LAVIER.md`, ambang minimum internal yang ditetapkan sebagai acuan kelayakan model adalah:
- **Precision:** `≥ 0.70`
- **Recall:** `≥ 0.70`
- **mAP@0.5:** `≥ 0.75`
- **mAP@0.5:0.95:** `≥ 0.45`
- **External Test Recall:** `≥ 0.60`
- **Inference Time (SLA):** `≤ 100 ms/image`

---

## 2. Data dan Manajemen Dataset (K1)

### 2.1 Sumber dan Karakteristik Dataset
Dataset utama berasal dari **Traffic Sign in Indonesia Detection** (Roboflow Universe, oleh Putri Mawaring Wening, Version 3 tanggal 8 Juni 2023, lisensi CC BY 4.0) yang mencakup **30 kelas** rambu (larangan, peringatan, perintah, dan petunjuk) dalam format anotasi YOLO (`640 × 640` piksel). Dataset sumber memiliki 4.649 citra original yang diperluas menjadi 11.157 citra pada v3 setelah *auto-orient*, *resize*, dan augmentasi (*brightness*, *blur*, *noise*).

### 2.2 Sampling Deterministik & Pembagian Subset (`data/processed_v2`)
Agar eksperimen *reproducible* dan efisien pada komputasi CPU, dilakukan sampling deterministik menggunakan `build_dataset.py` berbasis *source group* (`random_state = 42`) dengan metode *multilabel stratification* sebanyak **500 citra aktual** (522 anotasi):

| Subset | Source Group | Jumlah Citra | Jumlah Anotasi | Status Validasi | Peran dalam Pipeline |
|---|---:|---:|---:|---|---|
| `train` | 278 | 284 | 297 | `VALID` | Training awal (K2) & referensi baseline drift (K6) |
| `valid` | 84 | 86 | 89 | `VALID` | Evaluasi & pemilihan kandidat K2 dan K7 |
| `test` | 39 | 39 | 42 | `VALID` | *Held-out test set* evaluasi akhir |
| `batch_new` | 99 | 91 | 94 | `VALID` | Simulasi data masuk baru untuk monitoring (K6) & retraining (K7) |
| **Total** | **500** | **500** | **522** | **`VALID`** | — |

### 2.3 Validasi dan Data Versioning
- **Validasi Otomatis (`src/data/validate.py`):** memeriksa kecocokan pasangan gambar-label, keterbacaan citra, format YOLO 5 kolom, rentang `class_id` (`0–29`), serta koordinat bounding box `[0, 1]`. Seluruh split berstatus `VALID` (`reports/k1/validation_report.json`).
- **DVC & Integritas:** dataset `data/processed_v2` dikelola dengan DVC (`data/processed_v2.dvc`) dan diverifikasi dengan manifest SHA-256 (`7a7fb9f7d3d948f11d201dae5f1db037ba094a96be835de6eb10657fd4bd2df9` pada `reports/k1/dataset_version.json`) serta dicatat di MLflow (`K1-Data-Versioning` dan `K1-Data-Versioning-v2`).

---

## 3. Arsitektur Pipeline MLOps

Pipeline MLOps dirancang secara modular dalam tujuh tahap (K1–K7) yang saling terhubung:

![Arsitektur Pipeline MLOps](https://github.com/user-attachments/assets/41f701d9-1db9-494e-b873-c4813dbf65f3)

| Tahap | Komponen Utama | Tools / Teknologi | Output / Artefak |
|---|---|---|---|
| **K1 — Data** | `build_dataset.py`, `src/data/validate.py` | DVC, Python, PIL, MLflow | `data/processed_v2.dvc`, `reports/k1/` |
| **K2 — Eksperimen** | `src/experiments/*` (13 runs) | Ultralytics, PyTorch CPU, Optuna, MLflow | `mlflow.db` (`K2-Experiment-Tracking`), `reports/k2/` |
| **K3 — Registry** | `src/experiments/register_models.py` | MLflow Model Registry (`@champion`, `@challenger`) | `TrafficSignDetector` v1 & v2, `reports/k3/` |
| **K4 — Serving** | `src/serving/app.py`, `streamlit_app.py` | FastAPI, Uvicorn, Docker, Docker Compose, Streamlit | API port `8000`, `logs/predictions.jsonl`, `reports/k4/` |
| **K5 — CI/CD** | `.github/workflows/ci.yml`, `tests/*` | GitHub Actions, `ruff`, `pytest`, Docker, GHCR | Status badge README, image `ghcr.io`, `reports/k5/` |
| **K6 — Monitoring** | `src/monitoring/drift_report.py`, `/metrics` | PSI, KS Test, JSD, Telemetry JSONL | `drift_report.json/.csv/.html`, `reports/k6/` |
| **K7 — Retraining** | Retrain `train + batch_new` (375 citra) | MLflow Registry, `MODEL_CARD.md` | `TrafficSignDetector` v3 & v4, `models/champion/best.pt` |

---

## 4. Eksperimen dan Model Registry (K2–K3)

### 4.1 Desain Eksperimen (K2)
Sebanyak **13 training runs** (ditambah 2 parent runs Optuna = 15 entri pada eksperimen `K2-Experiment-Tracking`) dijalankan dengan konfigurasi seragam: resolusi `320 × 320`, `batch_size = 8`, perangkat **CPU**, dan `seed = 42`. Pemilihan kandidat terbaik menggunakan metrik utama validation **`mAP50-95`**.

Kelompok eksperimen K2 terdiri atas:
1. **Baseline & Perbandingan Arsitektur (3 runs, 10 epoch, optimizer Auto):** `Baseline YOLOv8n`, `YOLOv8s Architecture`, dan `YOLO11n Architecture`.
2. **Hyperparameter Tuning Optuna 5 Epoch (7 trials, YOLOv8s + SGD):** tuning `lr0`, `momentum`, `weight_decay`, dan `warmup_epochs` (terbaik Trial 04 dengan `mAP50-95 = 0.5709`).
3. **Hyperparameter Tuning Optuna 10 Epoch (3 trials, YOLOv8s + SGD):** evaluasi lanjutan dengan epoch lebih panjang (terbaik Trial 03 dengan `mAP50-95 = 0.7299`).

### 4.2 Hasil Eksperimen K2 & Registrasi Model (K3)
Dari 13 kandidat K2, **YOLOv8s Architecture** unggul di seluruh metrik dan memenuhi ambang minimum internal (`Precision ≥ 0.70`, `Recall ≥ 0.70`, `mAP50 ≥ 0.75`, `mAP50-95 ≥ 0.45`):

| Kandidat K2 | Precision | Recall | mAP50 | mAP50-95 | Alias Registry K3 |
|---|---:|---:|---:|---:|---|
| Baseline YOLOv8n | 0.4774 | 0.5423 | 0.5758 | 0.5049 | — |
| **YOLOv8s Architecture** | **0.7094** | **0.7036** | **0.8312** | **0.7705** | `@champion` (Version 1) |
| YOLO11n Architecture | 0.5547 | 0.5239 | 0.5990 | 0.5426 | — |
| Optuna 5ep Trial 04 (terbaik 5ep) | 0.5146 | 0.5487 | 0.6129 | 0.5709 | — |
| Optuna 10ep Trial 03 | 0.6260 | 0.7281 | 0.7872 | 0.7299 | `@challenger` (Version 2) |

Pada tahap K3, model didaftarkan ke MLflow Model Registry dengan nama `TrafficSignDetector`. Aplikasi serving diarahkan ke URI alias `models:/TrafficSignDetector@champion` (bukan nomor versi statis) dan bobotnya diekspor ke `models/champion/best.pt`.

*(Tempatkan screenshot MLflow Experiment Runs & Model Registry di sini apabila ingin melampirkan bukti visual lokal).*

---

## 5. Deployment dan CI/CD (K4–K5)

### 5.1 Serving API & Containerisasi (K4)
Layanan inferensi diimplementasikan dengan **FastAPI** (`src/serving/app.py`) dan dikemas dalam container **Docker** (`python:3.12-slim` pada `Dockerfile` dan `docker-compose.yml`, port `8000`):
- **`GET /health`:** memeriksa status layanan dan metadata model aktif (`TrafficSignDetector`, alias, versi).
- **`POST /predict`:** menerima gambar format Base64 dengan validasi Pydantic, mengembalikan daftar deteksi (`class_id`, `class_name`, `confidence`, `bbox`), `total_detections`, dan `inference_time_ms`, serta mencatat setiap request ke `logs/predictions.jsonl`.
- **`GET /metrics`:** mengagregasi log JSONL menjadi statistik operasional *real-time* (error rate, avg/p50/p95/max latency, kepatuhan SLA, distribusi kelas).
- **Demo Web Publik (`streamlit_app.py`):** antarmuka unggah gambar interaktif dengan pengaturan ambang *confidence* yang telah di-deploy ke Streamlit Community Cloud.

### 5.2 Pipeline CI/CD & Automated Testing (K5)
Workflow GitHub Actions pada `.github/workflows/ci.yml` berjalan otomatis di setiap `push` dan `pull_request` ke branch `lavier`:
1. **Job CI (`Lint, Test & Docker Build`):**
   - Pengecekan sintaks & aturan kritis dengan `ruff check src tests streamlit_app.py --select E9,F63,F7,F82`.
   - Pengujian otomatis `python -m pytest -v` (setelah integrasi K6 mencakup **16 unit test**: 7 test pada `tests/test_api.py`, 3 test pada `tests/test_data.py`, dan 6 test pada `tests/test_monitoring.py`).
   - Verifikasi build image Docker (`docker build -t mlops-kelompok-08:ci-test .`).
2. **Job CD (`Build & Push Docker Image to GHCR`):**
   - Berjalan otomatis ketika job CI lolos pada `push`/merge ke branch `lavier` untuk mem-build dan mem-push image ke `ghcr.io/raihanaadelia41/mlops-kelompok-08:latest` (serta tag SHA commit).
- Status pipeline ditampilkan melalui **badge CI/CD** pada bagian atas `README.md`.

---

## 6. Monitoring dan Deteksi Drift (K6)

### 6.1 Mekanisme Pemantauan
Modul `src/monitoring/drift_report.py` mendukung 4 mode (`auto`, `dataset`, `logs`, `simulate`) untuk mengevaluasi pergeseran data dan performa inferensi menggunakan **Population Stability Index (PSI)**, **Two-sample Kolmogorov-Smirnov (KS) Test**, **Jensen-Shannon Divergence (JSD)**, serta pemantauan SLA (`latency ≤ 100 ms`, `error rate ≤ 5%`, rasio *low confidence* `< 0.40` ≤ `35%`).

### 6.2 Hasil Evaluasi `train` (284 citra) vs `batch_new` (91 citra)
Eksekusi monitoring pada `models/champion/best.pt` (`reports/k6/drift_report.json`) menghasilkan status **`DRIFT_DETECTED`** dengan **`retraining_recommended = True`**:

| Indikator / Fitur | Reference (`train`) | Current (`batch_new`) | Metrik Uji | Status |
|---|---:|---:|---|---|
| `mean_brightness` | `93.40 ± 36.11` | `91.70 ± 34.10` | PSI `0.0951`, KS `p = 0.8531` | `OK` |
| `contrast_std` | `59.65 ± 11.68` | `59.39 ± 12.11` | PSI `0.1405`, KS `p = 0.6145` | `WARNING` |
| `size_bytes` | `86.4 KB` | `86.7 KB` | PSI `0.1330`, KS `p = 0.6159` | `WARNING` |
| `avg_confidence` | **`0.7672 ± 0.2571`** | **`0.5780 ± 0.3104`** | PSI **`0.4533`**, KS `p < 0.0001` | **`DRIFT`** |
| `inference_time_ms` | `135.16 ± 26.76` | `143.02 ± 29.68` | PSI **`0.3715`**, P95 **`204.32 ms`** | **`DRIFT` / SLA Fail** |
| Distribusi Kelas | 297 anotasi | 94 anotasi | JSD `0.0483`, TVD `0.1512` | `OK` |

**Temuan Utama K6:**
1. Karakteristik visual dasar dan distribusi kelas relatif konsisten, namun terjadi **penurunan signifikan keyakinan model** (`avg_confidence` turun dari `0.7672` ke `0.5780`, `PSI = 0.4533`) pada `batch_new`, sehingga memicu rekomendasi retraining (K7).
2. `error_rate` sebesar `0.0%` (91/91 sukses), tetapi **P95 latensi inferensi CPU (`204.32 ms`) melampaui SLA `100.0 ms`** karena inferensi dijalankan pada ukuran citra `640 × 640` di CPU.

---

## 7. Perbandingan Hasil Model v1 vs v2 (K7)

Menindaklanjuti sinyal `DRIFT_DETECTED` dari K6, tahap K7 menggabungkan `train` (284 citra) dan `batch_new` (91 citra) menjadi **375 citra training**, lalu menjalankan ulang seluruh **13 training runs** dengan konfigurasi identik pada `mlflow.db` yang sama (validation set tetap 86 citra).

### 7.1 Perbandingan Performa v1 (K2) vs v2 (K7)

| Model / Kandidat | Status | Precision (v1 → v2) | Recall (v1 → v2) | mAP50 (v1 → v2) | mAP50-95 (v1 → v2) | Perubahan mAP50-95 |
|---|---|---:|---:|---:|---:|---:|
| **YOLOv8s Architecture** | `@champion` (v1 → v3) | 0.7094 → **0.7556** | 0.7036 → **0.7752** | 0.8312 → **0.8690** | 0.7705 → **0.7970** | **+0.0265** |
| **Optuna 10ep Trial 03** | `@challenger` (v2 → v4) | 0.6260 → **0.7501** | 0.7281 → **0.7725** | 0.7872 → **0.8474** | 0.7299 → **0.7785** | **+0.0486** |
| **Baseline YOLOv8n** | Kandidat | 0.4774 → 0.5995 | 0.5423 → 0.6122 | 0.5758 → 0.7117 | 0.5049 → 0.6427 | +0.1378 |
| **YOLO11n Architecture** | Kandidat | 0.5547 → 0.5161 | 0.5239 → 0.6890 | 0.5990 → 0.6925 | 0.5426 → 0.6058 | +0.0632 |
| **Optuna 5ep Trial 04** | Terbaik 5ep | 0.5146 → 0.5552 | 0.5487 → 0.6709 | 0.6129 → 0.6931 | 0.5709 → 0.6432 | +0.0723 |

### 7.2 Keputusan Promosi Model v2
- Penambahan `batch_new` meningkatkan performa secara luas di seluruh arsitektur dan trial Optuna (seluruh 5 kandidat utama di atas meningkat `mAP50-95`-nya, dengan `YOLOv8s Architecture` K7 tertinggi di seluruh metrik).
- **Pembaruan Registry (`TrafficSignDetector`):**
  - `@champion` diperbarui ke **Version 3** (Run ID `702dfb92a51d4072a26f3d12dfc2f24a`, `mAP50-95 = 0.7970`).
  - `@challenger` diperbarui ke **Version 4** (Run ID `9ec1bda9ec1d47a8b0406ae2ce2059a8`, `mAP50-95 = 0.7785`).
- Bobot `models/champion/best.pt` dan dokumentasi tata kelola pada `MODEL_CARD.md` telah diperbarui menggunakan model K7 champion.

---

## 8. Refleksi, Keterbatasan, dan Rencana Perbaikan

### 8.1 Refleksi Pembelajaran Teknis
1. **Reproducibility & Traceability:** Integrasi DVC, hash manifest SHA-256, dan MLflow (`mlflow.db` yang sama untuk K1, K2, K3, dan K7) memungkinkan perbandingan objektif antara model v1 dan v2 tanpa kehilangan riwayat eksperimen.
2. **Pemisahan Kontrak Serving dengan Alias:** Penggunaan URI `models:/TrafficSignDetector@champion` dan `models/champion/best.pt` mempermudah promosi model K7 tanpa mengubah logika API maupun antarmuka Streamlit.
3. **Otomasi Kualitas:** Penambahan CI/CD (`.github/workflows/ci.yml`) sejak K5 membantu mendeteksi masalah lingkungan lebih awal (seperti path import `pytest` dan dependensi sistem OpenCV pada container/Streamlit) sebelum kode masuk ke branch `lavier`.

### 8.2 Keterbatasan yang Ditemukan
1. **Latensi Inferensi Melebihi SLA (`204.32 ms > 100 ms`):** Model dilatih pada `320 × 320`, tetapi inferensi API/monitoring pada gambar `640 × 640` di CPU menghasilkan P95 `204.32 ms`.
2. **Ukuran Validation & Dataset Terbatas:** Evaluasi pemilihan model menggunakan 86 citra validation untuk 30 kelas, sehingga fluktuasi prediksi pada sedikit citra dapat memengaruhi metrik; ketidakseimbangan antar kelas juga masih berpotensi menimbulkan bias performa.
3. **Evaluasi Akhir Test Set & Infrastruktur Lokal:** *Held-out test set* (39 citra) belum dijadikan gerbang evaluasi final pasca-K7 pada laporan registry, serta `mlflow.db` dan remote DVC (`../../dvc-storage`) masih bersifat lokal.

### 8.3 Rencana Perbaikan Ke Depan
1. **Optimasi Inferensi:** Mengatur ukuran input inferensi menjadi `320 × 320` agar selaras dengan training dan mengekspor model ke **ONNX / OpenVINO** untuk menekan latensi CPU hingga memenuhi SLA `≤ 100 ms`.
2. **Evaluasi Final & External Test:** Menjalankan evaluasi akhir `champion` v3 pada *held-out test set* (39 citra) serta mengumpulkan *external test dataset* nyata dengan variasi pencahayaan dan oklusi.
3. **Infrastruktur Terpusat & Auto-Retraining:** Memindahkan MLflow Tracking Server dan DVC remote ke penyimpanan cloud bersama serta menghubungkan alert `DRIFT_DETECTED` dari K6 untuk memicu pipeline retraining K7 secara otomatis.