# Implementasi MLOps dengan MLflow pada Pengembangan dan Perbandingan Model YOLOv8 dan YOLO11 untuk Deteksi Rambu Lalu Lintas Indonesia

[![CI/CD Pipeline](https://github.com/raihanaadelia41/mlops-kelompok-08/actions/workflows/ci.yml/badge.svg?branch=lavier)](https://github.com/raihanaadelia41/mlops-kelompok-08/actions/workflows/ci.yml)

## Nama Kelompok dan Anggota
**Kelompok:** 8  

| Nama | NIM | GitHub | Pembagian Tugas |
|---|---|---|---|
| Lidia Natasyah Marpaung | 123450015 | [LidiaNatasyah](https://github.com/LidiaNatasyah) | **K2 (Dokumentasi), K3 & K7:** Ringkasan eksperimen K2, MLflow Model Registry (`@champion`/`@challenger`), retraining K7, pembaruan bobot champion, dan `MODEL_CARD.md` |
| Vania Claresta | 123450029 | [vaniaclrstaa](https://github.com/vaniaclrstaa) | **K4 (Serving & Containerisasi):** FastAPI serving (`src/serving/app.py`), logging JSONL, `Dockerfile`, `docker-compose.yml`, aplikasi `streamlit_app.py`, dan `reports/k4/` |
| Raihana Adelia Putri | 123450041 | [raihanaadelia41](https://github.com/raihanaadelia41) | **K5 (CI/CD & Testing) & Deployment:** Inisiasi repo, deployment Streamlit Cloud, workflow GitHub Actions (`.github/workflows/ci.yml`), CD ke GHCR, unit tests (`tests/`), badge README, dan `reports/k5/` |
| Iqfina Haula Halika | 123450076 | [iqfinahalika](https://github.com/iqfinahalika) | **K6 (Monitoring & Drift) & Dokumentasi README:** Deteksi drift (`src/monitoring/drift_report.py`), metrik & laporan `reports/k6/`, serta penyusunan/pembaruan `README.md` |
| Arielva Simon Siahaan | 123450105 | [arielvaa](https://github.com/arielvaa) | **K1 & K2 (Data & Experiment Tracking):** Persiapan & validasi dataset (`build_dataset.py`, DVC), tracking dataset & 13 eksperimen training/Optuna di MLflow (`src/experiments/`) |


## Dokumentasi dan Hasil Proyek

| Dokumen | Tautan |
|---|---|
| Laporan Akhir | [Laporan.pdf](Laporan.pdf) |
| Slide Presentasi | [Slide.pdf](Slide.pdf) |
| Video Demo | [Google Drive](https://drive.google.com/drive/folders/1aGPmb4ijDPhOlFtBGBh-YLToCaYw3vJa?usp=sharing) |
| Lembar Kontribusi | [README.md](README.md) |

---
## Latar Belakang
Rambu lalu lintas merupakan salah satu sarana untuk memberikan informasi, peringatan, perintah, dan larangan kepada pengguna jalan. Pemahaman terhadap rambu lalu lintas diperlukan agar pengguna jalan dapat mengambil keputusan yang sesuai dengan kondisi jalan dan peraturan yang berlaku.
Penelitian mengenai tingkat pemahaman rambu peringatan di DKI Jakarta oleh Yanto dan Lu (2019) melibatkan 100 pengendara serta menguji pemahaman terhadap 37 rambu peringatan. Hasil penelitian menunjukkan bahwa tingkat pemahaman pada 22 dari 37 rambu berada di bawah 67%. Temuan tersebut menunjukkan adanya rambu-rambu tertentu yang masih kurang dipahami oleh sebagian responden dalam penelitian tersebut. Namun, hasil ini tidak dapat digeneralisasi sebagai tingkat pemahaman seluruh masyarakat Indonesia.
Berdasarkan permasalahan tersebut, diperlukan teknologi berbasis computer vision yang dapat membantu mengenali rambu lalu lintas Indonesia secara otomatis melalui gambar. Teknologi object detection dapat digunakan untuk mendeteksi lokasi rambu sekaligus mengidentifikasi jenisnya, sehingga dapat dikembangkan sebagai media pendukung edukasi dan pengenalan rambu lalu lintas.
Project ini mengembangkan dan membandingkan model YOLOv8 dan YOLOv11 untuk mendeteksi rambu lalu lintas Indonesia serta menerapkan Machine Learning Operations (MLOps) melalui pengelolaan eksperimen, pencatatan metrik, penyimpanan artifacts, evaluasi, dan pemilihan model terbaik.

## Rumusan Masalah
1. Bagaimana mengembangkan model object detection menggunakan YOLOv8 dan YOLOv11 untuk mendeteksi serta mengidentifikasi rambu lalu lintas Indonesia?
2. Bagaimana membandingkan performa YOLOv8 dan YOLOv11 berdasarkan precision, recall, mAP, serta efisiensi komputasi pada dataset yang sama?
3. Bagaimana menerapkan MLOps untuk mengelola eksperimen training, mencatat parameter dan metrik, menyimpan model, serta mendukung reproducibility?
4. Bagaimana menguji kemampuan model dalam mendeteksi rambu lalu lintas pada data baru dengan variasi kondisi pencahayaan, sudut pengambilan gambar, jarak, dan lingkungan?

## Tujuan  Penelitian
1. Mengembangkan model object detection rambu lalu lintas Indonesia menggunakan YOLOv8 dan YOLOv11.
2. Membandingkan performa dan efisiensi kedua model berdasarkan metrik evaluasi object detection.
3. Menerapkan pipeline MLOps untuk experiment tracking, model management, evaluasi, dan pemilihan model terbaik.
4. Menguji generalisasi model terhadap data baru sebagai dasar pengembangan media pendukung edukasi pengenalan rambu lalu lintas.

---

## Dataset dan Rencana Simulasi Data Baru
### Sumber Dataset
Dataset utama yang digunakan adalah **Traffic Sign in Indonesia Detection** yang dipublikasikan oleh Putri Mawaring Wening melalui Roboflow Universe.
- **Sumber:** Roboflow Universe ([Putri Mawaring Wening](https://universe.roboflow.com/putri-mawaring-wening-lwwcx/traffic-sign-in-indonesia-detection))
- **Versi & Lisensi:** Version 3 (8 Juni 2023) · CC BY 4.0
- **Task & Format:** Object Detection · Anotasi format YOLO (`640 × 640` piksel)
- **Ukuran Dataset Sumber (v3):** 4.649 citra original → 11.157 citra setelah *auto-orient*, *resize* `640 × 640`, dan augmentasi (*brightness*, *blur*, *noise*)
- **Jumlah Kelas:** 30 kelas rambu lalu lintas Indonesia

### Daftar 30 Kelas Rambu
- **Rambu Larangan:** Dilarang Belok Kanan, Dilarang Berhenti, Dilarang Berjalan Terus, Dilarang Masuk, Dilarang Mendahului, Dilarang Parkir, Dilarang Putar Balik, Larangan Kecepatan - 30km-jam, Larangan Kecepatan - 40km-jam, Larangan Kendaraan MST - 10 Ton.
- **Rambu Peringatan:** Banyak Anak-Anak, Hati-Hati, Jalur Penyebrangan, Lampu Lalu Lintas, Persimpangan 3 Prioritas, Persimpangan 3 Sisi Kanan Prioritas, Persimpangan 3 Sisi Kiri Prioritas, Persimpangan Empat.
- **Rambu Perintah:** Perintah Ikuti Bundaran, Perintah Jalur Sepeda, Perintah Lajur Kiri, Perintah Pilih Satu Jalur.
- **Rambu Petunjuk:** Balai Pertolongan Pertama, Gereja, Masjid, Pemberhentian Bus, Putar Balik, Rumah Sakit, SPBU, Tempat Parkir.

### Pembagian Dataset Pipeline (`data/processed_v2`)
Untuk kebutuhan eksperimen dan simulasi operasional MLOps, dipilih subset deterministik sebanyak **500 citra aktual** (berdasarkan 500 *source group*, `random_state = 42`) menggunakan metode *multilabel stratification* agar representasi 30 kelas tetap terjaga di setiap subset, lalu dikelola dengan **DVC** (`data/processed_v2.dvc`):

| Subset | Jumlah Gambar | Jumlah Anotasi | Status Validasi | Peran dalam Pipeline |
|---|---:|---:|---|---|
| train | 284 | 297 | `VALID` | Training model (K2) & baseline referensi drift (K6) |
| valid | 86 | 89 | `VALID` | Validasi perbandingan arsitektur & tuning Optuna (K2) |
| test | 39 | 42 | `VALID` | Evaluasi akhir performa model |
| batch_new | 91 | 94 | `VALID` | Simulasi data baru untuk monitoring drift & evaluasi lanjutan (K6–K7) |
| **Total** | **500** | **522** | **`VALID`** | - |

### Informasi Dataset Version 3
Dataset original berjumlah 4.649 gambar, sedangkan versi 3 berjumlah 11.157 gambar setelah proses preprocessing dan augmentasi. Preprocessing yang diterapkan mencakup auto-orient dan resize menjadi 640 × 640 piksel. Augmentasi mencakup variasi brightness, blur, dan noise.

## Arsitektur Pipeline MLOps (K1–K7)

Pipeline MLOps pada proyek ini mengintegrasikan seluruh siklus pengembangan model dari pengelolaan dataset, eksperimen, serving, CI/CD, pemantauan drift, hingga evaluasi lanjutan dan retraining:
<img width="2552" height="1535" alt="pipeline_architecture" src="https://github.com/user-attachments/assets/41f701d9-1db9-494e-b873-c4813dbf65f3" />

### Ringkasan Tahapan Pipeline (K1–K7)

| Tahap | Fokus | Komponen Utama | Dokumentasi / Output |
|---|---|---|---|
| **K1** | Data Versioning & Validation | `build_dataset.py`, `src/data/validate.py`, DVC | `reports/k1/`, `data/processed_v2.dvc` |
| **K2** | Experiment Tracking & Tuning | `src/experiments/*`, Ultralytics, Optuna, MLflow (13 runs, 284 train) | [reports/k2/README.md](reports/k2/README.md), `mlflow.db` |
| **K3** | Model Registry | `src/experiments/register_models.py`, alias `@champion` (v1) & `@challenger` (v2) | [reports/k3/README.md](reports/k3/README.md), `models/champion/best.pt` |
| **K4** | Serving & Containerization | `src/serving/app.py`, `Dockerfile`, `docker-compose.yml`, `streamlit_app.py` | [reports/k4/README.md](reports/k4/README.md), `logs/predictions.jsonl` |
| **K5** | CI/CD & Automated Testing | `.github/workflows/ci.yml`, `tests/*`, `ruff`, `pytest` | [reports/k5/README.md](reports/k5/README.md) |
| **K6** | Monitoring & Drift Detection | `src/monitoring/drift_report.py`, `GET /metrics` (PSI, KS, JSD, SLA) | [reports/k6/README.md](reports/k6/README.md), `reports/k6/` |
| **K7** | Retraining dengan Batch Baru & Registry | Retrain 13 runs (`train` 284 + `batch_new` 91 = 375 citra), update `@champion` (v3, mAP50-95 `0.7970`) & `@challenger` (v4, mAP50-95 `0.7785`) | [reports/k7/README.md](reports/k7/README.md), `reports/k7/` |

## Cara Menjalankan Proyek dari Nol
### 1. Clone Repository
```powershell
git clone -b lavier https://github.com/raihanaadelia41/mlops-kelompok-08.git
cd mlops-kelompok-08
```

### 2. Siapkan Virtual Environment Python
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

- **Untuk menjalankan aplikasi Streamlit:**
  ```powershell
  pip install -r requirements.txt
  ```
- **Untuk menjalankan FastAPI serving lokal & automated tests:**
  ```powershell
  pip install -r requirements-serving.txt pytest httpx ruff
  ```

### 3. Tarik Dataset dengan DVC (`dvc pull`)
Dataset terversi (`data/processed_v2`) dikelola menggunakan DVC (`data/processed_v2.dvc`) dengan remote lokal `../../dvc-storage` (lihat `.dvc/config`):

```powershell
dvc pull
```

> **Catatan:** Jika remote `../../dvc-storage` tidak tersedia secara lokal, unduh folder `processed_v2` ke direktori `data/processed_v2`, lalu validasi struktur dataset dengan:
> ```powershell
> python -m src.data.validate --dataset-dir data/processed_v2 --report-dir reports/k1 --expected-classes 30
> ```

### 4. Jalankan API Serving dengan Docker Compose (`K4`)
Pastikan Docker Desktop sudah berjalan, lalu build dan jalankan container:

```powershell
docker compose up --build -d
```

Verifikasi layanan API di port `8000`:
- Health check: `http://localhost:8000/health`
- Swagger UI: `http://localhost:8000/docs`
- Live telemetry metrics: `http://localhost:8000/metrics`

Contoh uji endpoint `/health`:
```powershell
curl http://localhost:8000/health
```

Menghentikan container:
```powershell
docker compose down
```

### 5. Jalankan Aplikasi Web Streamlit (Opsional)
Demo web interaktif untuk mengunggah gambar dan melihat hasil deteksi rambu lalu lintas Indonesia beserta bounding box, nama kelas, confidence, dan koordinatnya:

- **Aplikasi Publik:** [Deteksi Rambu Lalu Lintas Indonesia](https://mlops-kelompok-08-q6invb6tbeun2qthhbvmhb.streamlit.app/)
- **Jalankan Lokal:**
  ```powershell
  pip install -r requirements.txt
  streamlit run streamlit_app.py
  ```

### 6. Jalankan Monitoring & Drift Report (`K6`)
```powershell
python -m src.monitoring.drift_report --mode auto
```
Atau jalankan evaluasi eksplisit pada `train` vs `batch_new`:
```powershell
python -m src.monitoring.drift_report --mode dataset --reference-split train --target-split batch_new --run-inference
```
Hasil laporan tersimpan di `reports/k6/` (`drift_report.json`, `drift_summary.csv`, `drift_report.html`).

### 7. Jalankan Lint & Automated Testing (`K5`)
```powershell
ruff check src tests streamlit_app.py --select E9,F63,F7,F82
python -m pytest -v
```

### 8. Buka MLflow UI (Opsional)
```powershell
mlflow ui --backend-store-uri sqlite:///mlflow.db
```
Akses di browser melalui `http://127.0.0.1:5000`.

### Rencana Persiapan Data
Tahapan persiapan dataset yang direncanakan:
1. Mengunduh dataset dari Roboflow Universe menggunakan format YOLO.
2. Memeriksa struktur direktori, label, bounding box, dan distribusi kelas.
3. Memeriksa duplikasi serta kemungkinan kebocoran data antara train, validation, dan test.
4. Menyamakan preprocessing dan konfigurasi dataset untuk YOLOv8 serta YOLOv11.
5. Menggunakan pembagian data yang sama pada kedua model agar perbandingan adil.
6. Menyimpan informasi versi dataset dan konfigurasi preprocessing untuk kebutuhan reproducibility.

### Rencana Simulasi dan Pengumpulan Data Baru
Data baru akan dianotasi menggunakan bounding box dengan kelas yang disesuaikan dengan 30 kelas dataset utama. Apabila ditemukan rambu di luar kelas yang tersedia, data tersebut akan dicatat terlebih dahulu dan tidak dipaksakan ke kelas yang salah.
Data baru akan digunakan sebagai **external test dataset** untuk mengukur kemampuan generalisasi model pada kondisi yang berbeda dari dataset training. Data ini tidak digunakan untuk training maupun tuning model sebelum evaluasi final.
Selain pengumpulan gambar nyata, augmentasi data seperti perubahan brightness, contrast, blur, noise, rotasi terbatas, dan transformasi perspektif dapat digunakan pada data training untuk mensimulasikan variasi kondisi pengambilan gambar. Augmentasi tidak dilakukan pada data test.

---
## Metrik Evaluasi Utama dan Ambang Minimum Promosi Model

Evaluasi dilakukan pada YOLOv8 dan YOLOv11 menggunakan dataset test yang sama. Metrik utama meliputi precision, recall, mAP@0.5, mAP@0.5:0.95, serta efisiensi komputasi.
Ambang berikut merupakan **target minimum internal project** yang ditentukan untuk proses evaluasi dan promosi model, bukan standar resmi object detection.

| Metrik | Ambang Minimum | Alasan |
|---|---:|---|
| Precision | ≥ 0.70 | Mengurangi prediksi rambu yang salah atau false positive. |
| Recall | ≥ 0.70 | Memastikan model mampu menemukan sebagian besar rambu yang terdapat pada gambar. |
| mAP@0.5 | ≥ 0.75 | Mengukur kualitas deteksi objek pada toleransi IoU 0.5. |
| mAP@0.5:0.95 | ≥ 0.45 | Menilai ketepatan bounding box pada rentang IoU yang lebih ketat. |
| External Test Recall | ≥ 0.60 | Memastikan model masih mampu mendeteksi rambu pada data baru dengan kondisi berbeda. |
| Inference Time | ≤ 100 ms/image | Menargetkan inferensi yang cukup cepat untuk demo interaktif pada perangkat pengujian. |

### Ketentuan Promosi Model

Model dapat dipromosikan menjadi **Best Model** apabila:
1. Memenuhi seluruh ambang minimum metrik utama pada test dataset.
2. Memenuhi ambang minimum external test recall.
3. Tidak menunjukkan kegagalan ekstrem pada kelas tertentu, yang diperiksa melalui class-wise evaluation.
4. Memiliki hasil eksperimen yang tercatat dan dapat direproduksi melalui MLflow.
5. Memiliki artifacts model dan konfigurasi training yang tersimpan.

Di antara model yang lolos kriteria tersebut, pemilihan dilakukan berdasarkan kombinasi mAP@0.5:0.95, recall, inference time, dan ukuran model. Model dengan mAP lebih tinggi belum tentu dipilih apabila peningkatan performanya tidak sebanding dengan biaya komputasi.

### Metrik Tambahan
- F1-score
- Per-class precision dan recall
- Confusion matrix
- Training time
- Model size
- FPS (Frames Per Second), apabila pengujian video dilakukan

---
## MLflow Experiment Tracking & Model Registry

Seluruh eksperimen (30 runs pada `K2-Experiment-Tracking` dan tracking dataset pada `K1-Data-Versioning` / `K1-Data-Versioning-v2`) serta registrasi model dicatat pada `mlflow.db`.

- **Serving Alias URI:** `models:/TrafficSignDetector@champion`
- **Champion (`@champion`):** Version 3 — YOLOv8s Architecture K7 (Run ID: `702dfb92a51d4072a26f3d12dfc2f24a`)
- **Challenger (`@challenger`):** Version 4 — YOLOv8s Optuna 10ep Trial 03 K7 (Run ID: `9ec1bda9ec1d47a8b0406ae2ce2059a8`)
- **Akses UI Lokal:** Jalankan `mlflow ui --backend-store-uri sqlite:///mlflow.db --workers 1` lalu buka `http://127.0.0.1:5000`

### Screenshot MLflow UI

**Experiment Runs (`K2-Experiment-Tracking`):**  
![MLflow Experiment Tracking](reports/k7/Experiment-Tracking.png)

**Model Registry (`TrafficSignDetector`):**  
![MLflow Model Registry](reports/k7/TrafficSignDetector.png)

---

## Hasil Evaluasi Model: v1 (K2) vs v2 (K7)

Evaluasi dilakukan pada *validation set* yang sama (86 citra, 30 kelas) dengan metrik utama `mAP50-95`. Penambahan 91 citra `batch_new` pada tahap K7 (total 375 citra latih) meningkatkan performa hampir seluruh kandidat model dibanding versi awal K2 (284 citra latih).

### Perbandingan Konfigurasi & Model Terpilih

| Aspek | Versi 1 (K2 / K3) | Versi 2 (K7) |
|---|---|---|
| **Data Training** | 284 citra (`train`) | 375 citra (`train` + `batch_new`) |
| **Data Validation / Test** | 86 / 39 citra | 86 / 39 citra |
| **Champion (`@champion`)** | YOLOv8s Architecture (Registry v1) | YOLOv8s Architecture (Registry v3) |
| **Challenger (`@challenger`)** | YOLOv8s Optuna 10ep Trial 03 (Registry v2) | YOLOv8s Optuna 10ep Trial 03 (Registry v4) |

### Perbandingan Metrik Model Utama (v1 vs v2)

| Model / Kandidat | Status | Precision (v1 → v2) | Recall (v1 → v2) | mAP50 (v1 → v2) | mAP50-95 (v1 → v2) | Selisih mAP50-95 |
|---|---|---:|---:|---:|---:|---:|
| **YOLOv8s Architecture** | `@champion` | 0.7094 → **0.7556** | 0.7036 → **0.7752** | 0.8312 → **0.8690** | 0.7705 → **0.7970** | **+0.0265** |
| **YOLOv8s Optuna 10ep Trial 03** | `@challenger` | 0.6260 → **0.7501** | 0.7281 → **0.7725** | 0.7872 → **0.8474** | 0.7299 → **0.7785** | **+0.0486** |
| **Baseline YOLOv8n** | Kandidat | 0.4774 → 0.5995 | 0.5423 → 0.6122 | 0.5758 → 0.7117 | 0.5049 → 0.6427 | +0.1378 |
| **YOLO11n Architecture** | Kandidat | 0.5547 → 0.5161 | 0.5239 → 0.6890 | 0.5990 → 0.6925 | 0.5426 → 0.6058 | +0.0632 |
| **YOLOv8s Optuna 5ep Trial 04** | Terbaik 5ep | 0.5146 → 0.5552 | 0.5487 → 0.6709 | 0.6129 → 0.6931 | 0.5709 → 0.6432 | +0.0723 |

> **Ringkasan:** Model `champion` YOLOv8s v2 (`Registry v3`) melampaui seluruh ambang minimum metrik pada validation set (`Precision ≥ 0.70`, `Recall ≥ 0.70`, `mAP@0.5 ≥ 0.75`, `mAP@0.5:0.95 ≥ 0.45`) dan dipromosikan ke `models/champion/best.pt`. Detail lengkap perbandingan seluruh 13 run tersedia di [reports/k7/README.md](reports/k7/README.md).
