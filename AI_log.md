# AI Usage Log — Kelompok 8 (Tim LAVIER)

Dokumen ini mencatat penggunaan asisten AI selama pengerjaan proyek MLOps Deteksi Rambu Lalu Lintas Indonesia, mencakup tujuan penggunaan, ringkasan interaksi, hasil yang digunakan, serta proses verifikasi oleh masing-masing anggota.

---

## 1. Raihana Adelia Putri (123450041 / `@raihanaadelia41`)

- **Fokus Tugas:** Inisiasi Repository, Deployment Streamlit Cloud, K5 (CI/CD Pipeline & Automated Testing), serta Audit Dokumentasi & Draf Laporan Teknis.
- **Alat AI yang Digunakan:** Antigravity AI Assistant
- **Periode:** 13–16 Desember 2026

| Tanggal | Topik / Tujuan Bantuan AI | Ringkasan Output AI yang Digunakan | Modifikasi & Verifikasi oleh Anggota |
|---|---|---|---|
| 13–14 Des 2026 | Konfigurasi GitHub Token, `.venv`, dan Standardisasi Branch `lavier` | Panduan scope PAT GitHub (`repo` + `workflow`), aktivasi `.venv` di PowerShell, dan perintah rename branch utama `123450041-raihana` → `lavier` beserta sinkronisasi tracking remote. | Memverifikasi aplikasi Streamlit Cloud tetap berjalan normal, dan memastikan `git status` lokal terhubung ke `origin/lavier`. |
| 14 Des 2026 | Pembuatan Automated Tests & Pipeline CI/CD (K5) | Menyusun skrip `tests/test_api.py`, `tests/test_data.py`, `.github/workflows/ci.yml` (lint `ruff`, `pytest`, `docker build`, dan CD otomatis ke GHCR), badge `README.md`, serta draf `reports/k5/README.md`. | Meninjau dan menyalin kode ke branch `k5-cicd` dan `k5-report`; memperbaiki error koleksi test (`No module named 'src'`) melalui `pytest.ini` dan memperbaiki perintah menjadi `python -m pytest -v`; memverifikasi seluruh job GitHub Actions lolos hijau pada PR #10 dan PR #11 sebelum merge ke `lavier`. |
| 14 Des 2026 | Panduan Sinkronisasi Tim untuk Tahap K6 & K7 | Menyusun panduan langkah clone/pull branch `lavier`, penyiapan dataset sample `data/processed_v2`, serta alur pengerjaan lanjutan K6–K7. | Membagikan instruksi yang sesuai dengan struktur repo (`data/README.md` dan `src/experiments/`) kepada anggota tim. |
| 16 Des 2026 | Audit `README.md` & `MODEL_CARD.md`, Penyiapan MLflow UI, dan Draf Laporan Teknis | Mengaudit item wajib `README.md`/`MODEL_CARD.md`, menyusun tabel perbandingan hasil v1 vs v2, tabel pembagian tugas dari riwayat commit, draf Laporan Teknis 8 bab, serta troubleshooting instalasi & server `mlflow ui` (`--default-timeout=300`, `--workers 1`). | Memverifikasi kesesuaian seluruh angka metrik dengan laporan `reports/k1`–`k7`, menjalankan MLflow UI lokal pada `sqlite:///mlflow.db`, serta menyesuaikan draf pembagian tugas dan laporan dengan kondisi aktual tim. |

---

## 2. Lidia Natasyah Marpaung (123450015 / `@LidiaNatasyah`)

- **Fokus Tugas:** Dokumentasi K2, K3 (Model Registry), K7 (Retraining & Update Registry), dan `MODEL_CARD.md`.
- **Alat AI yang Digunakan:** *(isi sesuai alat yang digunakan)*
- **Periode:** *(isi tanggal)*

| Tanggal | Topik / Tujuan Bantuan AI | Ringkasan Output AI yang Digunakan | Modifikasi & Verifikasi oleh Anggota |
|---|---|---|---|
| *DD Des 2026* | *Contoh: Penyusunan `MODEL_CARD.md` / skrip K7* | *(isi ringkasan output)* | *(isi hasil pengecekan & verifikasi manual)* |

---

## 3. Vania Claresta (123450029 / `@vaniaclrstaa`)

- **Fokus Tugas:** K4 (FastAPI Serving, Logging JSONL, Dockerfile, Docker Compose, dan Aplikasi Streamlit).
- **Alat AI yang Digunakan:** *(isi sesuai alat yang digunakan)*
- **Periode:** *(isi tanggal)*

| Tanggal | Topik / Tujuan Bantuan AI | Ringkasan Output AI yang Digunakan | Modifikasi & Verifikasi oleh Anggota |
|---|---|---|---|
| *DD Des 2026* | *Contoh: API `/predict` FastAPI / `Dockerfile`* | *(isi ringkasan output)* | *(isi hasil pengecekan & verifikasi manual)* |

---

## 4. Iqfina Haula Halika (123450076 / `@iqfinahalika`)

- **Fokus Tugas:** K6 (Monitoring, Telemetry `/metrics`, Drift Detection) dan Penyusunan `README.md`.
- **Alat AI yang Digunakan:** *(isi sesuai alat yang digunakan)*
- **Periode:** *(isi tanggal)*

| Tanggal | Topik / Tujuan Bantuan AI | Ringkasan Output AI yang Digunakan | Modifikasi & Verifikasi oleh Anggota |
|---|---|---|---|
| *DD Des 2026* | *Contoh: Implementasi PSI/KS/JSD di `drift_report.py`* | *(isi ringkasan output)* | *(isi hasil pengecekan & verifikasi manual)* |

---

## 5. Arielva Simon Siahaan (123450105 / `@arielvaa`)

- **Fokus Tugas:** K1 (Dataset Sampling, Validasi, DVC) dan K2 (Experiment Tracking & Optuna Tuning di MLflow).
- **Alat AI yang Digunakan:** *(isi sesuai alat yang digunakan)*
- **Periode:** *(isi tanggal)*

| Tanggal | Topik / Tujuan Bantuan AI | Ringkasan Output AI yang Digunakan | Modifikasi & Verifikasi oleh Anggota |
|---|---|---|---|
| *DD Des 2026* | *Contoh: Script sampling `build_dataset.py` / Optuna* | *(isi ringkasan output)* | *(isi hasil pengecekan & verifikasi manual)* |