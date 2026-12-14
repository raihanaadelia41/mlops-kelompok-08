# K5 - CI/CD Pipeline dan Automated Testing

## 1. Gambaran Umum

Tahap K5 mengimplementasikan pipeline Continuous Integration dan Continuous Deployment (CI/CD) menggunakan GitHub Actions untuk memastikan kualitas kode, pengujian otomatis, verifikasi container Docker, serta publikasi image secara otomatis ketika perubahan digabungkan ke branch utama `lavier`.

## 2. Arsitektur Pipeline CI/CD

Workflow didefinisikan pada `.github/workflows/ci.yml` dengan dua pemicu utama:
- **Setiap `push`** ke repository.
- **Setiap `pull_request`** yang ditujukan ke branch `lavier`.

Pipeline terdiri dari dua job:

### Job 1: CI (`Lint, Test & Docker Build`)
Berjalan pada `ubuntu-latest` dengan Python 3.12 dan menjalankan tahapan berikut:
1. Checkout repository dan instalasi dependensi sistem (`libgl1`, `libglib2.0-0`) serta dependensi Python.
2. **Linting & Syntax Check:** memeriksa error sintaks dan aturan kritis menggunakan `ruff check src tests streamlit_app.py --select E9,F63,F7,F82`.
3. **Automated Testing:** menjalankan seluruh unit test menggunakan `python -m pytest -v`.
4. **Docker Build Verification:** memverifikasi bahwa `Dockerfile` dapat di-build tanpa error (`docker build -t mlops-kelompok-08:ci-test .`).

### Job 2: CD (`Build & Push Docker Image to GHCR`)
Berjalan otomatis **hanya setelah job CI lolos** dan **event berupa `push` ke branch `lavier`**:
1. Login ke GitHub Container Registry (`ghcr.io`) menggunakan `GITHUB_TOKEN`.
2. Mengekstrak metadata tag (`latest` dan commit SHA).
3. Melakukan build dan push Docker image ke `ghcr.io/raihanaadelia41/mlops-kelompok-08`.

## 3. Automated Testing (`tests/`)

Konfigurasi pengujian didefinisikan pada `pytest.ini` (`pythonpath = .` dan `testpaths = tests`) dan mencakup 9 unit test pada dua file:

- `tests/test_api.py`:
  - Memeriksa keberadaan artefak utama (`models/champion/best.pt`, `streamlit_app.py`, `Dockerfile`, `requirements.txt`, `requirements-serving.txt`).
  - Menguji endpoint `GET /health` (`200 OK`, status `healthy`, `TrafficSignDetector`, alias `champion`).
  - Menguji validasi endpoint `POST /predict` untuk input JSON tidak valid (`422`), string Base64 tidak valid (`400`), byte non-gambar (`400`), dan gambar valid (`200 OK` beserta format `detections`, `total_detections`, serta penulisan log JSONL).
- `tests/test_data.py`:
  - Menguji fungsi `validate_split` pada `src/data/validate.py` untuk skenario dataset valid (`VALID`), gambar tanpa label (`INVALID`), dan `class_id` di luar rentang kelas (`INVALID`).

Menjalankan pengujian secara lokal:

```powershell
python -m pytest -v
```

## 4. Status Badge dan Container Image

Status pipeline CI/CD ditampilkan langsung pada bagian atas `README.md` menggunakan badge GitHub Actions untuk branch `lavier`:

```markdown
[![CI/CD Pipeline](https://github.com/raihanaadelia41/mlops-kelompok-08/actions/workflows/ci.yml/badge.svg?branch=lavier)](https://github.com/raihanaadelia41/mlops-kelompok-08/actions/workflows/ci.yml)
```

Setelah PR ke `lavier` di-merge dan job CD selesai, Docker image API serving tersedia di GitHub Packages:

```powershell
docker pull ghcr.io/raihanaadelia41/mlops-kelompok-08:latest
```