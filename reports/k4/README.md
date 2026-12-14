# K4 - Serving dan Containerisasi

## 1. Gambaran Umum

Tahap K4 mengimplementasikan model Traffic Sign Detection ke dalam REST API menggunakan FastAPI dan Docker. Model yang digunakan adalah model champion hasil tahap sebelumnya.

Layanan menyediakan endpoint untuk memeriksa status API dan melakukan prediksi gambar rambu lalu lintas. Setiap prediksi yang berhasil diproses dicatat dalam file log.

## 2. Arsitektur Serving

Komponen yang digunakan:
- FastAPI sebagai REST API.
- Pydantic untuk validasi input JSON.
- Ultralytics YOLO untuk inferensi model.
- Docker untuk containerisasi.
- Docker Compose untuk menjalankan layanan.
- JSONL untuk menyimpan log request.

Informasi model:
- Nama: TrafficSignDetector
- Alias: champion
- Versi: 1
- File bobot: models/champion/best.pt

File bobot merupakan salinan model champion yang diekspor dari MLflow Registry. Container memuat file bobot tersebut secara langsung.

## 3. Menjalankan Layanan

Build dan jalankan container:

    docker compose up --build -d

Periksa container:

    docker ps

Lihat log layanan:

    docker compose logs -f

Hentikan layanan:

    docker compose down

API berjalan pada port 8000.

- JSONL untuk menyimpan log prediksi.

Model yang digunakan:
- Nama: TrafficSignDetector
- Alias: champion
- Versi: 1
- File: models/champion/best.pt

Model menggunakan salinan bobot hasil ekspor model champion dari MLflow Registry. Container memuat file bobot tersebut secara langsung.

## 3. Menjalankan Layanan

Jalankan perintah:

    docker compose up --build -d

Memeriksa container:

    docker ps

Melihat log:

    docker compose logs -f

Menghentikan layanan:

    docker compose down

## 4. Endpoint API

### GET /health

Memeriksa status layanan dan informasi model aktif.

Contoh:

    curl http://localhost:8000/health

Respons:

    {
      "status": "healthy",
      "model_name": "TrafficSignDetector",
      "model_alias": "champion",
      "model_version": "1"
    }

### POST /predict

Digunakan untuk melakukan deteksi objek pada gambar dengan input berformat Base64.
Melakukan deteksi objek pada gambar yang dikirim dalam format Base64.

Format input:

    {
      "image_base64": "BASE64_ENCODED_IMAGE"
    }

Contoh membuat request menggunakan Python:

    import base64
    import json

    with open("test_sign.png", "rb") as file:
        encoded = base64.b64encode(file.read()).decode()

    with open("request.json", "w") as file:
        json.dump({"image_base64": encoded}, file)

Contoh mengirim request:

    curl -X POST http://localhost:8000/predict \
    -H "Content-Type: application/json" \
    -d @request.json

Respons prediksi memuat:
- Nama, alias, dan versi model.
- Nama model, alias, dan versi.
- ID kelas objek.
- Nama kelas objek.
- Confidence score.
- Bounding box.
- Total deteksi.

Kode HTTP yang digunakan:
- 200: prediksi berhasil.
- 400: gambar atau Base64 tidak valid.
- 422: input JSON tidak memenuhi validasi.
- 500: terjadi kesalahan saat prediksi.

Dokumentasi interaktif tersedia melalui:

    http://localhost:8000/docs

## 5. Prediction Logging

Setiap prediksi yang berhasil diproses dicatat dalam format JSON Lines (JSONL).

Lokasi:

    logs/predictions.jsonl

Informasi yang dicatat:
- Timestamp dalam UTC.
- SHA256 gambar input.
- Ukuran file gambar.
- Dimensi gambar.
- Hasil prediksi.
- Nama, alias, dan versi model.

Log disimpan menggunakan bind mount Docker Compose sehingga tetap tersedia pada folder proyek setelah container dihentikan.

Pemeriksaan log:

    cat logs/predictions.jsonl

## 6. Pengujian

Pengujian dilakukan melalui Docker Playground.

| Pengujian | Hasil |
|---|---|
| Docker image berhasil dibangun | Berhasil |
| Container berjalan melalui Docker Compose | Berhasil |
| GET /health | Berhasil |
| POST /predict dengan gambar uji | Berhasil |
| Validasi input kosong | Berhasil, HTTP 422 |
| Prediction logging | Berhasil |
| Persistensi log melalui volume | Berhasil |

Gambar sintetis digunakan untuk menguji alur inferensi API. Hasil deteksi kosong pada gambar tersebut tidak digunakan sebagai ukuran performa model.

## 7. Struktur Berkas

    .
    ├── Dockerfile
    ├── docker-compose.yml
    ├── .dockerignore
    ├── requirements-serving.txt
    ├── models/
    │   └── champion/
    │       └── best.pt
    ├── src/
    │   └── serving/
    │       └── app.py
    ├── logs/
    │   └── predictions.jsonl
    └── reports/
        └── k4/
            └── README.md
