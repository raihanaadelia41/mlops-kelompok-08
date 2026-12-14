# K4 - Serving dan Containerisasi

## 1. Gambaran Umum

Tahap K4 mengimplementasikan model Traffic Sign Detection menjadi REST API menggunakan FastAPI dan Docker. Model yang digunakan adalah model champion hasil tahap sebelumnya.

API menyediakan endpoint untuk memeriksa status layanan dan melakukan deteksi rambu lalu lintas pada gambar. Setiap request prediksi dicatat dalam file log, baik berhasil maupun gagal.

## 2. Teknologi dan Arsitektur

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

## 4. Endpoint API

### GET /health

Digunakan untuk memeriksa status layanan dan informasi model aktif.

Request:

    curl http://localhost:8000/health

Contoh respons:

    {
      "status": "healthy",
      "model_name": "TrafficSignDetector",
      "model_alias": "champion",
      "model_version": "1"
    }

### POST /predict

Digunakan untuk melakukan deteksi objek pada gambar dengan input berformat Base64.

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

Setiap request pada endpoint `/predict` dicatat dalam format JSON Lines (JSONL), baik request berhasil maupun gagal.

Lokasi file:

    logs/predictions.jsonl

Informasi yang dicatat:
- Timestamp dalam UTC.
- Status request.
- HTTP status code.
- SHA256 gambar input jika tersedia.
- Ukuran dan dimensi gambar jika berhasil dibaca.
- Hasil prediksi jika berhasil.
- Pesan kesalahan jika request gagal.
- Nama, alias, dan versi model.

Status logging:
- success: prediksi berhasil (HTTP 200).
- failed: input JSON tidak valid (HTTP 422).
- failed: gambar tidak valid (HTTP 400).
- failed: terjadi kesalahan saat prediksi (HTTP 500).

Data Base64 mentah tidak disimpan dalam log.

File log menggunakan bind mount Docker Compose sehingga tetap tersedia pada folder proyek setelah container dihentikan.

Pemeriksaan log:

    cat logs/predictions.jsonl

## 6. Pengujian

Pengujian dilakukan melalui Docker Playground.

| Pengujian | Hasil |
|---|---|
| Docker image berhasil dibangun | Berhasil |
| Container berjalan melalui Docker Compose | Berhasil |
| GET /health | Berhasil, HTTP 200 |
| POST /predict dengan gambar uji | Berhasil, HTTP 200 |
| Input JSON kosong | Berhasil ditolak, HTTP 422 |
| Base64 tidak valid | Berhasil ditolak, HTTP 400 |
| Logging prediksi berhasil | Berhasil |
| Logging request gagal | Berhasil |
| Persistensi file log | Berhasil |

Gambar sintetis digunakan untuk menguji alur inferensi API. Hasil deteksi kosong pada gambar tersebut tidak digunakan sebagai ukuran performa model.

## 7. Struktur Direktori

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
