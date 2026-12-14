# K6 - Monitoring dan Deteksi Drift

## 1. Gambaran Umum

Tahap K6 mengimplementasikan pemantauan layanan inferensi dan deteksi *data/prediction drift* untuk model champion `TrafficSignDetector` (`models/champion/best.pt`). Evaluasi utama dilakukan dengan membandingkan split referensi `data/processed_v2/train` (284 citra) terhadap batch data masuk baru `data/processed_v2/batch_new` (91 citra) yang disiapkan sejak tahap K1. Modul juga mendukung pemantauan log produksi (`logs/predictions.jsonl`) dan mode simulasi (`--mode simulate`).

## 2. Pembaruan Telemetry pada Serving API

Endpoint pada `src/serving/app.py` diperbarui untuk mendukung observabilitas produksi:

1. **`POST /predict`**:
   - Mengukur waktu inferensi model (`inference_time_ms`) dan total latensi request (`latency_ms`) menggunakan `time.perf_counter()`.
   - Menghitung statistik visual dasar gambar input (`mean_brightness` dan `contrast_std`) menggunakan `PIL.ImageStat`.
   - Mengembalikan field `inference_time_ms` pada respons JSON dan mencatatnya ke `logs/predictions.jsonl`.
   - Memastikan validasi gambar tetap menggunakan `Image.open` asli sebelum patch Ultralytics agar byte non-gambar langsung mengembalikan HTTP `400` tanpa memicu auto-install `pi-heif`.

2. **`GET /metrics`**:
   - Mengagregasi log dari `logs/predictions.jsonl` dan mengembalikan ringkasan operasional secara *real-time*:
     - Jumlah request (`total_requests`, `success_requests`, `failed_requests`, `error_rate`).
     - Statistik `latency_ms` dan `inference_time_ms` (`avg`, `p50`, `p95`, `max`).
     - Kepatuhan SLA latensi (`sla_latency_threshold_ms: 100.0`, `sla_latency_compliant`) sesuai target `Proposal-LAVIER.md`.
     - Statistik deteksi (`total_detections`, `avg_detections_per_image`, `empty_detection_rate`, `avg_confidence`, dan `class_distribution`).

## 3. Modul Drift Detection (`src/monitoring/drift_report.py`)

Modul mendukung 4 mode eksekusi melalui parameter `--mode`:
- `auto`: Memilih `dataset` jika `data/processed_v2/batch_new` tersedia, `logs` jika `logs/predictions.jsonl` berisi data, atau `simulate` sebagai fallback.
- `dataset`: Membandingkan split referensi (`train`) terhadap `batch_new` (dan menjalankan inferensi model champion dengan flag `--run-inference`).
- `logs`: Menganalisis log JSONL hasil serving (`logs/predictions.jsonl`).
- `simulate`: Menjalankan inferensi pada data sintetis apabila dataset lokal belum tersedia.

Metrik statistik dan ambang evaluasi yang digunakan:

| Aspek | Metrik | Ambang Warning | Ambang Drift / Alert |
|---|---|---:|---:|
| Drift Fitur Numerik | Population Stability Index (PSI) | `>= 0.10` | `>= 0.25` |
| Drift Fitur Numerik | Two-sample KS Test (`p-value`) | `< 0.05` | `< 0.05` (dengan PSI `>= 0.10`) |
| Pergeseran Distribusi Kelas | Jensen-Shannon Divergence (JSD) | `>= 0.10` | `>= 0.25` |
| SLA Latensi Inferensi | P95 `inference_time_ms` | — | `> 100.0 ms` |
| SLA Error Rate | Rasio request gagal | — | `> 5.0%` |
| Kualitas Prediksi | Rasio confidence rendah (`< 0.40`) | — | `> 35.0%` |

## 4. Hasil Evaluasi K6 pada Dataset `processed_v2` (`train` vs `batch_new`)

Perintah yang dijalankan:

```powershell
python -m src.monitoring.drift_report --mode dataset --reference-split train --target-split batch_new --run-inference
```

Ringkasan hasil aktual pada `reports/k6/drift_report.json`:
- **Reference batch:** `processed_v2/train` (`284` citra)
- **Current batch:** `processed_v2/batch_new` (`91` citra)
- **Overall status:** `DRIFT_DETECTED`
- **Retraining recommended:** `True`

### 4.1 Metrik Operasional & SLA (`batch_new`)
- **Error rate:** `0.0%` (`91` sukses, `0` gagal — `error_sla_compliant: true`)
- **Inference time:** Avg = `143.02 ms`, P95 = `204.32 ms`, Max = `262.35 ms` (**`latency_sla_compliant: false`**, melampaui batas `100.0 ms` pada CPU untuk citra `640×640`)
- **Rata-rata confidence box:** `0.6230` (`low_confidence_ratio < 0.4`: `26.85%`)
- **Empty detection rate:** `12.09%`
- **Class distribution shift:** JSD = `0.0483`, TVD = `0.1512` (`OK` — konsisten dengan *multilabel stratification* pada K1)

### 4.2 Hasil Drift per Fitur (`reports/k6/drift_summary.csv`)

| Fitur | Reference (Mean ± Std) | Batch New (Mean ± Std) | PSI | KS Stat (p-value) | Status |
|---|---:|---:|---:|---:|---|
| `width` | `640.0 ± 0.0` | `640.0 ± 0.0` | `0.0000` | `0.0000 (1.0000)` | `OK` |
| `height` | `640.0 ± 0.0` | `640.0 ± 0.0` | `0.0000` | `0.0000 (1.0000)` | `OK` |
| `aspect_ratio` | `1.0 ± 0.0` | `1.0 ± 0.0` | `0.0000` | `0.0000 (1.0000)` | `OK` |
| `mean_brightness` | `93.4024 ± 36.1146` | `91.7035 ± 34.1017` | `0.0951` | `0.0705 (0.8531)` | `OK` |
| `size_bytes` | `86449.89 ± 23674.74` | `86677.54 ± 22091.00` | `0.1330` | `0.0884 (0.6159)` | `WARNING` |
| `contrast_std` | `59.6502 ± 11.6804` | `59.3887 ± 12.1085` | `0.1405` | `0.0885 (0.6145)` | `WARNING` |
| `total_detections` | `1.1866 ± 0.5538` | `1.1868 ± 0.7096` | `0.1625` | `0.0857 (0.6535)` | `WARNING` |
| `avg_confidence` | `0.7672 ± 0.2571` | `0.5780 ± 0.3104` | `0.4533` | `0.3155 (0.0000)` | `DRIFT` |
| `inference_time_ms` | `135.1601 ± 26.7560` | `143.0163 ± 29.6800` | `0.3715` | `0.1417 (0.1121)` | `DRIFT` |

### 4.3 Interpretasi & Rekomendasi
1. **Karakteristik input visual** (`width`, `height`, `mean_brightness`) serta **distribusi kelas** (`JSD = 0.0483`) relatif stabil antara `train` dan `batch_new`.
2. **Penurunan confidence prediksi** (`0.7672` -> `0.5780`, `PSI = 0.4533`, `p < 0.0001`) menunjukkan model mengalami penurunan keyakinan pada data baru (`batch_new`) yang belum pernah dilihat saat training, sehingga memicu status `DRIFT_DETECTED` dan rekomendasi *retraining* / evaluasi lanjutan (K7).
3. **Kepatuhan SLA latensi** (`P95 = 204.32 ms > 100.0 ms`) menunjukkan inferensi CPU pada resolusi `640×640` membutuhkan optimasi (misalnya *input resizing* ke `320×320` seperti konfigurasi training K2, ekspor ONNX/TensorRT, atau GPU serving).

Artefak yang dihasilkan di `reports/k6/`:
- `reports/k6/drift_report.json` — laporan lengkap berformat JSON.
- `reports/k6/drift_summary.csv` — ringkasan tabel metrik drift per fitur.
- `reports/k6/drift_report.html` — dashboard laporan HTML mandiri.

## 5. Cara Menjalankan Mode Lain

Untuk menganalisis log API produksi (`logs/predictions.jsonl`):

```powershell
python -m src.monitoring.drift_report --mode logs --log-path logs/predictions.jsonl
```

Untuk mode simulasi tanpa dataset lokal:

```powershell
python -m src.monitoring.drift_report --mode simulate --sim-count 30
```

## 6. Pengujian Otomatis (`tests/test_monitoring.py` & `tests/test_api.py`)

```powershell
ruff check src tests streamlit_app.py --select E9,F63,F7,F82
python -m pytest -v
```

Seluruh 16 unit test (`7` pada `tests/test_api.py`, `3` pada `tests/test_data.py`, `6` pada `tests/test_monitoring.py`) lolos tanpa error.
