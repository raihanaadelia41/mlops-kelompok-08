# Dataset Management - K1

## Sumber Dataset
Dataset: Traffic Sign in Indonesia Detection  
Sumber: Roboflow Universe  
Version: 3  
Task: Object Detection  
Jumlah kelas: 30

## Persiapan Dataset
Sebanyak 500 gambar dipilih berdasarkan kelompok sumber gambar (*source group*).
Pemilihan dilakukan secara deterministik menggunakan random state 42.
Strategi pembagian menggunakan multilabel stratification untuk mempertahankan
representasi kelas pada setiap subset.

## Pembagian Dataset

| Subset | Jumlah Gambar |
|---|---:|
| Train | 278 |
| Validation | 84 |
| Test | 39 |
| Batch New | 99 |
| **Total** | **500** |

Jumlah aktual dipertahankan sesuai hasil proses sampling dan stratifikasi.

## Simulasi Batch Baru
Sebanyak 99 gambar dipisahkan sebagai `batch_new` dan tidak digunakan
dalam training, validation, maupun test. Subset ini disiapkan sebagai
simulasi data masuk baru untuk tahapan monitoring dan evaluasi lanjutan
pada K6-K7.

## Versioning dan Validasi
- Dataset mentah dan hasil pemrosesan dikelola menggunakan DVC.
- Metadata versi dan SHA-256 dicatat pada `reports/k1/dataset_version.json`.
- Hasil validasi dicatat pada `reports/k1/validation_report.csv`
  dan `reports/k1/validation_report.json`.
- Validasi mencakup kesesuaian jumlah gambar dan label, format anotasi YOLO,
  ID kelas, serta rentang nilai bounding box.

## Reproducibility
Konfigurasi sampling dan pembagian data disimpan pada
`configs/data_config.yaml`. Random state yang digunakan adalah 42.
