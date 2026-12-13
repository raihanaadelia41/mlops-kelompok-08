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

Pemilihan dilakukan berdasarkan 500 source group dengan pembagian target
278 train, 99 batch_new, 84 validation, dan 39 test.

Jumlah gambar aktual setelah pemilihan kelompok adalah:

| Subset | Source Group | Gambar Aktual |
|---|---:|---:|
| Train | 278 | 284 |
| Validation | 84 | 86 |
| Test | 39 | 39 |
| Batch New | 99 | 91 |
| **Total** | **500** | **500** |

## Simulasi Batch Baru
Subset `batch_new` digunakan sebagai simulasi data masuk baru dan
tidak digunakan dalam training, validation, maupun test.
Subset ini terdiri atas 91 gambar aktual dan disiapkan untuk
tahapan monitoring serta evaluasi lanjutan pada K6-K7.

## Versioning dan Validasi
- Dataset mentah dan hasil pemrosesan dikelola menggunakan DVC.
- Metadata versi dan SHA-256 manifest dicatat pada `reports/k1/dataset_version.json`.
- Hasil validasi dicatat pada `reports/k1/validation_report.csv`
  dan `reports/k1/validation_report.json`.
- Validasi mencakup kesesuaian jumlah gambar dan label, format anotasi YOLO,
  ID kelas, serta rentang nilai bounding box.

## Reproducibility
Konfigurasi sampling dan pembagian data disimpan pada
`configs/data_config.yaml`. Random state yang digunakan adalah 42.
