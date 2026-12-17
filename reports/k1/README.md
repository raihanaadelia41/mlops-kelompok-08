# K1 - Data Management dan Versioning

## 1. Tujuan

Tahap K1 bertujuan mempersiapkan, memvalidasi, dan mengelola dataset deteksi rambu lalu lintas Indonesia agar dapat digunakan secara konsisten dalam eksperimen machine learning.

Pengelolaan dataset menerapkan Data Version Control (DVC) untuk melacak dataset mentah dan dataset hasil preprocessing. Selain itu, dilakukan pembagian dataset secara reproducible, pencatatan hash dataset menggunakan SHA-256, validasi data sebelum training, serta simulasi data batch baru untuk mendukung tahapan evaluasi selanjutnya.

Seluruh proses dirancang agar dataset yang digunakan dalam eksperimen dapat dilacak, diverifikasi, dan digunakan kembali.

## 2. Sumber Dataset

Dataset yang digunakan adalah **Traffic Sign in Indonesia Detection** yang diperoleh dari Roboflow Universe.

| Informasi | Nilai |
|---|---|
| Dataset | Traffic Sign in Indonesia Detection |
| Sumber | Roboflow Universe |
| Workspace | `putri-mawaring-wening-lwwcx` |
| Project | `traffic-sign-indonesia-detection` |
| Roboflow Version | 3 |
| Dataset Version Internal | v2 |
| Task | Object Detection |
| Jumlah kelas | 30 |
| Total sampel yang digunakan | 500 gambar |
| Format anotasi | YOLO |

Dataset digunakan dalam format YOLO dengan anotasi bounding box untuk mendukung proses training model object detection menggunakan arsitektur YOLOv8 dan YOLO11.

## 3. Data Versioning dengan DVC

Pengelolaan versi dataset dilakukan menggunakan Data Version Control (DVC). DVC digunakan untuk melacak dataset mentah (*raw dataset*) dan dataset yang telah melalui proses preprocessing (*processed dataset*).

Implementasi DVC mencakup:

- `data/raw.dvc`: melacak dataset mentah hasil pengunduhan dari Roboflow.
- `data/processed.dvc`: melacak dataset hasil sampling, preprocessing, dan pembagian data.
- `.dvc/config`: menyimpan konfigurasi remote storage DVC.

Remote storage menggunakan nama `storage` dengan konfigurasi direktori `../../dvc-storage`. Penyimpanan ini digunakan untuk menyimpan objek dataset yang dikelola DVC secara terpisah dari repository Git.

Dengan pendekatan tersebut, Git digunakan untuk melacak kode, konfigurasi, dan metadata dataset, sedangkan DVC mengelola versi serta penyimpanan file dataset.

## 4. Sampling dan Pembagian Dataset

### 4.1 Sampling Dataset

Dataset dipersiapkan dengan mengambil 500 gambar dari dataset sumber. Proses sampling menggunakan konfigurasi berikut:

| Parameter | Nilai |
|---|---|
| Total sampel | 500 gambar |
| Random state | 42 |
| Sampling unit | `source_group` |
| Sampling method | `multilabel_stratification` |
| Jumlah kelas | 30 |

Penggunaan `source_group` bertujuan mempertahankan keterkaitan gambar yang berasal dari kelompok sumber yang sama. Sementara itu, `multilabel_stratification` digunakan untuk membantu mempertahankan distribusi kelas pada pembagian dataset.

### 4.2 Pembagian Dataset

Dataset dibagi menjadi empat bagian, yaitu train, validation, test, dan batch_new.

| Split | Jumlah Gambar | Proporsi dari Total |
|---|---:|---:|
| Train | 284 | 56,8% |
| Validation | 86 | 17,2% |
| Test | 39 | 7,8% |
| Batch New | 91 | 18,2% |
| **Total** | **500** | **100%** |

Pembagian train, validation, dan test menggunakan rasio target 70:20:10 dengan random state 42. Sebanyak 91 gambar atau sekitar 20% dari keseluruhan dataset ditahan sebagai `batch_new` untuk simulasi data baru.

Pembagian dataset bersifat tetap sehingga eksperimen berikutnya dapat menggunakan split yang sama. Hal ini membantu menjaga konsistensi dan keterbandingan hasil eksperimen.

## 5. Simulasi Data Batch Baru

Sebanyak 91 gambar dipisahkan ke dalam direktori `batch_new` sebagai simulasi data yang diterima pada periode berikutnya.

Data ini tidak digunakan dalam proses training maupun pemilihan model pada tahap K2.

Penggunaan `batch_new` direncanakan untuk mendukung tahapan K6 dan K7, terutama dalam simulasi penerimaan data baru dan evaluasi performa model terhadap data yang belum digunakan selama pengembangan.

Pemisahan ini memungkinkan pengujian lebih lanjut terhadap kemampuan model dalam menghadapi perubahan distribusi data (*data drift*) maupun penurunan performa model (*model degradation*).

## 6. Dataset Hashing dan Version Metadata

Untuk memastikan identitas dan integritas dataset, dilakukan perhitungan hash menggunakan SHA-256 terhadap manifest dataset.

Hasil pencatatan versi dataset disimpan dalam:

`reports/k1/dataset_version.json`

Informasi yang dicatat meliputi:

- Dataset version.
- Sumber dan identitas dataset.
- Roboflow version.
- Random state.
- Sampling unit dan sampling method.
- Jumlah gambar pada setiap split.
- Manifest SHA-256.
- Status validasi dataset.

Ringkasan metadata dataset:

| Informasi | Nilai |
|---|---|
| Dataset version | v2 |
| Random state | 42 |
| Sampling unit | `source_group` |
| Sampling method | `multilabel_stratification` |
| Manifest SHA-256 | `7a7fb9f7d3d948f11d201dae5f1db037ba094a96be835de6eb10657fd4bd2df9` |
| Validation status | VALID |

Hash dataset juga dicatat sebagai bagian dari metadata eksperimen MLflow untuk menghubungkan hasil eksperimen dengan versi dataset yang digunakan.

Dengan demikian, perubahan dataset dapat diidentifikasi dan ditelusuri tanpa hanya bergantung pada nama folder atau nama file.

## 7. Data Validation

Sebelum digunakan untuk training, dataset menjalani proses validasi untuk memastikan konsistensi antara gambar dan anotasi YOLO.

Validasi dilakukan menggunakan pemeriksaan manual berbasis Python dengan beberapa kriteria berikut:

1. Memeriksa keberadaan file gambar dan label.
2. Memastikan setiap gambar memiliki pasangan file anotasi.
3. Memeriksa keberadaan label tanpa pasangan gambar.
4. Memeriksa format dan struktur anotasi YOLO.
5. Memastikan nilai koordinat bounding box berada pada rentang yang valid.
6. Memastikan class ID sesuai dengan jumlah kelas yang tersedia.
7. Memeriksa jumlah gambar, label, dan anotasi pada setiap split.
8. Memastikan seluruh 30 kelas terwakili pada masing-masing split.

### 7.1 Hasil Validasi Dataset

Hasil validasi disimpan dalam:

- `reports/k1/validation_report.csv`
- `reports/k1/validation_report.json`

Ringkasan hasil validasi:

| Split | Images | Labels | Annotations | Missing Labels | Orphan Labels | Classes | Status |
|---|---:|---:|---:|---:|---:|---:|---|
| Train | 284 | 284 | 297 | 0 | 0 | 30 | VALID |
| Validation | 86 | 86 | 89 | 0 | 0 | 30 | VALID |
| Test | 39 | 39 | 42 | 0 | 0 | 30 | VALID |
| Batch New | 91 | 91 | 94 | 0 | 0 | 30 | VALID |

Hasil validasi menunjukkan bahwa seluruh split memiliki jumlah gambar dan label yang sesuai. Tidak ditemukan missing labels, orphan labels, maupun empty labels.

Seluruh split juga memiliki representasi 30 kelas dan dinyatakan `VALID`.

Dengan demikian, dataset memenuhi kriteria validasi yang ditetapkan dan dapat digunakan untuk tahapan eksperimen berikutnya.

## 8. Integrasi dengan MLflow

Selain menggunakan DVC untuk pengelolaan versi dataset, MLflow digunakan untuk mencatat informasi dataset sebagai bagian dari experiment tracking.

Informasi yang dicatat meliputi:

- Dataset version.
- Manifest SHA-256.
- Informasi konfigurasi dataset.
- Metadata yang menghubungkan eksperimen dengan versi dataset.

Pencatatan ini memungkinkan setiap hasil training ditelusuri kembali berdasarkan dataset yang digunakan.

Dengan menggabungkan DVC dan MLflow, pengelolaan dataset dan eksperimen model dapat dilakukan secara lebih terstruktur dan reproducible.

## 9. Struktur Artefak K1

Artefak utama yang dihasilkan pada tahap K1 meliputi:

```text
mlops-kelompok-08/
│
├── .dvc/
│   └── config
│
├── configs/
│   └── data_config.yaml
│
├── data/
│   ├── raw.dvc
│   ├── processed.dvc
│   └── processed/
│       └── data.yaml
│
├── reports/
│   └── k1/
│       ├── dataset_version.json
│       ├── validation_report.csv
│       └── validation_report.json
│
└── mlflow.db
```

Penyimpanan objek dataset DVC berada pada remote storage yang dikonfigurasi secara terpisah dari repository Git.

## 10. Kesimpulan

Tahap K1 berhasil membangun pengelolaan dataset untuk proyek deteksi rambu lalu lintas Indonesia menggunakan DVC dan MLflow.

Dataset sebanyak 500 gambar dengan 30 kelas telah dipersiapkan dan dibagi menjadi train sebanyak 284 gambar, validation sebanyak 86 gambar, test sebanyak 39 gambar, serta batch_new sebanyak 91 gambar.

Pembagian data menggunakan random state 42 dengan pendekatan `source_group` dan `multilabel_stratification` untuk menjaga konsistensi proses sampling dan pembagian dataset.

Pencatatan manifest SHA-256 digunakan untuk mengidentifikasi versi dataset, sedangkan validasi dilakukan untuk memastikan konsistensi gambar dan anotasi pada seluruh split. Hasilnya menunjukkan bahwa seluruh split berstatus `VALID`, tanpa missing labels dan orphan labels.

Selain itu, pemisahan `batch_new` menyediakan data simulasi untuk mendukung evaluasi pada tahapan K6 dan K7.

Dengan demikian, tahap K1 menghasilkan dataset yang terkelola, tervalidasi, dan dapat ditelusuri versinya sebagai dasar pelaksanaan eksperimen model pada tahap K2.
