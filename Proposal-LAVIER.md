
# LAVIER | Kelompok 8

## Implementasi Machine Learning Operations (MLOps) pada Pengembangan dan Perbandingan Model YOLOv8 dan YOLOv11 untuk Deteksi Rambu Lalu Lintas Indonesia

## 1. Nama Kelompok dan Anggota

**Nama Tim:** LAVIER  
**Kelompok:** 8  
**Repository GitHub:** [LAVIER-Tim-8-26](https://github.com/raihanaadelia41/LAVIER-Tim-8-26)

| Nama | NIM | GitHub |
|---|---|---|
| Lidia Natasyah Marpaung | 123450015 | [vaniaclrstaa](https://github.com/vaniaclrstaa) |
| Vania Claresta | 123450029 | [LidiaNatasyah](https://github.com/LidiaNatasyah) |
| Raihana Adelia Putri | 123450041 | [raihanaadelia41](https://github.com/raihanaadelia41) |
| Iqfina Haula Halika | 123450076 | [iqfinahalika](https://github.com/iqfinahalika) |
| Arielva Simon Siahaan | 123450105 | [arielvaa](https://github.com/arielvaa) |

---

## 2. Rumusan Masalah dan Pengguna Model

### Latar Belakang

Rambu lalu lintas merupakan salah satu sarana untuk memberikan informasi, peringatan, perintah, dan larangan kepada pengguna jalan. Pemahaman terhadap rambu lalu lintas diperlukan agar pengguna jalan dapat mengambil keputusan yang sesuai dengan kondisi jalan dan peraturan yang berlaku.

Penelitian mengenai tingkat pemahaman rambu peringatan di DKI Jakarta oleh Yanto dan Lu (2019) melibatkan 100 pengendara serta menguji pemahaman terhadap 37 rambu peringatan. Hasil penelitian menunjukkan bahwa tingkat pemahaman pada 22 dari 37 rambu berada di bawah 67%. Temuan tersebut menunjukkan adanya rambu-rambu tertentu yang masih kurang dipahami oleh sebagian responden dalam penelitian tersebut. Namun, hasil ini tidak dapat digeneralisasi sebagai tingkat pemahaman seluruh masyarakat Indonesia.

Berdasarkan permasalahan tersebut, diperlukan teknologi berbasis computer vision yang dapat membantu mengenali rambu lalu lintas Indonesia secara otomatis melalui gambar. Teknologi object detection dapat digunakan untuk mendeteksi lokasi rambu sekaligus mengidentifikasi jenisnya, sehingga dapat dikembangkan sebagai media pendukung edukasi dan pengenalan rambu lalu lintas.

Project ini mengembangkan dan membandingkan model YOLOv8 dan YOLOv11 untuk mendeteksi rambu lalu lintas Indonesia serta menerapkan Machine Learning Operations (MLOps) melalui pengelolaan eksperimen, pencatatan metrik, penyimpanan artifacts, evaluasi, dan pemilihan model terbaik.

### Rumusan Masalah

1. Bagaimana mengembangkan model object detection menggunakan YOLOv8 dan YOLOv11 untuk mendeteksi serta mengidentifikasi rambu lalu lintas Indonesia?
2. Bagaimana membandingkan performa YOLOv8 dan YOLOv11 berdasarkan precision, recall, mAP, serta efisiensi komputasi pada dataset yang sama?
3. Bagaimana menerapkan MLOps untuk mengelola eksperimen training, mencatat parameter dan metrik, menyimpan model, serta mendukung reproducibility?
4. Bagaimana menguji kemampuan model dalam mendeteksi rambu lalu lintas pada data baru dengan variasi kondisi pencahayaan, sudut pengambilan gambar, jarak, dan lingkungan?

### Tujuan

1. Mengembangkan model object detection rambu lalu lintas Indonesia menggunakan YOLOv8 dan YOLOv11.
2. Membandingkan performa dan efisiensi kedua model berdasarkan metrik evaluasi object detection.
3. Menerapkan pipeline MLOps untuk experiment tracking, model management, evaluasi, dan pemilihan model terbaik.
4. Menguji generalisasi model terhadap data baru sebagai dasar pengembangan media pendukung edukasi pengenalan rambu lalu lintas.

---

## 3. Dataset dan Rencana Simulasi Data Baru

### 3.1 Sumber Dataset

Dataset utama yang digunakan adalah **Traffic Sign in Indonesia Detection** yang dipublikasikan oleh Putri Mawaring Wening melalui Roboflow Universe.

- **Sumber:** Roboflow Universe
- **URL:** https://universe.roboflow.com/putri-mawaring-wening-lwwcx/traffic-sign-in-indonesia-detection
- **Task:** Object Detection
- **Jumlah gambar original:** 4.649 gambar
- **Jumlah kelas:** 30 kelas rambu lalu lintas
- **Lisensi:** CC BY 4.0
- **Format anotasi:** YOLO, COCO JSON, Pascal VOC, dan format lainnya
- **Dataset version:** Version 3 (8 Juni 2023)

Kelas yang tersedia mencakup berbagai jenis rambu, antara lain larangan parkir, larangan berhenti, larangan masuk, larangan mendahului, larangan putar balik, rambu peringatan, rambu persimpangan, penyeberangan, lampu lalu lintas, jalur sepeda, tempat parkir, rumah sakit, SPBU, serta berbagai rambu perintah dan petunjuk.

### 3.2 Informasi Dataset Version 3

Dataset Version 3 yang tersedia di Roboflow memiliki pembagian data sebagai berikut:

| Split | Jumlah | Persentase |
|---|---:|---:|
| Train | 9.762 | 88% |
| Validation | 929 | 8% |
| Test | 466 | 4% |
| Total | 11.157 | 100% |

Dataset original berjumlah 4.649 gambar, sedangkan versi 3 berjumlah 11.157 gambar setelah proses preprocessing dan augmentasi. Preprocessing yang diterapkan mencakup auto-orient dan resize menjadi 640 × 640 piksel. Augmentasi mencakup variasi brightness, blur, dan noise.

### 3.3 Rencana Persiapan Data

Tahapan persiapan dataset yang direncanakan:

1. Mengunduh dataset dari Roboflow Universe menggunakan format YOLO.
2. Memeriksa struktur direktori, label, bounding box, dan distribusi kelas.
3. Memeriksa duplikasi serta kemungkinan kebocoran data antara train, validation, dan test.
4. Menyamakan preprocessing dan konfigurasi dataset untuk YOLOv8 serta YOLOv11.
5. Menggunakan pembagian data yang sama pada kedua model agar perbandingan adil.
6. Menyimpan informasi versi dataset dan konfigurasi preprocessing untuk kebutuhan reproducibility.

### 3.4 Rencana Simulasi dan Pengumpulan Data Baru

Data baru akan dianotasi menggunakan bounding box dengan kelas yang disesuaikan dengan 30 kelas dataset utama. Apabila ditemukan rambu di luar kelas yang tersedia, data tersebut akan dicatat terlebih dahulu dan tidak dipaksakan ke kelas yang salah.

Data baru akan digunakan sebagai **external test dataset** untuk mengukur kemampuan generalisasi model pada kondisi yang berbeda dari dataset training. Data ini tidak digunakan untuk training maupun tuning model sebelum evaluasi final.

Selain pengumpulan gambar nyata, augmentasi data seperti perubahan brightness, contrast, blur, noise, rotasi terbatas, dan transformasi perspektif dapat digunakan pada data training untuk mensimulasikan variasi kondisi pengambilan gambar. Augmentasi tidak dilakukan pada data test.

---

## 4. Metrik Evaluasi Utama dan Ambang Minimum Promosi Model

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

## 5. Rencana Arsitektur Pipeline MLOps

Pipeline dirancang untuk mengelola proses pengembangan, eksperimen, evaluasi, dan penyimpanan model secara terstruktur.

### Arsitektur Pipeline

```mermaid
flowchart TD
    A[Roboflow Dataset] --> B[Data Validation & Preprocessing]
    B --> C[Train / Validation / Test Split]
    C --> D1[Training YOLOv8]
    C --> D2[Training YOLOv11]
    D1 --> E[MLflow Experiment Tracking]
    D2 --> E
    E --> F[Evaluation & Model Comparison]
    F --> G{Promotion Criteria}
    G -->|Pass| H[Best Model / Model Registry]
    G -->|Fail| I[Review & Retraining]
    I --> D1
    I --> D2
    H --> J[Inference Demo]
    J --> K[External Data Testing]
    K --> L[Monitoring & Evaluation]
```

### Komponen Pipeline

| Tahap | Tools / Teknologi | Fungsi |
|---|---|---|
| Data source | Roboflow Universe | Mengambil dataset rambu lalu lintas |
| Data preparation | Python, OpenCV | Validasi, preprocessing, augmentasi, dan persiapan data |
| Model training | Ultralytics, PyTorch | Training YOLOv8 dan YOLOv11 |
| Experiment tracking | MLflow | Mencatat parameters, metrics, runs, dan artifacts |
| Model comparison | MLflow, Python | Membandingkan hasil eksperimen |
| Model management | MLflow Artifacts / Registry | Menyimpan weights, versi model, dan model terpilih |
| Inference | Ultralytics | Mendeteksi rambu pada gambar atau video |
| Demo | Streamlit (opsional) | Menampilkan hasil deteksi kepada pengguna |
| Version control | GitHub | Mengelola kode, konfigurasi, dokumentasi, dan kolaborasi |

### Rencana Experiment Tracking dengan MLflow

Setiap training run akan mencatat:

**Parameters**
- Model name dan model version.
- Epoch.
- Batch size.
- Image size.
- Learning rate.
- Optimizer.
- Dataset version.
- Seed.

**Metrics**
- Precision.
- Recall.
- mAP@0.5.
- mAP@0.5:0.95.
- Training time.
- Inference time.

**Artifacts**
- Best model weights.
- Confusion matrix.
- Grafik training.
- Hasil evaluasi.
- Contoh gambar hasil prediksi.
- Konfigurasi training.

### Alur Pengembangan

1. Mengunduh dan memvalidasi dataset.
2. Menyiapkan environment dan konfigurasi training.
3. Melatih YOLOv8 dengan konfigurasi baseline.
4. Melatih YOLOv11 menggunakan dataset dan konfigurasi yang setara.
5. Mencatat seluruh eksperimen ke MLflow.
6. Mengevaluasi dan membandingkan performa model.
7. Memilih model berdasarkan promotion criteria.
8. Menyimpan model terpilih dan artifacts.
9. Mengembangkan demo inference.
10. Menguji model menggunakan data baru dan mendokumentasikan hasilnya.

