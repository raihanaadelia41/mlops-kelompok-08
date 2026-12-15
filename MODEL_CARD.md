# Model Card — Traffic Sign Indonesia Detector (`TrafficSignDetector`)

## 1. Informasi Umum Model

- **Nama Model:** `TrafficSignDetector` (alias `@champion`)
- **Arsitektur:** YOLOv8s (Ultralytics)
- **Versi Registry (MLflow):** Version 3 (`models:/TrafficSignDetector@champion`)
- **Run ID (MLflow):** `702dfb92a51d4072a26f3d12dfc2f24a`
- **Lokasi Bobot:** `models/champion/best.pt` (dari tahap retraining K7: `reports/k7/training/yolov8s/weights/best.pt`)
- **Tugas:** Object Detection (30 kelas rambu lalu lintas Indonesia)
- **Pengembang:** Kelompok 8 — MLOps

---

## 2. Tujuan & Batas Penggunaan Model

### Tujuan Penggunaan (Intended Use)
- Mendeteksi lokasi (bounding box) dan mengklasifikasikan 30 jenis rambu lalu lintas Indonesia dari gambar statis.
- Digunakan sebagai komponen inferensi pada layanan API (`src/serving/app.py`) dan demo web interaktif (`streamlit_app.py`) untuk keperluan edukasi dan demonstrasi pipeline MLOps.

### Batas Penggunaan (Out-of-Scope & Limitations of Use)
- **Tidak untuk sistem keselamatan kritis (*safety-critical*):** Model ini **tidak** dirancang dan **tidak** boleh digunakan sebagai sistem pengambil keputusan utama pada kendaraan otonom (*autonomous driving*) atau sistem bantuan pengemudi *real-time* di jalan raya tanpa pengawasan manusia.
- **Cakupan kelas terbatas:** Model hanya mengenali 30 kelas rambu yang ada di dataset. Rambu di luar 30 kelas tersebut tidak akan terdeteksi dengan benar atau berpotensi salah diklasifikasikan.

---

## 3. Data Latih (Training Data)

- **Sumber Dataset:** *Traffic Sign in Indonesia Detection* (Roboflow Universe, lisensi CC BY 4.0).
- **Jumlah Kelas:** 30 kelas rambu lalu lintas Indonesia (larangan, peringatan, perintah, dan petunjuk).
- **Pembagian Data (Tahap K7 — Dataset v2):**
  - **Training:** 375 citra (284 citra train utama + 91 citra `batch_new`)
  - **Validation:** 86 citra
  - **Test:** 39 citra (disimpan terpisah dan tidak digunakan untuk pemilihan model)
- **Konfigurasi Training:**
  - Ukuran gambar (*image size*): 320 × 320 piksel
  - Batch size: 8
  - Epoch: 10
  - Device: CPU
  - Random seed: 42

---

## 4. Metrik Evaluasi

Evaluasi dilakukan pada validation set (86 citra) dengan metrik utama `mAP50-95` untuk pemilihan kandidat terbaik.

### Perbandingan Model Champion K2 vs K7

| Tahap | Model | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---:|---:|---:|---:|
| K2 Champion | YOLOv8s Architecture | 0.7094 | 0.7036 | 0.8312 | 0.7705 |
| **K7 Champion** | **YOLOv8s Architecture** | **0.7556** | **0.7752** | **0.8690** | **0.7970** |
| K7 Challenger | YOLOv8s Optuna 10ep Trial 03 | 0.7501 | 0.7725 | 0.8474 | 0.7785 |

Penambahan 91 citra `batch_new` pada tahap K7 meningkatkan `mAP50-95` model champion dari **0.7705** menjadi **0.7970** (+0.0265).

---

## 5. Keterbatasan (Limitations)

1. **Ukuran Dataset & Validation Terbatas:** Total 30 kelas dilatih dengan 375 citra training dan dievaluasi pada 86 citra validation. Perubahan prediksi pada beberapa gambar saja dapat memengaruhi skor metrik secara nyata.
2. **Resolusi Input Rendah (320 × 320):** Karena keterbatasan komputasi CPU, model dilatih pada resolusi 320 × 320 piksel sehingga rambu berukuran kecil atau berjarak jauh berisiko kurang tajam terdeteksi.
3. **Domain Gambar Statis:** Model dilatih dan diuji pada citra statis, belum diuji secara menyeluruh untuk pemrosesan video berkecepatan tinggi.
4. **Evaluasi Test Set:** Pemilihan model champion/challenger didasarkan pada validation set; evaluasi akhir pada test set tetap diperlukan sebelum penerapan produksi skala penuh.

---

## 6. Risiko Bias (Bias & Fairness Risks)

1. **Ketidakseimbangan Kelas (*Class Imbalance*):** Distribusi jumlah sampel antar 30 kelas tidak seragam. Kelas rambu yang lebih sering muncul di dataset cenderung memiliki performa deteksi lebih baik dibanding kelas yang jumlah sampelnya sedikit.
2. **Bias Kondisi Lingkungan & Pengambilan Gambar:** Dataset mungkin tidak mencakup seluruh variasi cuaca, pencahayaan (malam hari, silau, bayangan), kondisi jalan di berbagai daerah Indonesia, atau sudut kamera ekstrem. Performa model dapat menurun ketika menghadapi gambar di luar distribusi data latih (*data drift*).
3. **Oklusi dan Kondisi Fisik Rambu:** Rambu yang pudar, rusak, terhalang pohon/kendaraan, atau tertutup stiker memiliki risiko lebih tinggi gagal terdeteksi (*false negative*) atau salah kelas (*false positive*).
