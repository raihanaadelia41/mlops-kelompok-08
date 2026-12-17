## K3. Model Registry

Model terbaik dari hasil eksperimen K2 didaftarkan ke MLflow Model Registry menggunakan nama `TrafficSignDetector`. Registrasi ini menerapkan dua alias, yaitu `champion` dan `challenger`, untuk membedakan model utama yang digunakan dalam serving dan model alternatif yang berpotensi menggantikannya.

### Model yang Terdaftar

| Alias | Model | Run ID |
|---|---|---|
| `champion` | YOLOv8s (Architecture) | `be55141a544445a7b559111dd774082a` |
| `challenger` | YOLOv8s (Optuna 10 Epoch, Trial 03) | `c85c56fa25fc49c89e9ee8e53815b87b` |

Model YOLOv8s hasil eksperimen arsitektur ditetapkan sebagai `champion` karena memperoleh performa validasi terbaik secara keseluruhan dibandingkan kandidat model lainnya, dengan hasil sebagai berikut:

- Precision: 0,7094
- Recall: 0,7036
- mAP50: 0,8312
- mAP50-95: 0,7705

Sementara itu, model YOLOv8s hasil optimasi hyperparameter menggunakan Optuna (Trial 03, 10 epoch) didaftarkan sebagai `challenger`. Model ini memiliki hasil validasi sebagai berikut:

- Precision: 0,6260
- Recall: 0,7281
- mAP50: 0,7872
- mAP50-95: 0,7299

Penetapan `challenger` bertujuan menyediakan model alternatif yang dapat dievaluasi lebih lanjut sebelum dipertimbangkan untuk menggantikan model `champion`.

### Penggunaan Alias pada Serving

Aplikasi serving menggunakan alias MLflow Model Registry untuk memuat model, sehingga tidak bergantung pada nomor versi tertentu (*hard-coded version*). Pendekatan ini memungkinkan pergantian model yang digunakan aplikasi cukup dilakukan melalui pembaruan alias pada MLflow Model Registry tanpa perlu mengubah kode aplikasi.

URI model yang digunakan untuk memuat model utama pada aplikasi serving adalah:

```text
models:/TrafficSignDetector@champion
```

### Implementasi

Registrasi model ke MLflow Model Registry dilakukan melalui script berikut:

```text
src/experiments/register_models.py
```

Sementara itu, implementasi aplikasi serving untuk menjalankan deteksi rambu lalu lintas menggunakan model yang terdaftar tersedia pada:

```text
src/serving/app.py
```
