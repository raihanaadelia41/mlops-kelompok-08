\## K3. Model Registry



Model terbaik dari eksperimen K2 didaftarkan ke MLflow Model Registry dengan nama `TrafficSignDetector`. Registrasi menggunakan dua alias, yaitu `champion` dan `challenger`.



\### Model yang Terdaftar



| Alias | Model | Run ID |

|---|---|---|

| `champion` | YOLOv8s (architecture) | `be55141a544445a7b559111dd774082a` |

| `challenger` | YOLOv8s (Optuna 10 Epoch, Trial 03) | `c85c56fa25fc49c89e9ee8e53815b87b` |



Model YOLOv8s hasil eksperimen arsitektur dipilih sebagai `champion` karena memperoleh performa validasi terbaik secara keseluruhan dibandingkan model kandidat lainnya, dengan precision 0,7094, recall 0,7036, mAP50 0,8312, dan mAP50-95 0,7705.



Sementara itu, model YOLOv8s hasil tuning Optuna 10 epoch Trial 03 didaftarkan sebagai `challenger` dengan precision 0,6260, recall 0,7281, mAP50 0,7872, dan mAP50-95 0,7299. Model ini menjadi kandidat alternatif yang dapat dievaluasi untuk menggantikan `champion`.



\### Penggunaan Alias



Aplikasi serving memuat model berdasarkan alias, bukan menggunakan nomor versi yang di-hard-code. Dengan demikian, model yang digunakan dapat diperbarui melalui pengaturan alias di MLflow Model Registry.



URI model yang digunakan aplikasi serving:



`models:/TrafficSignDetector@champion`



Registrasi model dilakukan melalui script `src/experiments/register\_models.py`, sedangkan aplikasi serving tersedia di `src/serving/app.py`.

