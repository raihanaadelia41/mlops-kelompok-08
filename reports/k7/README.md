# K7 - Retraining dengan Batch Baru dan Model Registry

## 1. Tujuan Eksperimen

Tahap K7 mengulang eksperimen K2 setelah data `batch_new` dimasukkan ke data training. Performa 13 training runs K7 dibandingkan dengan hasil K2 untuk melihat perubahan pada baseline, arsitektur YOLO, dan hyperparameter tuning Optuna.

Seluruh metrik pada laporan ini merupakan hasil evaluasi validation. Test set tidak digunakan untuk memilih model. Run dan metrik eksperimen dicatat pada MLflow.

## 2. Dataset dan Konfigurasi

Dataset yang digunakan adalah Traffic Sign Indonesia Detection versi 2 dengan 30 kelas.

| Informasi | K2 | K7 |
|---|---:|---:|
| Dataset version | v2 | v2 |
| Citra train utama | 284 | 284 |
| Citra `batch_new` pada training | Tidak digunakan (91 citra tersedia) | 91 |
| Total citra training | 284 | 375 |
| Citra validation | 86 | 86 |
| Citra test | 39 | 39 |
| Image size | 320 × 320 | 320 × 320 |
| Batch size | 8 | 8 |
| Device | CPU | CPU |
| Random seed | 42 | 42 |

Konfigurasi runtime K7 menggabungkan `train/images` dan `batch_new/images` sebagai sumber data training. Validation dan test tetap dipisahkan dari data training.

## 3. Rancangan Eksperimen

Setiap tahap terdiri atas 13 training runs: tiga eksperimen arsitektur (YOLOv8n, YOLOv8s, dan YOLO11n), tujuh trial Optuna 5 epoch, dan tiga trial Optuna 10 epoch. Run parent Optuna tidak dihitung sebagai training model.

| Kelompok | Jumlah run | Epoch |
|---|---:|---:|
| Baseline dan perbandingan arsitektur | 3 | 10 |
| Optuna YOLOv8s | 7 | 5 |
| Optuna YOLOv8s | 3 | 10 |
| **Total training runs** | **13** | |

Eksperimen Optuna menggunakan YOLOv8s dan SGD, dengan tuning `lr0`, `momentum`, `weight_decay`, dan `warmup_epochs`. Metrik objektif tuning adalah validation mAP50-95. K2 dan K7 menggunakan seed 42 dan ukuran gambar yang sama; pembeda utama adalah batch baru yang ditambahkan pada training K7.

## 4. Metrik Evaluasi

| Metrik | Kriteria |
|---|---|
| Precision | Lebih tinggi lebih baik |
| Recall | Lebih tinggi lebih baik |
| mAP50 | Lebih tinggi lebih baik |
| mAP50-95 | Lebih tinggi lebih baik; metrik utama pemilihan kandidat |

mAP50-95 merangkum performa deteksi pada rentang IoU 0,50 hingga 0,95. Nilai pada tabel dibulatkan menjadi empat angka desimal.

## 5. Perbandingan 13 Training Runs K2 dan K7

| Model / run | K2 Precision | K7 Precision | K2 Recall | K7 Recall | K2 mAP50 | K7 mAP50 | K2 mAP50-95 | K7 mAP50-95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline YOLOv8n | 0.4774 | 0.5995 | 0.5423 | 0.6122 | 0.5758 | 0.7117 | 0.5049 | 0.6427 |
| Architecture YOLOv8s | 0.7094 | **0.7556** | 0.7036 | **0.7752** | 0.8312 | **0.8690** | 0.7705 | **0.7970** |
| Architecture YOLO11n | 0.5547 | 0.5161 | 0.5239 | 0.6890 | 0.5990 | 0.6925 | 0.5426 | 0.6058 |
| Optuna 5ep Trial 01 | 0.3804 | 0.3719 | 0.3516 | 0.4742 | 0.3701 | 0.4594 | 0.3304 | 0.4187 |
| Optuna 5ep Trial 02 | 0.1119 | 0.3364 | 0.2036 | 0.1951 | 0.0801 | 0.1685 | 0.0726 | 0.1544 |
| Optuna 5ep Trial 03 | 0.4655 | 0.4623 | 0.4474 | 0.5889 | 0.4673 | 0.6298 | 0.4173 | 0.5762 |
| Optuna 5ep Trial 04 | 0.5146 | 0.5552 | 0.5487 | 0.6709 | 0.6129 | 0.6931 | 0.5709 | 0.6432 |
| Optuna 5ep Trial 05 | 0.4764 | 0.2610 | 0.2906 | 0.4841 | 0.3135 | 0.3965 | 0.2841 | 0.3627 |
| Optuna 5ep Trial 06 | 0.5837 | 0.5861 | 0.3497 | 0.4554 | 0.4764 | 0.5570 | 0.4319 | 0.5150 |
| Optuna 5ep Trial 07 | 0.3509 | 0.4579 | 0.3901 | 0.5577 | 0.3838 | 0.5301 | 0.3461 | 0.4879 |
| Optuna 10ep Trial 01 | **0.6578** | 0.5435 | 0.5847 | 0.7256 | 0.6968 | 0.7233 | 0.6450 | 0.6792 |
| Optuna 10ep Trial 02 | 0.4098 | 0.4416 | 0.3666 | 0.4651 | 0.3867 | 0.4781 | 0.3515 | 0.4480 |
| Optuna 10ep Trial 03 | 0.6260 | 0.7501 | **0.7281** | 0.7725 | 0.7872 | 0.8474 | 0.7299 | 0.7785 |

Penambahan `batch_new` diikuti kenaikan mAP50-95 pada 12 dari 13 pasangan run. YOLOv8s arsitektur K7 menghasilkan nilai tertinggi pada seluruh metrik dalam tabel K7. Satu pengecualian untuk kenaikan lintas tahap adalah Optuna 5ep Trial 05, yang metriknya menurun dibanding K2. Perbandingan ini menunjukkan hasil eksperimen pada dua dataset training, bukan bukti sebab-akibat terkontrol karena hasil juga dapat dipengaruhi variasi training dan konfigurasi.

## 6. Hasil Optuna K7

### Optuna 5 Epoch

Trial terbaik berdasarkan mAP50-95 adalah Trial 04 (0.6432).

| Parameter | Nilai |
|---|---:|
| `lr0` | 0.006053 |
| `momentum` | 0.875481 |
| `weight_decay` | 0.000152 |
| `warmup_epochs` | 0.366809 |

### Optuna 10 Epoch

Trial terbaik berdasarkan mAP50-95 adalah Trial 03 (0.7785).

| Parameter | Nilai |
|---|---:|
| `lr0` | 0.003027 |
| `momentum` | 0.934969 |
| `weight_decay` | 0.000105 |
| `warmup_epochs` | 1.939820 |

## 7. Pemilihan Champion dan Challenger

Model K7 dipilih berdasarkan validation mAP50-95, dengan metrik lain sebagai pembanding:

| Alias | Model | Precision | Recall | mAP50 | mAP50-95 | Run ID |
|---|---|---:|---:|---:|---:|---|
| `champion` | YOLOv8s architecture K7 | 0.7556 | 0.7752 | 0.8690 | **0.7970** | `702dfb92a51d4072a26f3d12dfc2f24a` |
| `challenger` | YOLOv8s Optuna 10ep Trial 03 K7 | 0.7501 | 0.7725 | 0.8474 | **0.7785** | `9ec1bda9ec1d47a8b0406ae2ce2059a8` |

**Champion** adalah YOLOv8s arsitektur karena memperoleh mAP50-95 tertinggi dari seluruh 13 run K7, sekaligus precision, recall, dan mAP50 tertinggi. Model ini mengungguli champion K2 dengan mAP50-95 0.7705 menjadi 0.7970.

**Challenger** adalah Optuna 10ep Trial 03 karena memiliki mAP50-95 tertinggi kedua di K7 dan mendekati champion (selisih 0.0185). Trial ini juga mengungguli challenger K2 yang memperoleh mAP50-95 0.7299. Kedua model tetap perlu dievaluasi pada test set sebelum keputusan deployment final.

## 8. Model Registry MLflow

Kedua model terdaftar pada MLflow Model Registry dengan nama `TrafficSignDetector`. Alias aplikasi menggunakan versi model terdaftar, bukan nomor versi yang di-hard-code.

| Alias | Registry version | Run ID | Artifact bobot |
|---|---:|---|---|
| `champion` | 3 | `702dfb92a51d4072a26f3d12dfc2f24a` | `model/best.pt` |
| `challenger` | 4 | `9ec1bda9ec1d47a8b0406ae2ce2059a8` | `weights/best.pt` |

URI alias untuk serving adalah `models:/TrafficSignDetector@champion`. Registrasi dan pembaruan alias dilakukan melalui `src/experiments/register_models.py`.

## 9. Keterbatasan

1. Dataset berisi 30 kelas dengan jumlah citra terbatas; validation berjumlah 86 citra sehingga perubahan prediksi pada beberapa citra dapat mengubah metrik secara nyata.
2. Eksperimen dijalankan pada CPU.
3. Optuna 5 epoch dan Optuna 10 epoch memiliki durasi training berbeda; keduanya tidak dibandingkan sebagai eksperimen dengan jumlah epoch terkontrol.
4. Eksperimen arsitektur memakai optimizer Auto, sedangkan tuning memakai SGD. Perbandingan di antara kelompok tersebut merupakan perbandingan konfigurasi, bukan hanya hyperparameter.
5. Test set tidak digunakan untuk pemilihan champion/challenger dan perlu dipertahankan untuk evaluasi akhir.

## 10. Kesimpulan

Eksperimen K7 melatih 13 kandidat dengan menambahkan 91 citra `batch_new` ke 284 citra train utama. Dibandingkan pasangan hasil K2, mAP50-95 meningkat pada 12 run. YOLOv8s arsitektur menjadi champion dengan mAP50-95 0.7970, sementara YOLOv8s Optuna 10ep Trial 03 menjadi challenger dengan 0.7785. Alias `champion` dan `challenger` pada `TrafficSignDetector` diarahkan ke dua run K7 tersebut. Evaluasi test set tetap diperlukan sebelum menetapkan model untuk produksi.
