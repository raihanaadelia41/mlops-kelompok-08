\# K2 - Experiment Tracking dan Hyperparameter Tuning



\## 1. Tujuan Eksperimen



Tahap K2 bertujuan melakukan pencatatan, pemantauan, dan perbandingan eksperimen model deteksi rambu lalu lintas menggunakan MLflow. Eksperimen mencakup perbandingan beberapa varian model YOLO serta hyperparameter tuning menggunakan Optuna.



Seluruh eksperimen menggunakan dataset versi 2 yang telah diproses pada tahap K1. Hasil eksperimen dicatat dalam MLflow, meliputi parameter, metrik training dan validasi, informasi dataset, Git commit, serta artefak visualisasi.



\## 2. Dataset dan Konfigurasi



Dataset yang digunakan adalah Traffic Sign Indonesia Detection versi 2.



| Informasi | Nilai |

|---|---|

| Dataset version | v2 |

| Jumlah citra | 500 |

| Jumlah kelas | 30 |

| Train | 284 citra |

| Validation | 86 citra |

| Test | 39 citra |

| Batch new | 91 citra |

| Image size | 320 × 320 |

| Batch size | 8 |

| Device | CPU |

| Random seed | 42 |



Data `batch\_new` tidak digunakan dalam eksperimen K2. Test set juga dipertahankan untuk evaluasi akhir setelah kandidat model dipilih berdasarkan validation set.



\## 3. Rancangan Eksperimen



Eksperimen K2 terdiri atas 13 training runs dan 2 parent runs Optuna, sehingga terdapat 15 entri pada MLflow.



\### 3.1 Perbandingan Arsitektur Model



Tiga varian model yang digunakan adalah:



| Run | Model | Epoch | Optimizer |

|---|---|---:|---|

| Baseline | YOLOv8n | 10 | Auto |

| Architecture 1 | YOLOv8s | 10 | Auto |

| Architecture 2 | YOLO11n | 10 | Auto |



Eksperimen ini bertujuan membandingkan performa tiga varian model pada konfigurasi dasar yang digunakan dalam penelitian.



\### 3.2 Hyperparameter Tuning dengan Optuna



Hyperparameter tuning dilakukan menggunakan Optuna dengan model dasar YOLOv8s dan optimizer SGD. Optimasi menggunakan TPE sampler dengan random seed 42.



Dua kelompok eksperimen dilakukan:



| Eksperimen | Jumlah trial | Epoch per trial |

|---|---:|---:|

| Optuna 5 Epoch | 7 | 5 |

| Optuna 10 Epoch | 3 | 10 |

| \*\*Total\*\* | \*\*10\*\* | |



Parameter yang dituning meliputi:



\- `lr0`: initial learning rate.

\- `momentum`: momentum optimizer.

\- `weight\_decay`: regularisasi bobot.

\- `warmup\_epochs`: jumlah epoch pemanasan training.



Metrik optimasi yang digunakan adalah validation mAP50-95. Setiap trial dicatat sebagai child run dari parent run masing-masing eksperimen Optuna.



\## 4. Metrik Evaluasi



Metrik yang digunakan untuk mengevaluasi model meliputi:



| Metrik | Penjelasan | Kriteria |

|---|---|---|

| Precision | Proporsi prediksi positif yang benar | Lebih tinggi lebih baik |

| Recall | Kemampuan model menemukan objek yang sebenarnya ada | Lebih tinggi lebih baik |

| mAP50 | Mean Average Precision pada IoU 0,50 | Lebih tinggi lebih baik |

| mAP50-95 | Rata-rata mAP pada rentang IoU 0,50 hingga 0,95 | Lebih tinggi lebih baik |

| Box Loss | Kesalahan prediksi posisi bounding box | Lebih rendah lebih baik |

| Classification Loss | Kesalahan prediksi kelas objek | Lebih rendah lebih baik |

| DFL Loss | Distribution Focal Loss untuk regresi bounding box | Lebih rendah lebih baik |



mAP50-95 digunakan sebagai metrik utama dalam proses hyperparameter tuning karena mengevaluasi performa deteksi pada beberapa ambang Intersection over Union (IoU).



Selain metrik evaluasi, MLflow juga mencatat parameter eksperimen, learning rate, waktu training, versi dataset, dan Git commit.



\## 5. Hasil Seluruh Training Runs



\### 5.1 Perbandingan Arsitektur Model



Berikut hasil evaluasi validation dari tiga eksperimen arsitektur utama.



| Model | Precision | Recall | mAP50 | mAP50-95 |

|---|---:|---:|---:|---:|

| YOLOv8n | 0.4774 | 0.5423 | 0.5758 | 0.5049 |

| YOLOv8s | \*\*0.7094\*\* | \*\*0.7036\*\* | \*\*0.8312\*\* | \*\*0.7705\*\* |

| YOLO11n | 0.5547 | 0.5239 | 0.5990 | 0.5426 |



YOLOv8s memperoleh hasil terbaik pada keempat metrik utama dalam perbandingan ini.



\### 5.2 Hasil Optuna 5 Epoch



| Trial | Precision | Recall | mAP50 | mAP50-95 |

|---|---:|---:|---:|---:|

| Trial 01 | 0.3804 | 0.3516 | 0.3701 | 0.3304 |

| Trial 02 | 0.1119 | 0.2036 | 0.0801 | 0.0726 |

| Trial 03 | 0.4655 | 0.4474 | 0.4673 | 0.4173 |

| Trial 04 | 0.5146 | 0.5487 | 0.6129 | \*\*0.5709\*\* |

| Trial 05 | 0.4764 | 0.2906 | 0.3135 | 0.2841 |

| Trial 06 | \*\*0.5837\*\* | 0.3497 | 0.4764 | 0.4319 |

| Trial 07 | 0.3509 | 0.3901 | 0.3838 | 0.3461 |



Trial terbaik berdasarkan mAP50-95 adalah Trial 04 dengan nilai 0.5709.



Konfigurasi terbaik Trial 04:



| Parameter | Nilai |

|---|---:|

| Learning rate | 0.006053 |

| Momentum | 0.875481 |

| Weight decay | 0.000152 |

| Warmup epochs | 0.366809 |

| mAP50-95 | 0.5709 |



\### 5.3 Hasil Optuna 10 Epoch



| Trial | Precision | Recall | mAP50 | mAP50-95 |

|---|---:|---:|---:|---:|

| Trial 01 | 0.6578 | 0.5847 | 0.6968 | 0.6450 |

| Trial 02 | 0.4098 | 0.3666 | 0.3867 | 0.3515 |

| Trial 03 | 0.6260 | \*\*0.7281\*\* | \*\*0.7872\*\* | \*\*0.7299\*\* |



Trial terbaik adalah Trial 03 dengan nilai mAP50-95 sebesar 0.7299.



Konfigurasi terbaik Trial 03:



| Parameter | Nilai |

|---|---:|

| Learning rate | 0.003027 |

| Momentum | 0.934969 |

| Weight decay | 0.000105 |

| Warmup epochs | 1.939820 |

| mAP50-95 | 0.7299 |



Hasil ini menunjukkan peningkatan performa dibandingkan eksperimen Optuna 5 epoch. Namun, perbedaan jumlah epoch juga perlu diperhatikan ketika membandingkan kedua kelompok eksperimen.



\### 5.4 Ringkasan Seluruh 13 Training Runs



| No. | Run | Epoch | Precision | Recall | mAP50 | mAP50-95 |

|---:|---|---:|---:|---:|---:|---:|

| 1 | Baseline YOLOv8n | 10 | 0.4774 | 0.5423 | 0.5758 | 0.5049 |

| 2 | Architecture YOLOv8s | 10 | 0.7094 | 0.7036 | 0.8312 | 0.7705 |

| 3 | Architecture YOLO11n | 10 | 0.5547 | 0.5239 | 0.5990 | 0.5426 |

| 4 | Optuna 5ep Trial 01 | 5 | 0.3804 | 0.3516 | 0.3701 | 0.3304 |

| 5 | Optuna 5ep Trial 02 | 5 | 0.1119 | 0.2036 | 0.0801 | 0.0726 |

| 6 | Optuna 5ep Trial 03 | 5 | 0.4655 | 0.4474 | 0.4673 | 0.4173 |

| 7 | Optuna 5ep Trial 04 | 5 | 0.5146 | 0.5487 | 0.6129 | 0.5709 |

| 8 | Optuna 5ep Trial 05 | 5 | 0.4764 | 0.2906 | 0.3135 | 0.2841 |

| 9 | Optuna 5ep Trial 06 | 5 | 0.5837 | 0.3497 | 0.4764 | 0.4319 |

| 10 | Optuna 5ep Trial 07 | 5 | 0.3509 | 0.3901 | 0.3838 | 0.3461 |

| 11 | Optuna 10ep Trial 01 | 10 | 0.6578 | 0.5847 | 0.6968 | 0.6450 |

| 12 | Optuna 10ep Trial 02 | 10 | 0.4098 | 0.3666 | 0.3867 | 0.3515 |

| 13 | Optuna 10ep Trial 03 | 10 | 0.6260 | 0.7281 | 0.7872 | 0.7299 |



Parent runs tidak dimasukkan ke tabel perbandingan performa karena berfungsi sebagai pencatat dan pengelola eksperimen tuning, bukan sebagai training model tersendiri.



\## 6. Analisis Training dan Validation Loss



Selain metrik evaluasi deteksi, training dan validation loss juga dicatat untuk memantau proses pembelajaran model.



Nilai loss pada epoch terakhir dari tiga eksperimen arsitektur utama adalah sebagai berikut.



| Model | Train Box | Train Cls | Train DFL | Val Box | Val Cls | Val DFL |

|---|---:|---:|---:|---:|---:|---:|

| YOLOv8n | 0.59757 | 1.86759 | 0.85731 | 0.61109 | 2.28635 | 0.80447 |

| YOLOv8s | \*\*0.49570\*\* | \*\*1.08396\*\* | \*\*0.85125\*\* | \*\*0.45278\*\* | \*\*1.42143\*\* | \*\*0.78060\*\* |

| YOLO11n | 0.59331 | 2.04006 | 0.86057 | 0.55622 | 2.33018 | 0.82355 |



YOLOv8s menghasilkan nilai training dan validation loss yang relatif lebih rendah dibandingkan dua varian lainnya. Hasil tersebut mendukung temuan dari metrik precision, recall, dan mAP.



Nilai loss di atas merupakan nilai pada epoch terakhir yang diambil dari artefak `results.csv`.



\## 7. Pemilihan Model Terbaik



Berdasarkan hasil eksperimen, YOLOv8s dipilih sebagai kandidat model terbaik pada tahap validasi.



Pertimbangan pemilihan model adalah sebagai berikut:



1\. Memiliki nilai precision tertinggi sebesar 0.7094, sehingga memberikan ketepatan prediksi yang lebih baik dibandingkan varian arsitektur lainnya.

2\. Memiliki recall sebesar 0.7036, yang menunjukkan kemampuan deteksi objek yang cukup baik.

3\. Memperoleh mAP50 tertinggi sebesar 0.8312.

4\. Memperoleh mAP50-95 tertinggi sebesar 0.7705, yang menjadi metrik utama untuk membandingkan kualitas deteksi.

5\. Menghasilkan training dan validation loss yang lebih rendah dibandingkan YOLOv8n dan YOLO11n pada epoch terakhir.



Jika dibandingkan dengan hasil terbaik Optuna 10 epoch, YOLOv8s memiliki mAP50-95 sebesar 0.7705, lebih tinggi daripada 0.7299 pada Optuna Trial 03. YOLOv8s juga memiliki precision dan mAP50 yang lebih tinggi, sedangkan Optuna Trial 03 memiliki recall yang lebih tinggi.



Dengan demikian, YOLOv8s menunjukkan keseimbangan performa yang baik berdasarkan hasil validasi.



Perlu diperhatikan bahwa eksperimen arsitektur YOLOv8s menggunakan optimizer Auto, sedangkan eksperimen Optuna menggunakan SGD. Oleh karena itu, perbandingan keduanya merupakan perbandingan konfigurasi eksperimen, bukan pengujian terkontrol yang hanya mengubah hyperparameter.



Pemilihan ini masih bersifat sementara dan perlu dikonfirmasi melalui evaluasi akhir menggunakan test set.



\## 8. Pencatatan MLflow



Seluruh eksperimen dicatat pada MLflow dengan experiment name:



`K2-Experiment-Tracking`



Total terdapat 15 run dengan status FINISHED, yang terdiri atas:



\- 3 run perbandingan arsitektur.

\- 7 child runs Optuna 5 epoch.

\- 3 child runs Optuna 10 epoch.

\- 2 parent runs Optuna.



Informasi yang dicatat meliputi:



\- Parameter training dan hyperparameter.

\- Metrik training dan validation.

\- Dataset version dan manifest hash.

\- Git commit.

\- Konfigurasi eksperimen.

\- Artefak hasil training dan validasi.



Artefak yang disimpan meliputi:



\- Training results CSV.

\- Training dan validation loss.

\- Precision-recall curve.

\- F1 curve.

\- Precision curve.

\- Recall curve.

\- Confusion matrix.

\- Normalized confusion matrix.

\- Model weights dan konfigurasi training pada penyimpanan lokal MLflow.



\## 9. Keterbatasan Eksperimen



Beberapa keterbatasan yang perlu diperhatikan dalam interpretasi hasil adalah:



1\. Dataset yang digunakan merupakan subset sebanyak 500 citra dengan 30 kelas, sehingga jumlah sampel per kelas relatif terbatas.

2\. Jumlah sampel pada validation dan test set relatif kecil. Oleh karena itu, perubahan prediksi pada beberapa citra dapat memengaruhi nilai metrik secara signifikan.

3\. Eksperimen dijalankan menggunakan CPU sehingga waktu training relatif lebih panjang.

4\. Perbandingan hasil Optuna 5 epoch dan 10 epoch dipengaruhi oleh perbedaan jumlah epoch.

5\. Eksperimen tuning menggunakan model YOLOv8s dengan optimizer SGD, sedangkan eksperimen arsitektur menggunakan optimizer Auto.

6\. Test set belum digunakan dalam pemilihan model dan harus dipertahankan untuk evaluasi akhir.



\## 10. Kesimpulan



Eksperimen K2 berhasil melakukan pencatatan dan perbandingan 13 training runs serta 2 parent runs menggunakan MLflow. Perbandingan mencakup tiga varian model, yaitu YOLOv8n, YOLOv8s, dan YOLO11n, serta hyperparameter tuning menggunakan Optuna.



Berdasarkan hasil validation, YOLOv8s memperoleh performa terbaik pada perbandingan arsitektur dengan precision 0.7094, recall 0.7036, mAP50 0.8312, dan mAP50-95 0.7705.



Hasil Optuna 10 epoch menunjukkan bahwa konfigurasi terbaik memperoleh mAP50-95 sebesar 0.7299. Meskipun demikian, YOLOv8s tetap menjadi kandidat model terbaik berdasarkan perbandingan keseluruhan metrik validasi.



Evaluasi menggunakan test set diperlukan untuk mengukur kemampuan generalisasi model sebelum menetapkan model final.

