# Laporan Monitoring, Data Drift, dan Performa Model

- **Waktu (UTC):** `2026-12-07T17:37:18.563483+00:00`
- **Jenis Data:** Simulasi batch data baru (gambar yang tidak dipakai saat *training*, bukan data produksi nyata)
- **Jumlah Gambar Referensi / Batch Simulasi:** `100` / `50`
- **Status Pemicu Retraining:** `TRIGGERED`

## Skor PSI Karakteristik Input & Prediksi

| Fitur / Metrik | PSI | Ambang | Status |
| :--- | :---: | :---: | :---: |
| `img_width` | `0.0000` | `0.20` | `OK` |
| `img_height` | `0.0000` | `0.20` | `OK` |
| `aspect_ratio` | `0.0000` | `0.20` | `OK` |
| `brightness` | `3.9087` | `0.20` | `DRIFT (> ambang)` |
| `contrast` | `1.3333` | `0.20` | `DRIFT (> ambang)` |
| `bbox_area_norm` | `0.3547` | `0.20` | `DRIFT (> ambang)` |
| `objects_per_image` | `0.0000` | `0.20` | `OK` |

## Alasan / Status Aturan Retraining

- PSI > 0.20 terdeteksi pada fitur: {'brightness': 3.9087, 'contrast': 1.3333, 'bbox_area_norm': 0.3547}
