# Perbandingan Model v1 vs v2 (Re-development)

- **Waktu (UTC):** `2026-12-07T17:49:04.371601+00:00`
- **Keputusan Promosi `v2` ke `champion`:** `KEEP V1`
- **Status Registry:** Alias 'champion' dipertahankan pada model v1.

| Metrik | v1 | v2 |
| :--- | :---: | :---: |
| mAP50 | `0.9419` | `0.8632` |
| mAP50-95 | `0.9003` | `0.8006` |
| Precision | `0.9242` | `0.7791` |
| Recall | `0.8883` | `0.8194` |
| Waktu inference (ms) | `19.61` | `15.74` |

## Catatan Keputusan

- mAP50 v2 (0.8632) lebih rendah dari batas delta (-0.0100) dibanding v1 (0.9419)
- Recall v2 turun 0.0688 (> 0.0200): v1=0.8883 -> v2=0.8194
