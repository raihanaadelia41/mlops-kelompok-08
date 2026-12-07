from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.monitoring import RetrainingRuleConfig, build_monitoring_report  # noqa: E402


def collect_images(folder: Path, limit: int = 100) -> list[Path]:
    exts = {".jpg", ".jpeg", ".png", ".webp"}
    files = sorted(
        [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in exts]
    )
    return files[:limit]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Jalankan simulasi monitoring & data drift."
    )
    parser.add_argument(
        "--ref-images", type=Path, required=True, help="Folder gambar referensi/training"
    )
    parser.add_argument(
        "--sim-images", type=Path, required=True, help="Folder batch gambar simulasi baru"
    )
    parser.add_argument(
        "--ref-labels", type=Path, default=None, help="Folder label YOLO referensi (opsional)"
    )
    parser.add_argument(
        "--sim-labels", type=Path, default=None, help="Folder label YOLO batch simulasi (opsional)"
    )
    parser.add_argument(
        "--model-path", type=Path, default=Path("models/champion_best.pt")
    )
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--psi-threshold", type=float, default=0.20)
    parser.add_argument("--baseline-recall", type=float, default=None)
    parser.add_argument("--current-recall", type=float, default=None)
    parser.add_argument("--current-map50-95", type=float, default=None)
    parser.add_argument("--min-map50-95", type=float, default=0.70)
    parser.add_argument(
        "--out-dir", type=Path, default=Path("reports/monitoring")
    )
    args = parser.parse_args()

    ref_imgs = collect_images(args.ref_images, limit=args.limit)
    sim_imgs = collect_images(args.sim_images, limit=args.limit)

    cfg = RetrainingRuleConfig(
        psi_threshold=args.psi_threshold,
        min_map50_95=args.min_map50_95,
    )
    report = build_monitoring_report(
        ref_images=ref_imgs,
        sim_images=sim_imgs,
        model_path=args.model_path,
        ref_label_dir=args.ref_labels,
        sim_label_dir=args.sim_labels,
        baseline_recall=args.baseline_recall,
        current_recall=args.current_recall,
        current_map50_95=args.current_map50_95,
        config=cfg,
        output_dir=args.out_dir,
    )
    print("Retraining triggered:", report["retraining_triggered"])
    print("PSI scores:", report["psi_scores"])
    print("Saved report to:", args.out_dir / "drift_and_performance_report.md")


if __name__ == "__main__":
    main()
