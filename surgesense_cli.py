"""Standalone CLI runner for Part 2: SurgeSense AI (Tiled YOLOv8s + Video Training + Zone Prediction)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from crowdpulse.surgesense import (
    SURGESENSE_FEATURES_CSV,
    SURGESENSE_MEMORY_NPZ,
    SURGESENSE_METRICS_PATH,
    SURGESENSE_MODEL_PATH,
    SURGESENSE_REPORT_PATH,
    SurgeSenseAI,
)


def _default_video_path() -> Path:
    candidates = [
        Path("D:/CrowdPulse/data/12269404_2320_1080_30fps.mp4"),
        ROOT_DIR / "data" / "12269404_2320_1080_30fps.mp4",
    ]
    for p in candidates:
        if p.exists():
            return p
    return candidates[0]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="SurgeSense AI: Train on CCTV video via tiled YOLOv8s and output zone-wise predictions."
    )
    parser.add_argument("--video", type=Path, default=_default_video_path())
    parser.add_argument("--model", type=str, default="yolov8s.pt")
    parser.add_argument("--train-frames", type=int, default=16)
    parser.add_argument("--train-stride", type=int, default=8)
    parser.add_argument("--predict-frames", type=int, default=45)
    parser.add_argument("--predict-stride", type=int, default=3)
    parser.add_argument("--detect-every", type=int, default=1)
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--conf", type=float, default=0.18)
    parser.add_argument("--no-tile", action="store_true", help="Disable 3x2 overlapping tiles.")
    parser.add_argument("--policy", type=str, default="conservative")
    parser.add_argument(
        "--save-video",
        type=Path,
        default=Path("D:/CrowdPulse/data/surgesense_annotated_output.mp4"),
    )
    parser.add_argument(
        "--save-snapshot",
        type=Path,
        default=Path("D:/CrowdPulse/data/surgesense_snapshot.png"),
    )
    args = parser.parse_args()

    tiled = not args.no_tile
    engine = SurgeSenseAI(
        model_name=args.model,
        yolo_conf=args.conf,
        yolo_imgsz=args.imgsz,
        tiled=tiled,
        decision_policy=args.policy,
    )

    print(
        f"[1/3] Extracting {args.model} (imgsz={args.imgsz}, tiled={tiled}, conf={args.conf}) "
        f"features from: {args.video}"
    )
    df = engine.extract_features_from_video(
        video_path=args.video,
        max_frames=args.train_frames,
        frame_stride=args.train_stride,
    )
    print(f"      Extracted {len(df)} zone observations -> {SURGESENSE_FEATURES_CSV}")
    print(f"      Saved historical bottleneck memory -> {SURGESENSE_MEMORY_NPZ}")

    print("[2/3] Training SurgeSense Random Forest classifier on extracted video features...")
    metrics = engine.train_on_video_features(df)
    print(
        f"      Accuracy: {metrics['accuracy'] * 100:.2f}% | "
        f"Avg YOLOv8 people/frame: {metrics['avg_yolo_people_per_frame']} | "
        f"Real video rows: {metrics['real_video_samples']} | "
        f"Anchor rows added: {metrics['anchor_samples_added']}"
    )
    print(f"      Video class distribution: {metrics['video_class_distribution']}")
    print(f"      Feature importances: {metrics['feature_importances']}")

    print("[3/3] Running Zone-Wise SurgeSense AI Prediction & Visual Output...")
    reports = engine.predict_video(
        video_path=args.video,
        max_frames=args.predict_frames,
        frame_stride=args.predict_stride,
        detect_every=args.detect_every,
        save_annotated_video_path=args.save_video,
        save_snapshot_path=args.save_snapshot,
    )
    avg_people = sum(r.total_people for r in reports) / max(len(reports), 1)
    latest = reports[-1]
    ttc_str = (
        f"{latest.estimated_time_to_critical_min:.1f} min"
        if latest.estimated_time_to_critical_min is not None
        else "Stable"
    )
    print(
        f"\nLatest Frame #{latest.frame_index} (t={latest.timestamp:.2f}s) | "
        f"Total YOLOv8 People: {latest.total_people} (Avg: {avg_people:.1f}/frame) | "
        f"Overall Risk: {latest.overall_risk} ({latest.overall_risk_score:.1f}/100) | TTC: {ttc_str}"
    )
    header = (
        f"{'Zone':<30} {'N':>4} {'Dens':>6} {'Occ%':>6} {'Spd(m/s)':>8} "
        f"{'Heading':<10} {'CR-Score':>8} {'RF-Pred':<9} {'Final':<9} {'TTC':>7}"
    )
    print("-" * len(header))
    print(header)
    print("-" * len(header))
    for z in latest.zones:
        z_ttc = (
            f"{z.estimated_time_to_critical_min:.1f}m"
            if z.estimated_time_to_critical_min is not None
            else "-"
        )
        label = f"{z.zone_name} ({z.subtitle})"
        print(
            f"{label:<30} {z.people_count:>4} {z.density:>6.2f} {z.occupancy_pct:>5.1f}% "
            f"{z.avg_speed_mps:>8.2f} {z.movement_heading:<10} "
            f"{z.crowd_rise_score:>8.1f} {z.rf_category:<9} {z.final_risk:<9} {z_ttc:>7}"
        )

    if latest.alerts:
        print("\nGuard Dispatch Directives:")
        for a in latest.alerts:
            print(f"  * {a}")

    print(
        f"\nArtifacts saved: {SURGESENSE_MODEL_PATH}, {SURGESENSE_METRICS_PATH}, "
        f"{SURGESENSE_REPORT_PATH}, {args.save_video}, {args.save_snapshot}"
    )


if __name__ == "__main__":
    main()
