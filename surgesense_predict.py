"""Standalone CLI runner for Part 3: SurgeSense Stampede Prediction System.

Runs Stratified K-Fold CV & Random Forest training on YOLOv8-extracted CCTV
features, compares linear CROWD-RISE vs. non-linear RF decisions, generates
multi-horizon zone forecasts (+30s, +1m, +2m, +5m), guard deployment plans,
venue maintenance recommendations, JSON reports, and analytical PNG charts.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from crowdpulse.predictor import (
    EVAL_CHART_PATH,
    FORECAST_CHART_PATH,
    FORECAST_REPORT_PATH,
    StampedePredictionSystem,
)
from crowdpulse.surgesense import (
    SURGESENSE_FEATURES_CSV,
    SURGESENSE_MEMORY_NPZ,
    SurgeSenseAI,
)


def _default_path(d_drive_path: Path, workspace_path: Path) -> Path:
    return d_drive_path if d_drive_path.exists() else workspace_path


def _default_video_path() -> Path:
    d_vid = Path("D:/CrowdPulse/data/12269404_2320_1080_30fps.mp4")
    w_vid = ROOT_DIR / "data" / "12269404_2320_1080_30fps.mp4"
    return _default_path(d_vid, w_vid)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Part 3 — SurgeSense Stampede Prediction System "
            "(Stratified CV + Multi-Horizon Forecast + Guard & Maintenance Plan)."
        )
    )
    parser.add_argument(
        "--features",
        type=Path,
        default=_default_path(
            Path("D:/CrowdPulse/data/surgesense_video_features.csv"),
            SURGESENSE_FEATURES_CSV,
        ),
        help="Path to YOLOv8-extracted zone features CSV.",
    )
    parser.add_argument(
        "--memory",
        type=Path,
        default=_default_path(
            Path("D:/CrowdPulse/models/surgesense_bottleneck_map.npz"),
            SURGESENSE_MEMORY_NPZ,
        ),
        help="Path to HistoricalBottleneckMemory .npz file.",
    )
    parser.add_argument(
        "--video",
        type=Path,
        default=_default_video_path(),
        help="Optional CCTV video path (used only when --extract is set).",
    )
    parser.add_argument(
        "--extract",
        action="store_true",
        help="Re-extract features & bottleneck memory from --video before predicting.",
    )
    parser.add_argument("--max-frames", type=int, default=16)
    parser.add_argument("--stride", type=int, default=8)
    parser.add_argument(
        "--policy",
        type=str,
        choices=["conservative", "average", "rf_primary"],
        default="conservative",
    )
    parser.add_argument("--report-out", type=Path, default=FORECAST_REPORT_PATH)
    parser.add_argument("--forecast-chart", type=Path, default=FORECAST_CHART_PATH)
    parser.add_argument("--eval-chart", type=Path, default=EVAL_CHART_PATH)
    args = parser.parse_args()

    if args.extract:
        print(f"[0/4] Extracting YOLOv8s features from CCTV footage: {args.video}")
        extractor = SurgeSenseAI(decision_policy=args.policy)
        features_df = extractor.extract_features_from_video(
            video_path=args.video,
            max_frames=args.max_frames,
            frame_stride=args.stride,
            save_csv_path=args.features,
            save_memory_path=args.memory,
        )
        source_name = args.video.name
    else:
        if not args.features.exists():
            raise FileNotFoundError(
                f"Feature CSV not found: {args.features}. "
                "Pass --video <path> --extract to build it first."
            )
        features_df = pd.read_csv(args.features)
        source_name = args.features.name

    system = StampedePredictionSystem(decision_policy=args.policy)

    print(f"[1/3] Training & cross-validating Random Forest on {len(features_df)} zone rows...")
    ev = system.evaluate_and_train(features_df)
    print(
        f"      Stratified {ev.cv_folds}-Fold CV Accuracy: "
        f"{ev.cv_accuracy_mean * 100:.2f}% +/- {ev.cv_accuracy_std * 100:.2f}% | "
        f"Holdout 80/20 Accuracy: {ev.holdout_accuracy * 100:.2f}% | "
        f"Anchor rows added: {ev.n_anchor_rows}"
    )
    print(f"      Class distribution: {ev.class_distribution}")
    print(f"      Feature importances: {ev.feature_importances}")
    print(
        f"      CROWD-RISE vs RF Agreement (OOF): {ev.crowd_rise_vs_rf_agreement_pct:.2f}% "
        f"({len(ev.disagreement_examples)} highlighted divergence cases)"
    )

    print("[2/3] Generating multi-horizon stampede forecast (+30s, +1m, +2m, +5m)...")
    mem_path = args.memory if args.memory.exists() else None
    report = system.forecast_zones(
        features_df=features_df,
        source=source_name,
        historical_memory_path=mem_path,
    )

    ttc_txt = (
        f"{report.earliest_ttc_min:.2f} min"
        if report.earliest_ttc_min is not None
        else "Stable"
    )
    print(
        f"\nOverall Risk: {report.overall_risk} | "
        f"Peak Stampede Prob: {report.overall_stampede_prob_pct:.1f}% | "
        f"Highest-Risk Zone: {report.highest_risk_zone} | Earliest TTC: {ttc_txt}\n"
    )

    header = (
        f"{'Zone':<28} {'Pax':>3} {'Dens':>5} {'Trnd/m':>7} {'Choke%':>6} "
        f"{'Now%':>6} {'+30s%':>6} {'+1m%':>6} {'+2m%':>6} {'+5m%':>6} "
        f"{'Risk':<9} {'TTC':>7}"
    )
    print("-" * len(header))
    print(header)
    print("-" * len(header))
    for zf in report.zones:
        h_map = {h.horizon_label: h for h in zf.horizons}
        z_ttc = f"{zf.estimated_ttc_min:.2f}m" if zf.estimated_ttc_min is not None else "Stable"
        label = f"{zf.zone_name}: {zf.subtitle}"[:27]
        print(
            f"{label:<28} {zf.current_people:>3d} {zf.current_density:>5.2f} "
            f"{zf.density_trend_per_min:>+7.3f} {zf.historical_choke_score_pct:>5.1f}% "
            f"{zf.current_stampede_prob_pct:>5.1f}% "
            f"{h_map['+30s'].stampede_probability_pct:>5.1f}% "
            f"{h_map['+1m'].stampede_probability_pct:>5.1f}% "
            f"{h_map['+2m'].stampede_probability_pct:>5.1f}% "
            f"{h_map['+5m'].stampede_probability_pct:>5.1f}% "
            f"{zf.current_final_risk:<9} {z_ttc:>7}"
        )
    print("-" * len(header))

    print("\nImmediate Guard Deployment Plan:")
    for alert in report.immediate_alerts:
        print(f"  * {alert}")

    print("\nPreventive Venue Maintenance Plan:")
    for item in report.maintenance_plan:
        print(f"  * {item}")

    if ev.disagreement_examples:
        print("\nCROWD-RISE vs RF Divergence Examples:")
        for ex in ev.disagreement_examples[:3]:
            print(
                f"  * Frame {ex['frame']} {ex['zone_id']} (D={ex['density']}, "
                f"CR={ex['crowd_rise_cat']} [{ex['crowd_rise_score']}] vs "
                f"RF={ex['rf_cat']}): {ex['reason']}"
            )

    print("\n[3/3] Rendering prediction & model evaluation charts...")
    args.report_out.parent.mkdir(parents=True, exist_ok=True)
    args.report_out.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
    fc_path, ev_path = system.generate_visual_charts(
        features_df=features_df,
        report=report,
        forecast_chart_path=args.forecast_chart,
        eval_chart_path=args.eval_chart,
    )
    print(f"      Saved JSON forecast report -> {args.report_out}")
    print(f"      Saved Forecast Chart       -> {fc_path}")
    print(f"      Saved Model Eval Chart     -> {ev_path}")


if __name__ == "__main__":
    main()
