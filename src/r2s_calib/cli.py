"""End-to-end CLI for the r2s-calib Grant Demo."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from r2s_calib.adapters.arq_crisp import (
    download_arq_crisp,
    generate_dense_protocol_offline_episodes,
    load_arq_crisp_episodes,
)
from r2s_calib.eval.benchmark import run_benchmark
from r2s_calib.eval.render_video import render_benchmark_plot, render_side_by_side_video
from r2s_calib.physics.mujoco_env import MUJOCO_AVAILABLE, ParallelJawEnv


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="r2s-calib Grant Demo: 2-Stage Reality-to-Sim Contact Physics Calibration."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/arq_crisp"),
        help="Directory for ARQ-CRISP 2025 Slip Detection Dataset.",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("results"),
        help="Output directory for benchmark_plot.png, sim_vs_calib.mp4, and metrics JSON.",
    )
    parser.add_argument(
        "--offline-demo",
        action="store_true",
        help="Explicitly use deterministic offline Dense-Protocol episodes (for CI/offline dev).",
    )
    parser.add_argument(
        "--no-synthetic-fallback",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Fail loudly if real ARQ-CRISP CSVs are missing (default: True).",
    )
    parser.add_argument(
        "--video-duration",
        type=float,
        default=30.0,
        help="Output side-by-side MP4 duration in seconds (default: 30.0).",
    )
    parser.add_argument(
        "--require-mujoco",
        action="store_true",
        help="Fail if native mujoco is not installed.",
    )
    args = parser.parse_args(argv)

    # 1. Load real ARQ-CRISP 2025 dataset (fail loudly by default unless --offline-demo)
    if args.offline_demo:
        episodes = generate_dense_protocol_offline_episodes(num_episodes=12)
    else:
        try:
            download_arq_crisp(args.data_dir)
            episodes = load_arq_crisp_episodes(args.data_dir, max_episodes=12)
        except Exception as exc:
            if args.no_synthetic_fallback:
                raise RuntimeError(
                    f"Real ARQ-CRISP dataset failed to load from '{args.data_dir}': {exc}\n"
                    "Run `uv run python scripts/fetch_arq_crisp_zenodo.py` on an online terminal "
                    "to download Zenodo record 17336133, or pass `--offline-demo` explicitly."
                ) from exc
            print(
                f"[r2s-calib] Could not fetch/parse ARQ-CRISP online ({exc}). "
                "Falling back to deterministic offline Dense-Protocol benchmark episodes."
            )
            episodes = generate_dense_protocol_offline_episodes(num_episodes=12)

    # 2. Run 2-stage calibration & held-out benchmark
    env = ParallelJawEnv(require_mujoco=args.require_mujoco)
    report, s1_res, s2_res = run_benchmark(episodes, env=env)

    # 3. Export metrics, publication plot, and 30s side-by-side video
    args.results_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = args.results_dir / "benchmark_metrics.json"
    plot_path = args.results_dir / "benchmark_plot.png"
    video_path = args.results_dir / "sim_vs_calib.mp4"
    snap_path = args.results_dir / "sim_vs_calib_3d_snapshot.png"

    metrics_path.write_text(json.dumps(report.to_summary_dict(), indent=2) + "\n", encoding="utf-8")
    render_benchmark_plot(report, plot_path)
    render_side_by_side_video(
        report.sample_test_episode,
        report.sample_baseline_rollout,
        report.sample_stage2_rollout,
        video_path,
        duration_s=args.video_duration,
        calibrated_params=s1_res.params,
        snapshot_path=snap_path,
    )

    print("\n=== r2s-calib Grant Demo Results (Held-Out Test Set) ===")
    print(f"  Physics Backend : {report.backend} (mujoco installed: {MUJOCO_AVAILABLE})")
    print(f"  Data Source     : {report.data_source}")
    print(
        f"  Split           : {report.num_train_episodes} train / {report.num_test_episodes} test"
    )
    print(
        f"  Stage 1 Params  : mu_slide={s1_res.params.friction_slide:.3f}, "
        f"solref=({s1_res.params.solref_timeconst:.4f}, {s1_res.params.solref_dampratio:.2f}), "
        f"solimp_d0={s1_res.params.solimp_d0:.3f}"
    )
    print(f"  Stage 2 Loss    : {s2_res.final_train_loss:.4f} ({s2_res.epochs} epochs)")
    print("")
    print(
        f"{'Condition':<42} | {'F_t MAE':>8} | {'F_t RMSE':>8} | "
        f"{'Slip Z RMSE':>11} | {'Onset Err':>9} | {'Free Gate':>9}"
    )
    print("-" * 102)
    for m in (report.baseline, report.stage1, report.stage1_stage2):
        print(
            f"{m.name:<42} | {m.ft_mae_n:>6.3f} N | {m.ft_rmse_n:>6.3f} N | "
            f"{m.object_z_rmse_mm:>8.2f} mm | {m.slip_onset_error_ms:>6.1f} ms | "
            f"{m.free_space_max_residual_n:>7.4f} N"
        )
    print("")
    print(f"  Saved Metrics : {metrics_path}")
    print(f"  Saved Chart   : {plot_path}")
    print(f"  Saved Video   : {video_path}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
