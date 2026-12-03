"""End-to-end smoke tests for ARQ-CRISP loader, MJCF builder, Stage 1+2, and artifacts."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from r2s_calib.adapters.arq_crisp import (
    generate_dense_protocol_offline_episodes,
    load_arq_crisp_episodes,
)
from r2s_calib.eval.benchmark import run_benchmark
from r2s_calib.eval.render_video import render_benchmark_plot, render_side_by_side_video
from r2s_calib.physics.mujoco_env import DEFAULT_MUJOCO_PARAMS, build_parallel_jaw_mjcf


def test_mjcf_contains_condim4_and_contact_params() -> None:
    xml = build_parallel_jaw_mjcf(0.25, DEFAULT_MUJOCO_PARAMS)
    assert 'condim="4"' in xml
    assert 'mass="0.2500"' in xml
    assert "solref=" in xml
    assert "solimp=" in xml


def test_arq_crisp_csv_loader_parses_uskin_taxels(tmp_path: Path) -> None:
    csv_path = tmp_path / "wood_bar_trial_01.csv"
    n = 60
    pd.DataFrame(
        {
            "timestamp": [i / 180.0 for i in range(n)],
            "fx_0": [0.15] * n,
            "fy_0": [0.10] * n,
            "fz_0": [1.20] * n,
            "slip": [0] * 40 + [1] * 20,
        }
    ).to_csv(csv_path, index=False)

    episodes = load_arq_crisp_episodes(tmp_path)
    assert len(episodes) == 1
    assert episodes[0].n_steps == n
    assert episodes[0].source == "real_arq_crisp_zenodo_17336133"
    assert episodes[0].slip_onset_time is not None


def test_arq_crisp_zenodo_24taxel_loader(tmp_path: Path) -> None:
    """Verify parser handles official Zenodo 17336133 24-taxel uSkin schema."""
    n = 150
    cols: dict[str, object] = {}
    for i in range(24):
        cols[f"{i}_X"] = [20.0] * n
        cols[f"{i}_Y"] = [15.0] * n
        cols[f"{i}_Z"] = [100.0] * n
    cols["Object"] = ["brush"] * n
    cols["Slip"] = ["Slip_clock"] * n
    cols["Pose"] = ["Pose_45_15_90"] * n
    cols["Experiment"] = [0] * n
    pd.DataFrame(cols).to_csv(tmp_path / "brush_train_val.csv", index=False)

    episodes = load_arq_crisp_episodes(tmp_path, max_episodes=2)
    assert len(episodes) == 1
    assert episodes[0].source == "real_arq_crisp_zenodo_17336133"
    assert episodes[0].source_file == "brush_train_val.csv"
    assert episodes[0].slip_onset_time is not None
    # Verify prepended free-space approach phase exists
    assert not episodes[0].in_contact_mask[0]


def test_stage1_and_stage2_reduce_held_out_error(tmp_path: Path) -> None:
    episodes = generate_dense_protocol_offline_episodes(num_episodes=6, duration_s=2.6, seed=42)
    report, _, _ = run_benchmark(
        episodes,
        sysid_maxiter=20,
        residual_epochs=80,
    )

    # Stage 1 + Stage 2 must substantially beat uncalibrated Baseline MuJoCo on held-out test set
    assert report.stage1.ft_rmse_n < report.baseline.ft_rmse_n
    assert report.stage1_stage2.ft_rmse_n <= report.stage1.ft_rmse_n
    assert report.stage1_stage2.object_z_rmse_mm < report.baseline.object_z_rmse_mm
    assert report.stage1_stage2.free_space_max_residual_n == 0.0

    # Verify chart and short video rendering work end-to-end
    plot_path = render_benchmark_plot(report, tmp_path / "benchmark_plot.png")
    video_path = render_side_by_side_video(
        report.sample_test_episode,
        report.sample_baseline_rollout,
        report.sample_stage2_rollout,
        tmp_path / "sim_vs_calib.mp4",
        duration_s=1.5,
        fps=12,
    )
    assert plot_path.exists() and plot_path.stat().st_size > 10_000
    assert video_path.exists() and video_path.stat().st_size > 10_000
