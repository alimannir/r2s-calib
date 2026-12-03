"""Strict causal train/test benchmark for Baseline vs Stage 1 vs Stage 1+2 calibration."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from r2s_calib.adapters.base import TelemetryEpisode
from r2s_calib.physics.mujoco_env import (
    DEFAULT_MUJOCO_PARAMS,
    ContactParams,
    ParallelJawEnv,
    SimRollout,
)
from r2s_calib.physics.stage1_sysid import Stage1Result, fit_stage1_sysid
from r2s_calib.physics.stage2_residual import Stage2Result, fit_stage2_residual


@dataclass(frozen=True)
class ConditionMetrics:
    """Held-out test metrics for one simulation condition."""

    name: str
    ft_mae_n: float
    ft_rmse_n: float
    object_z_rmse_mm: float
    slip_onset_error_ms: float
    free_space_max_residual_n: float


@dataclass(frozen=True)
class BenchmarkReport:
    """Full held-out benchmark report and representative test rollouts."""

    backend: str
    data_source: str
    num_train_episodes: int
    num_test_episodes: int
    train_files: list[str]
    test_files: list[str]
    train_episode_ids: list[str]
    test_episode_ids: list[str]
    stage1_params: ContactParams
    baseline: ConditionMetrics
    stage1: ConditionMetrics
    stage1_stage2: ConditionMetrics
    sample_test_episode: TelemetryEpisode
    sample_baseline_rollout: SimRollout
    sample_stage1_rollout: SimRollout
    sample_stage2_rollout: SimRollout

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "backend": self.backend,
            "data_source": self.data_source,
            "num_train_episodes": self.num_train_episodes,
            "num_test_episodes": self.num_test_episodes,
            "train_files": self.train_files,
            "test_files": self.test_files,
            "train_episode_ids": self.train_episode_ids,
            "test_episode_ids": self.test_episode_ids,
            "stage1_params": asdict(self.stage1_params),
            "metrics": {
                "baseline": asdict(self.baseline),
                "stage1": asdict(self.stage1),
                "stage1_stage2": asdict(self.stage1_stage2),
            },
        }


def split_episodes(
    episodes: list[TelemetryEpisode],
    *,
    train_ratio: float = 0.67,
) -> tuple[list[TelemetryEpisode], list[TelemetryEpisode]]:
    """Strict episode-level split (zero frame overlap between train and test)."""
    if len(episodes) < 2:
        raise ValueError("Need at least 2 episodes for a train/test split.")
    n_train = max(1, min(len(episodes) - 1, round(len(episodes) * train_ratio)))
    return episodes[:n_train], episodes[n_train:]


def _evaluate_condition(
    name: str,
    test_episodes: list[TelemetryEpisode],
    rollouts: list[SimRollout],
) -> ConditionMetrics:
    ft_abs_errs: list[np.ndarray] = []
    ft_sq_errs: list[np.ndarray] = []
    z_sq_errs: list[np.ndarray] = []
    onset_errs_ms: list[float] = []
    max_free_res = 0.0

    for ep, ro in zip(test_episodes, rollouts, strict=True):
        contact = ep.in_contact_mask
        free = ~ro.in_contact
        if np.any(free):
            max_free_res = max(max_free_res, float(np.max(np.abs(ro.residual_applied[free]))))

        if np.any(contact):
            diff_ft = ro.f_t[contact] - ep.f_t[contact]
            ft_abs_errs.append(np.abs(diff_ft))
            ft_sq_errs.append(diff_ft**2)
            diff_z = ro.object_z[contact] - ep.pose[contact, 1]
            z_sq_errs.append(diff_z**2)

        gt_onset = ep.slip_onset_time
        pred_onset = ro.slip_onset_time
        if gt_onset is not None:
            if pred_onset is not None:
                onset_errs_ms.append(abs(pred_onset - gt_onset) * 1000.0)
            else:
                # Penalize completely missed slip by remaining duration
                onset_errs_ms.append(abs(ep.t[-1] - gt_onset) * 1000.0)

    ft_mae = float(np.mean(np.concatenate(ft_abs_errs))) if ft_abs_errs else 0.0
    ft_rmse = float(np.sqrt(np.mean(np.concatenate(ft_sq_errs)))) if ft_sq_errs else 0.0
    z_rmse_mm = float(np.sqrt(np.mean(np.concatenate(z_sq_errs))) * 1000.0) if z_sq_errs else 0.0
    onset_err = float(np.mean(onset_errs_ms)) if onset_errs_ms else 0.0

    return ConditionMetrics(
        name=name,
        ft_mae_n=ft_mae,
        ft_rmse_n=ft_rmse,
        object_z_rmse_mm=z_rmse_mm,
        slip_onset_error_ms=onset_err,
        free_space_max_residual_n=max_free_res,
    )


def run_benchmark(
    episodes: list[TelemetryEpisode],
    *,
    env: ParallelJawEnv | None = None,
    train_ratio: float = 0.67,
    sysid_maxiter: int = 40,
    residual_epochs: int = 160,
) -> tuple[BenchmarkReport, Stage1Result, Stage2Result]:
    """Run full 2-stage calibration on train split and evaluate all 3 conditions on test split."""
    sim_env = env or ParallelJawEnv()
    train_eps, test_eps = split_episodes(episodes, train_ratio=train_ratio)

    # Stage 1: Scalar System ID on training episodes only
    stage1_res = fit_stage1_sysid(train_eps, sim_env, maxiter=sysid_maxiter)

    # Stage 2: Contact-Gated Causal Residual trained on Stage 1 residuals (training episodes only)
    stage2_res = fit_stage2_residual(
        train_eps, stage1_res.params, sim_env, epochs=residual_epochs
    )

    # Evaluate on held-out test episodes
    base_rollouts = [sim_env.replay(ep, DEFAULT_MUJOCO_PARAMS) for ep in test_eps]
    s1_rollouts = [sim_env.replay(ep, stage1_res.params) for ep in test_eps]
    s2_rollouts = [
        sim_env.replay(
            ep,
            stage1_res.params,
            residual_fn=stage2_res.model.make_callback(fps=ep.fps),
        )
        for ep in test_eps
    ]

    m_base = _evaluate_condition("Baseline MuJoCo", test_eps, base_rollouts)
    m_s1 = _evaluate_condition("Stage 1 (Friction SysID)", test_eps, s1_rollouts)
    m_s2 = _evaluate_condition("Stage 1 + Stage 2 (Contact-Gated Residual)", test_eps, s2_rollouts)

    # Pick a held-out test episode that exhibits clear slip for visualization
    sample_idx = 0
    for idx, ep in enumerate(test_eps):
        if ep.slip_onset_time is not None:
            sample_idx = idx
            break

    report = BenchmarkReport(
        backend=base_rollouts[0].backend,
        data_source=episodes[0].source,
        num_train_episodes=len(train_eps),
        num_test_episodes=len(test_eps),
        train_files=sorted({ep.source_file for ep in train_eps if ep.source_file}),
        test_files=sorted({ep.source_file for ep in test_eps if ep.source_file}),
        train_episode_ids=[ep.episode_id for ep in train_eps],
        test_episode_ids=[ep.episode_id for ep in test_eps],
        stage1_params=stage1_res.params,
        baseline=m_base,
        stage1=m_s1,
        stage1_stage2=m_s2,
        sample_test_episode=test_eps[sample_idx],
        sample_baseline_rollout=base_rollouts[sample_idx],
        sample_stage1_rollout=s1_rollouts[sample_idx],
        sample_stage2_rollout=s2_rollouts[sample_idx],
    )
    return report, stage1_res, stage2_res
