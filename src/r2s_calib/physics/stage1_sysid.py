"""Stage 1 Scalar System Identification for MuJoCo contact parameters (friction, solref, solimp)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from r2s_calib.adapters.base import TelemetryEpisode
from r2s_calib.physics.mujoco_env import DEFAULT_MUJOCO_PARAMS, ContactParams, ParallelJawEnv


@dataclass(frozen=True)
class Stage1Result:
    """Optimized scalar contact parameters and training loss summary."""

    params: ContactParams
    baseline_loss: float
    calibrated_loss: float
    n_evals: int


def _unpack_params(x: np.ndarray) -> ContactParams:
    return ContactParams(
        friction_slide=float(np.clip(x[0], 0.10, 1.20)),
        friction_torsion=DEFAULT_MUJOCO_PARAMS.friction_torsion,
        friction_roll=DEFAULT_MUJOCO_PARAMS.friction_roll,
        solref_timeconst=float(np.clip(x[1], 0.004, 0.08)),
        solref_dampratio=float(np.clip(x[2], 0.40, 2.00)),
        solimp_d0=float(np.clip(x[3], 0.75, 0.99)),
        solimp_dwidth=DEFAULT_MUJOCO_PARAMS.solimp_dwidth,
    )


def _eval_loss(
    x: np.ndarray,
    episodes: list[TelemetryEpisode],
    env: ParallelJawEnv,
) -> float:
    params = _unpack_params(x)
    total_loss = 0.0
    for ep in episodes:
        rollout = env.replay(ep, params)
        mask = ep.in_contact_mask
        if not np.any(mask):
            continue
        ft_rmse = float(np.sqrt(np.mean((rollout.f_t[mask] - ep.f_t[mask]) ** 2)))
        fn_rmse = float(np.sqrt(np.mean((rollout.f_n[mask] - ep.f_n[mask]) ** 2)))
        z_rmse = float(np.sqrt(np.mean((rollout.object_z[mask] - ep.pose[mask, 1]) ** 2)))
        # Weighted multi-objective: tangential force + normal compliance + vertical slip height
        total_loss += ft_rmse + 0.35 * fn_rmse + 12.0 * z_rmse
    return total_loss / max(1, len(episodes))


def fit_stage1_sysid(
    train_episodes: list[TelemetryEpisode],
    env: ParallelJawEnv,
    *,
    maxiter: int = 45,
) -> Stage1Result:
    """Optimize scalar MuJoCo contact parameters strictly on ``train_episodes``."""
    x0 = np.array(
        [
            DEFAULT_MUJOCO_PARAMS.friction_slide,
            DEFAULT_MUJOCO_PARAMS.solref_timeconst,
            DEFAULT_MUJOCO_PARAMS.solref_dampratio,
            DEFAULT_MUJOCO_PARAMS.solimp_d0,
        ],
        dtype=np.float64,
    )
    baseline_loss = _eval_loss(x0, train_episodes, env)

    # Coarse 1D friction grid warm-start so Nelder-Mead never gets stuck in a flat slip plateau
    best_x = x0.copy()
    best_loss = baseline_loss
    for mu_cand in np.linspace(0.20, 0.65, 10):
        cand = x0.copy()
        cand[0] = float(mu_cand)
        loss = _eval_loss(cand, train_episodes, env)
        if loss < best_loss:
            best_loss = loss
            best_x = cand

    bounds = [(0.10, 1.20), (0.004, 0.08), (0.40, 2.00), (0.75, 0.99)]
    res = minimize(
        _eval_loss,
        best_x,
        args=(train_episodes, env),
        method="Nelder-Mead",
        bounds=bounds,
        options={"maxfev": max(40, maxiter * 2), "fatol": 1e-3, "xatol": 1e-3},
    )

    opt_params = _unpack_params(res.x)
    cal_loss = float(res.fun)
    return Stage1Result(
        params=opt_params,
        baseline_loss=baseline_loss,
        calibrated_loss=cal_loss,
        n_evals=int(res.nfev),
    )
