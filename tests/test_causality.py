"""Strict causality and free-space gate invariants for Stage 2 residual physics."""

from __future__ import annotations

import numpy as np
import torch

from r2s_calib.adapters.arq_crisp import generate_dense_protocol_offline_episodes
from r2s_calib.physics.mujoco_env import DEFAULT_MUJOCO_PARAMS, ParallelJawEnv
from r2s_calib.physics.stage2_residual import (
    ContactGatedResidualModel,
    build_causal_features,
    fit_stage2_residual,
)


def test_causal_features_have_zero_lookahead_bias() -> None:
    """Mutating future samples at t >= cutoff must not change any feature at t < cutoff."""
    rng = np.random.default_rng(7)
    n = 200
    f_n = rng.uniform(0.0, 5.0, size=n)
    f_t = rng.uniform(0.0, 2.0, size=n)
    gvz = rng.uniform(-0.1, 0.2, size=n)

    cutoff = 100
    f_n_mut = f_n.copy()
    f_t_mut = f_t.copy()
    gvz_mut = gvz.copy()
    f_n_mut[cutoff:] += 50.0
    f_t_mut[cutoff:] += 25.0
    gvz_mut[cutoff:] -= 10.0

    feats_orig = build_causal_features(f_n, f_t, gvz, fps=180.0)
    feats_mut = build_causal_features(f_n_mut, f_t_mut, gvz_mut, fps=180.0)

    np.testing.assert_array_equal(feats_orig[:cutoff], feats_mut[:cutoff])


def test_contact_gate_is_identically_zero_in_free_space() -> None:
    """When contact_gate == 0, model output must be identically 0.0 regardless of input."""
    model = ContactGatedResidualModel(in_dim=8, hidden_dim=32, max_delta_mu=0.22)
    x = torch.randn(64, 8) * 10.0
    gate_off = torch.zeros(64, dtype=torch.float32)

    with torch.no_grad():
        out = model(x, gate_off)

    assert torch.all(out == 0.0)


def test_replay_callback_free_space_gate_is_zero_on_episodes() -> None:
    """During free-space approach frames (in_contact == False), residual_applied == 0.0."""
    episodes = generate_dense_protocol_offline_episodes(num_episodes=4, duration_s=2.0, seed=10)
    env = ParallelJawEnv()
    s2 = fit_stage2_residual(episodes[:2], DEFAULT_MUJOCO_PARAMS, env, epochs=30)

    rollout = env.replay(
        episodes[2],
        DEFAULT_MUJOCO_PARAMS,
        residual_fn=s2.model.make_callback(fps=episodes[2].fps),
    )
    free_mask = ~rollout.in_contact
    assert np.any(free_mask), "Episode must contain a free-space approach segment."
    assert np.all(rollout.residual_applied[free_mask] == 0.0)
