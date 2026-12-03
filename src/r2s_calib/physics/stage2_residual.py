"""Stage 2 Contact-Gated Causal Residual Physics Patch (OFF in free space, ON at contact)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from r2s_calib.adapters.base import TelemetryEpisode
from r2s_calib.physics.mujoco_env import ContactParams, ParallelJawEnv, ResidualCallback


def build_causal_features(
    sim_f_n: np.ndarray,
    sim_f_t: np.ndarray,
    gripper_vz: np.ndarray,
    fps: float,
) -> np.ndarray:
    """Build strictly causal, scale-invariant per-step features using ONLY indices ``<= t``.

    Features per timestep (8 dims, dimensionless where possible for cross-mass generalization):
        0: shear_ratio = sim_f_t[t] / (sim_f_n[t] + 0.1)
        1: relative normal force rate = causal d(sim_f_n)/dt / (sim_f_n[t] + 0.1)
        2: relative shear force rate  = causal d(sim_f_t)/dt / (sim_f_n[t] + 0.1)
        3: gripper_vz[t]
        4: causal 10-step EMA of shear_ratio
        5: causal 10-step EMA of relative normal force rate
        6: shear_ratio - ema_ratio (transient Stribeck / onset deviation)
        7: log1p(sim_f_n[t])
    """
    n = len(sim_f_n)
    dt = 1.0 / fps
    feats = np.zeros((n, 8), dtype=np.float32)
    if n == 0:
        return feats

    ema_ratio = 0.0
    ema_rel_dfn = 0.0
    alpha = 0.15

    for t in range(n):
        fn_t = float(sim_f_n[t])
        ft_t = float(sim_f_t[t])
        denom = fn_t + 0.1
        ratio = ft_t / denom

        k = min(t, 4)
        if k > 0:
            rel_dfn = (fn_t - float(sim_f_n[t - k])) / (k * dt * denom)
            rel_dft = (ft_t - float(sim_f_t[t - k])) / (k * dt * denom)
        else:
            rel_dfn = 0.0
            rel_dft = 0.0

        ema_ratio = alpha * ratio + (1.0 - alpha) * ema_ratio
        ema_rel_dfn = alpha * rel_dfn + (1.0 - alpha) * ema_rel_dfn

        feats[t, 0] = ratio
        feats[t, 1] = np.clip(rel_dfn, -15.0, 15.0)
        feats[t, 2] = np.clip(rel_dft, -15.0, 15.0)
        feats[t, 3] = float(gripper_vz[t])
        feats[t, 4] = ema_ratio
        feats[t, 5] = np.clip(ema_rel_dfn, -15.0, 15.0)
        feats[t, 6] = ratio - ema_ratio
        feats[t, 7] = float(np.log1p(max(0.0, fn_t)))

    return feats


class ContactGatedResidualModel(nn.Module):
    """Lightweight CPU-first causal MLP predicting dimensionless friction residual ``delta_mu``.

    Applied as ``delta_f_t = delta_mu * sim_f_n * contact_gate`` so it generalizes cleanly
    across objects of different masses (47g to 356g) while remaining **identically 0.0**
    whenever ``contact_gate == 0`` (free space).
    """

    def __init__(
        self,
        in_dim: int = 8,
        hidden_dim: int = 32,
        max_delta_mu: float = 0.22,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.max_delta_mu = max_delta_mu
        self.register_buffer("feat_mean", torch.zeros(in_dim, dtype=torch.float32))
        self.register_buffer("feat_std", torch.ones(in_dim, dtype=torch.float32))

    def set_normalization(self, mean: np.ndarray, std: np.ndarray) -> None:
        self.feat_mean.copy_(torch.as_tensor(mean, dtype=torch.float32))
        self.feat_std.copy_(torch.as_tensor(np.maximum(std, 1e-4), dtype=torch.float32))

    def forward(self, x: torch.Tensor, contact_gate: torch.Tensor) -> torch.Tensor:
        """Predict bounded dimensionless friction residual ``delta_mu`` gated by contact."""
        x_norm = (x - self.feat_mean) / self.feat_std
        raw = self.max_delta_mu * torch.tanh(self.net(x_norm))
        # Hard multiplicative contact gate: identically 0.0 whenever contact_gate == 0.0
        return raw * contact_gate.unsqueeze(-1)

    def make_callback(self, fps: float) -> ResidualCallback:
        """Create a strictly causal step-by-step callback returning ``delta_f_t`` (N)."""
        self.eval()
        dt = 1.0 / fps
        alpha = 0.15
        state = {"ema_ratio": 0.0, "ema_rel_dfn": 0.0, "ema_out": 0.0}

        def _callback(
            step_idx: int,
            in_contact: bool,
            sim_f_n: float,
            sim_f_t: float,
            gripper_vz: float,
            hist_f_n: np.ndarray,
            hist_f_t: np.ndarray,
        ) -> float:
            denom = sim_f_n + 0.1
            ratio = sim_f_t / denom
            k = min(step_idx, 4)
            if k > 0 and len(hist_f_n) >= k:
                rel_dfn = (sim_f_n - float(hist_f_n[-k])) / (k * dt * denom)
                rel_dft = (sim_f_t - float(hist_f_t[-k])) / (k * dt * denom)
            else:
                rel_dfn = 0.0
                rel_dft = 0.0

            state["ema_ratio"] = alpha * ratio + (1.0 - alpha) * state["ema_ratio"]
            state["ema_rel_dfn"] = alpha * rel_dfn + (1.0 - alpha) * state["ema_rel_dfn"]

            # Hard free-space gate: guaranteed 0.0 without touching free-space integration
            if not in_contact:
                state["ema_out"] = 0.0
                return 0.0

            feat = np.array(
                [
                    ratio,
                    float(np.clip(rel_dfn, -15.0, 15.0)),
                    float(np.clip(rel_dft, -15.0, 15.0)),
                    gripper_vz,
                    state["ema_ratio"],
                    float(np.clip(state["ema_rel_dfn"], -15.0, 15.0)),
                    ratio - state["ema_ratio"],
                    float(np.log1p(max(0.0, sim_f_n))),
                ],
                dtype=np.float32,
            )
            with torch.no_grad():
                x_t = torch.from_numpy(feat).unsqueeze(0)
                gate_t = torch.ones(1, dtype=torch.float32)
                delta_mu = float(self.forward(x_t, gate_t).item())
            raw_df_t = delta_mu * sim_f_n
            # Causal low-pass smoothing prevents high-frequency solver chatter in MuJoCo
            state["ema_out"] = 0.25 * raw_df_t + 0.75 * state["ema_out"]
            return state["ema_out"]

        return _callback


@dataclass(frozen=True)
class Stage2Result:
    """Trained Stage 2 contact-gated residual model and training summary."""

    model: ContactGatedResidualModel
    final_train_loss: float
    epochs: int


def fit_stage2_residual(
    train_episodes: list[TelemetryEpisode],
    stage1_params: ContactParams,
    env: ParallelJawEnv,
    *,
    epochs: int = 160,
    lr: float = 3e-3,
    seed: int = 42,
) -> Stage2Result:
    """Train the Stage 2 contact-gated causal residual model on Stage 1 residuals."""
    torch.manual_seed(seed)

    xs: list[np.ndarray] = []
    gates: list[np.ndarray] = []
    fns: list[np.ndarray] = []
    ys: list[np.ndarray] = []

    for ep in train_episodes:
        s1_rollout = env.replay(ep, stage1_params)
        feats = build_causal_features(s1_rollout.f_n, s1_rollout.f_t, ep.pose[:, 3], fps=ep.fps)
        gate = s1_rollout.in_contact.astype(np.float32)
        target_res = (ep.f_t - s1_rollout.f_t).astype(np.float32)
        xs.append(feats)
        gates.append(gate)
        fns.append(s1_rollout.f_n.astype(np.float32))
        ys.append(target_res)

    x_all = np.concatenate(xs, axis=0)
    gate_all = np.concatenate(gates, axis=0)
    fn_all = np.concatenate(fns, axis=0)
    y_all = np.concatenate(ys, axis=0)

    # Fit feature normalization strictly on training contact frames (zero test leakage)
    contact_idx = gate_all > 0.5
    mean = x_all[contact_idx].mean(axis=0) if np.any(contact_idx) else np.zeros(8, dtype=np.float32)
    std = x_all[contact_idx].std(axis=0) if np.any(contact_idx) else np.ones(8, dtype=np.float32)

    model = ContactGatedResidualModel(in_dim=8, hidden_dim=32, max_delta_mu=0.22)
    model.set_normalization(mean, std)

    x_t = torch.from_numpy(x_all)
    g_t = torch.from_numpy(gate_all)
    fn_t = torch.from_numpy(fn_all).unsqueeze(-1)
    y_t = torch.from_numpy(y_all).unsqueeze(-1)
    mask_t = g_t.unsqueeze(-1)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=5e-3)
    loss_fn = nn.SmoothL1Loss(beta=0.05, reduction="none")

    final_loss = 0.0
    model.train()
    for _ in range(epochs):
        optimizer.zero_grad()
        delta_mu = model(x_t, g_t)
        pred_df_t = delta_mu * fn_t
        per_sample = loss_fn(pred_df_t, y_t) * mask_t
        loss = per_sample.sum() / torch.clamp(mask_t.sum(), min=1.0)
        loss.backward()
        optimizer.step()
        final_loss = float(loss.item())

    model.eval()
    return Stage2Result(model=model, final_train_loss=final_loss, epochs=epochs)
