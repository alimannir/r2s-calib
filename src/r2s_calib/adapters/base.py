"""Hardware-agnostic TelemetryEpisode contract for Reality-to-Sim contact calibration."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class TelemetryEpisode:
    """Standardized time-synced tactile + kinematic episode for MuJoCo replay.

    Attributes:
        episode_id: Unique episode identifier.
        object_name: Physical object archetype name.
        mass_kg: Object mass in kilograms.
        fps: Sampling frequency in Hz (180.0 Hz for ARQ-CRISP uSkin Dense Protocol).
        t: Monotonic timestamps in seconds, shape ``(N,)``.
        f_n: Normal contact force magnitude in Newtons (>= 0), shape ``(N,)``.
        f_t: Tangential (shear) contact force magnitude in Newtons (>= 0), shape ``(N,)``.
        slip_label: Binary ground-truth slip indicator (0 or 1), shape ``(N,)``.
        pose: Kinematic state ``[gripper_z, object_z, jaw_aperture, gripper_vz]``, shape ``(N, 4)``.
        source: Origin dataset tag (e.g. ``"arq_crisp"`` or ``"offline_dense_protocol"``).
    """

    episode_id: str
    object_name: str
    mass_kg: float
    fps: float
    t: np.ndarray
    f_n: np.ndarray
    f_t: np.ndarray
    slip_label: np.ndarray
    pose: np.ndarray
    source: str = "real_arq_crisp_zenodo_17336133"
    source_file: str = ""

    def __post_init__(self) -> None:
        n = len(self.t)
        if n < 2:
            raise ValueError("TelemetryEpisode requires at least 2 samples.")
        if self.f_n.shape != (n,) or self.f_t.shape != (n,) or self.slip_label.shape != (n,):
            raise ValueError("t, f_n, f_t, and slip_label must have identical 1D length.")
        if self.pose.shape != (n, 4):
            raise ValueError(f"pose must have shape ({n}, 4), got {self.pose.shape}.")
        if np.any(np.diff(self.t) <= 0.0):
            raise ValueError("Timestamps t must be strictly increasing.")

    @property
    def n_steps(self) -> int:
        return int(len(self.t))

    @property
    def duration_s(self) -> float:
        return float(self.t[-1] - self.t[0])

    @property
    def slip_onset_time(self) -> float | None:
        """Return the first timestamp where ground-truth slip occurs, or None."""
        idx = np.flatnonzero(self.slip_label > 0)
        return float(self.t[idx[0]]) if len(idx) > 0 else None

    @property
    def in_contact_mask(self) -> np.ndarray:
        """Boolean mask indicating active physical contact (f_n > 0.05 N)."""
        return np.asarray(self.f_n > 0.05, dtype=bool)
