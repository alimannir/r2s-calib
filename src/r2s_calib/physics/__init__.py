"""Physics simulation, Stage 1 System ID, and Stage 2 Contact-Gated Residual patching."""

from r2s_calib.physics.mujoco_env import (
    DEFAULT_MUJOCO_PARAMS,
    MUJOCO_AVAILABLE,
    ContactParams,
    ParallelJawEnv,
    SimRollout,
    build_parallel_jaw_mjcf,
)
from r2s_calib.physics.stage1_sysid import Stage1Result, fit_stage1_sysid
from r2s_calib.physics.stage2_residual import (
    ContactGatedResidualModel,
    Stage2Result,
    build_causal_features,
    fit_stage2_residual,
)

__all__ = [
    "DEFAULT_MUJOCO_PARAMS",
    "MUJOCO_AVAILABLE",
    "ContactGatedResidualModel",
    "ContactParams",
    "ParallelJawEnv",
    "SimRollout",
    "Stage1Result",
    "Stage2Result",
    "build_causal_features",
    "build_parallel_jaw_mjcf",
    "fit_stage1_sysid",
    "fit_stage2_residual",
]
