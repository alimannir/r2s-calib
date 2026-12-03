"""MuJoCo condim="4" parallel-jaw pinch & slip-lift environment with residual force injection."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from r2s_calib.adapters.base import TelemetryEpisode

try:
    import mujoco  # type: ignore[import-not-found]

    MUJOCO_AVAILABLE = True
except ImportError:
    mujoco = None
    MUJOCO_AVAILABLE = False


@dataclass(frozen=True)
class ContactParams:
    """MuJoCo contact physics parameters optimized in Stage 1 System ID."""

    friction_slide: float = 0.24
    friction_torsion: float = 0.005
    friction_roll: float = 0.0001
    solref_timeconst: float = 0.02
    solref_dampratio: float = 1.0
    solimp_d0: float = 0.90
    solimp_dwidth: float = 0.95


# Uncalibrated baseline MuJoCo parameters (under-estimates elastomer grip friction -> slips early)
DEFAULT_MUJOCO_PARAMS = ContactParams(
    friction_slide=0.24,
    friction_torsion=0.005,
    friction_roll=0.0001,
    solref_timeconst=0.02,
    solref_dampratio=1.0,
    solimp_d0=0.90,
    solimp_dwidth=0.95,
)


@dataclass(frozen=True)
class SimRollout:
    """Output trajectory of a forward simulation replay."""

    t: np.ndarray
    f_n: np.ndarray
    f_t: np.ndarray
    object_z: np.ndarray
    gripper_z: np.ndarray
    in_contact: np.ndarray
    slip_pred: np.ndarray
    residual_applied: np.ndarray
    backend: str

    @property
    def slip_onset_time(self) -> float | None:
        idx = np.flatnonzero(self.slip_pred > 0)
        return float(self.t[idx[0]]) if len(idx) > 0 else None


# Residual callback signature:
# (step_idx, in_contact, sim_f_n, sim_f_t, gripper_vz, history_f_n, history_f_t) -> delta_f_t
ResidualCallback = Callable[
    [int, bool, float, float, float, np.ndarray, np.ndarray],
    float,
]


def build_parallel_jaw_mjcf(mass_kg: float, params: ContactParams) -> str:
    """Build a valid MuJoCo MJCF XML model for a condim="4" parallel-jaw pinch & slip-lift rig."""
    friction_str = (
        f"{params.friction_slide:.5f} {params.friction_torsion:.5f} {params.friction_roll:.6f}"
    )
    solref_str = f"{params.solref_timeconst:.5f} {params.solref_dampratio:.5f}"
    solimp_str = f"{params.solimp_d0:.4f} {params.solimp_dwidth:.4f} 0.001 0.5 2"

    return f"""<mujoco model="r2s_parallel_jaw_slip">
  <option timestep="0.001" gravity="0 0 -9.81" integrator="implicitfast" cone="elliptic"/>
  <visual>
    <headlight diffuse="0.72 0.72 0.75" ambient="0.32 0.34 0.38" specular="0.2 0.2 0.2"/>
    <rgba haze="0.10 0.14 0.20 1"/>
  </visual>
  <asset>
    <texture name="grid_tex" type="2d" builtin="checker" rgb1="0.18 0.22 0.28" rgb2="0.24 0.29 0.36"
             width="512" height="512" mark="edge" markrgb="0.35 0.42 0.50"/>
    <material name="grid_mat" texture="grid_tex" texrepeat="6 6" reflectance="0.12"/>
  </asset>
  <worldbody>
    <light pos="0.35 -0.45 0.75" dir="-0.35 0.45 -0.75" diffuse="0.85 0.85 0.85" castshadow="true"/>
    <light pos="-0.35 -0.35 0.55" dir="0.35 0.35 -0.55" diffuse="0.45 0.48 0.55"/>
    <camera name="demo_cam" pos="0.19 -0.31 0.22" xyaxes="0.85 0.52 0 -0.18 0.30 0.94"/>
    <geom name="table" type="plane" size="0.5 0.5 0.01" material="grid_mat"
          condim="4" friction="0.6 0.005 0.0001"/>

    <body name="object" pos="0 0 0.06">
      <joint name="obj_free" type="free"/>
      <geom name="obj_geom" type="box" size="0.025 0.025 0.06" mass="{mass_kg:.4f}"
            rgba="0.92 0.42 0.16 1" condim="4"
            friction="{friction_str}" solref="{solref_str}" solimp="{solimp_str}"/>
    </body>

    <body name="gripper_base" pos="0 0 0.06">
      <joint name="lift_z" type="slide" axis="0 0 1" range="0.0 0.35" damping="8.0"/>
      <geom name="wrist_bar" type="box" pos="0 0 0.085" size="0.065 0.016 0.014"
            rgba="0.78 0.82 0.88 1" contype="0" conaffinity="0"/>
      <geom name="wrist_stem" type="cylinder" pos="0 0 0.13" size="0.016 0.038"
            rgba="0.30 0.36 0.44 1" contype="0" conaffinity="0"/>

      <body name="left_finger" pos="-0.045 0 0">
        <joint name="left_jaw" type="slide" axis="1 0 0" range="-0.03 0.03" damping="2.0"/>
        <geom name="left_arm" type="box" pos="-0.008 0 0.045" size="0.006 0.014 0.042"
              rgba="0.55 0.60 0.68 1" contype="0" conaffinity="0"/>
        <geom name="left_pad" type="box" size="0.008 0.022 0.028" rgba="0.15 0.58 0.95 1"
              condim="4" friction="{friction_str}" solref="{solref_str}" solimp="{solimp_str}"/>
      </body>

      <body name="right_finger" pos="0.045 0 0">
        <joint name="right_jaw" type="slide" axis="-1 0 0" range="-0.03 0.03" damping="2.0"/>
        <geom name="right_arm" type="box" pos="0.008 0 0.045" size="0.006 0.014 0.042"
              rgba="0.55 0.60 0.68 1" contype="0" conaffinity="0"/>
        <geom name="right_pad" type="box" size="0.008 0.022 0.028" rgba="0.15 0.58 0.95 1"
              condim="4" friction="{friction_str}" solref="{solref_str}" solimp="{solimp_str}"/>
      </body>
    </body>
  </worldbody>

  <actuator>
    <position name="lift_act" joint="lift_z" kp="800" kv="45"/>
    <motor name="left_pinch" joint="left_jaw" gear="1"/>
    <motor name="right_pinch" joint="right_jaw" gear="1"/>
  </actuator>
</mujoco>
"""


class ParallelJawEnv:
    """Parallel-jaw pinch & slip-lift simulator supporting native MuJoCo + offline fallback."""

    def __init__(self, *, require_mujoco: bool = False) -> None:
        if require_mujoco and not MUJOCO_AVAILABLE:
            raise ImportError(
                "mujoco is not installed in this environment. Run `uv sync` with network access "
                "to install mujoco>=3.2.0."
            )
        self._require_mujoco = require_mujoco

    def replay(
        self,
        episode: TelemetryEpisode,
        params: ContactParams,
        *,
        residual_fn: ResidualCallback | None = None,
    ) -> SimRollout:
        """Replay a real telemetry episode under ``params`` and optional Stage 2 residual patch."""
        if MUJOCO_AVAILABLE:
            return self._replay_mujoco(episode, params, residual_fn=residual_fn)
        return self._replay_analytical_fallback(episode, params, residual_fn=residual_fn)

    def _replay_mujoco(
        self,
        episode: TelemetryEpisode,
        params: ContactParams,
        *,
        residual_fn: ResidualCallback | None = None,
    ) -> SimRollout:
        assert mujoco is not None
        xml = build_parallel_jaw_mjcf(episode.mass_kg, params)
        model = mujoco.MjModel.from_xml_string(xml)
        data = mujoco.MjData(model)

        obj_geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "obj_geom")
        left_pad_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "left_pad")
        right_pad_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "right_pad")
        obj_qpos_adr = model.jnt_qposadr[
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "obj_free")
        ]
        obj_dof_adr = model.jnt_dofadr[
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "obj_free")
        ]

        n = episode.n_steps
        dt_step = 1.0 / episode.fps
        substeps = max(1, round(dt_step / model.opt.timestep))

        sim_fn = np.zeros(n, dtype=np.float64)
        sim_ft = np.zeros(n, dtype=np.float64)
        base_ft_hist = np.zeros(n, dtype=np.float64)
        sim_obj_z = np.zeros(n, dtype=np.float64)
        sim_grip_z = np.zeros(n, dtype=np.float64)
        in_contact = np.zeros(n, dtype=bool)
        slip_pred = np.zeros(n, dtype=np.int64)
        res_applied = np.zeros(n, dtype=np.float64)

        for i in range(n):
            target_gz = float(episode.pose[i, 0]) - 0.06
            gvz = float(episode.pose[i, 3])
            cmd_fn = float(episode.f_n[i])

            data.ctrl[0] = target_gz
            # Apply pinch force only when episode commands contact
            if cmd_fn > 0.05:
                data.ctrl[1] = cmd_fn
                data.ctrl[2] = cmd_fn
            else:
                data.ctrl[1] = -2.0
                data.ctrl[2] = -2.0

            # Read current pad-object contacts
            pad_fn = 0.0
            pad_ft = 0.0
            pad_contacts = 0
            c_force = np.zeros(6, dtype=np.float64)
            for c_idx in range(data.ncon):
                con = data.contact[c_idx]
                g1, g2 = con.geom1, con.geom2
                is_pad = (g1 == obj_geom_id and g2 in (left_pad_id, right_pad_id)) or (
                    g2 == obj_geom_id and g1 in (left_pad_id, right_pad_id)
                )
                if is_pad:
                    mujoco.mj_contactForce(model, data, c_idx, c_force)
                    pad_fn += abs(float(c_force[0]))
                    pad_ft += float(np.hypot(c_force[1], c_force[2]))
                    pad_contacts += 1

            contact_active = pad_contacts > 0 and cmd_fn > 0.05
            fn_avg = 0.5 * pad_fn if pad_contacts >= 2 else pad_fn
            ft_avg = 0.5 * pad_ft if pad_contacts >= 2 else pad_ft

            # Stage 2 contact-gated residual force injection (damped to avoid solver chatter)
            delta_ft = 0.0
            if residual_fn is not None:
                delta_ft = float(
                    residual_fn(
                        i, contact_active, fn_avg, ft_avg, gvz, sim_fn[:i], base_ft_hist[:i]
                    )
                )
            base_ft_hist[i] = ft_avg
            data.qfrc_applied[:] = 0.0
            if contact_active and delta_ft != 0.0:
                # Apply bounded contact-friction correction to object Z DOF
                data.qfrc_applied[obj_dof_adr + 2] = float(np.clip(0.5 * delta_ft, -0.35, 0.35))

            for _ in range(substeps):
                mujoco.mj_step(model, data)

            obj_z = float(data.qpos[obj_qpos_adr + 2])
            grip_z = float(episode.pose[i, 0])
            sim_fn[i] = fn_avg
            sim_ft[i] = max(0.0, ft_avg + (delta_ft if contact_active else 0.0))
            sim_obj_z[i] = obj_z
            sim_grip_z[i] = grip_z
            in_contact[i] = contact_active
            res_applied[i] = delta_ft if contact_active else 0.0

            obj_vz = float(data.qvel[obj_dof_adr + 2])
            # True physical slip: sustained relative lag (> 12 mm) + downward slip velocity
            if (
                contact_active
                and grip_z > 0.075
                and (grip_z - obj_z) > 0.012
                and (gvz - obj_vz) > 0.015
            ):
                slip_pred[i] = 1

        return SimRollout(
            t=episode.t.copy(),
            f_n=sim_fn,
            f_t=sim_ft,
            object_z=sim_obj_z,
            gripper_z=sim_grip_z,
            in_contact=in_contact,
            slip_pred=slip_pred,
            residual_applied=res_applied,
            backend="mujoco",
        )

    def _replay_analytical_fallback(
        self,
        episode: TelemetryEpisode,
        params: ContactParams,
        *,
        residual_fn: ResidualCallback | None = None,
    ) -> SimRollout:
        """Coulomb + MuJoCo solref/solimp contact solver used only when mujoco wheel is absent."""
        n = episode.n_steps
        dt = 1.0 / episode.fps
        mass = episode.mass_kg
        weight_n = mass * 9.81

        sim_fn = np.zeros(n, dtype=np.float64)
        sim_ft = np.zeros(n, dtype=np.float64)
        base_ft_hist = np.zeros(n, dtype=np.float64)
        sim_obj_z = np.zeros(n, dtype=np.float64)
        sim_grip_z = episode.pose[:, 0].copy()
        in_contact = np.zeros(n, dtype=bool)
        slip_pred = np.zeros(n, dtype=np.int64)
        res_applied = np.zeros(n, dtype=np.float64)

        obj_z = float(episode.pose[0, 1])
        v_slip = 0.0
        fn_state = 0.0

        # Map MuJoCo solref_timeconst & solimp_d0 into contact compliance lag & stiffness gain
        tau_contact = max(
            0.003, params.solref_timeconst * (1.2 / max(params.solref_dampratio, 0.2))
        )
        compliance_gain = float(np.clip(params.solimp_d0 / 0.90, 0.80, 1.15))

        for i in range(n):
            gz = float(episode.pose[i, 0])
            gvz = float(episode.pose[i, 3])
            cmd_fn = float(episode.f_n[i])
            contact_active = cmd_fn > 0.05

            if not contact_active:
                fn_state = 0.0
                delta_ft = 0.0
                if residual_fn is not None:
                    # Verify callback returns 0.0 when in_contact=False
                    delta_ft = float(
                        residual_fn(i, False, 0.0, 0.0, gvz, sim_fn[:i], sim_ft[:i])
                    )
                sim_fn[i] = 0.0
                sim_ft[i] = 0.0
                sim_obj_z[i] = obj_z
                in_contact[i] = False
                res_applied[i] = delta_ft
                v_slip = 0.0
                continue

            # Contact-phase normal compliance (MuJoCo solref/solimp approximation)
            fn_state += (cmd_fn * compliance_gain - fn_state) * min(1.0, dt / tau_contact)
            fn_curr = max(0.05, fn_state)

            # Analytical Coulomb friction cone (constant mu = friction_slide; no Stribeck effect!)
            lift_acc = (episode.pose[i, 3] - episode.pose[i - 1, 3]) / dt if i > 0 else 0.0
            f_req = 0.5 * mass * max(0.0, 9.81 + lift_acc)
            f_coulomb_max = params.friction_slide * fn_curr

            if gz <= 0.0605:
                ft_base = 0.08 * weight_n
                base_slipping = False
            elif f_req <= f_coulomb_max and v_slip < 0.003:
                ft_base = f_req
                base_slipping = False
            else:
                ft_base = f_coulomb_max
                base_slipping = True

            # Stage 2 contact-gated residual patch (fed strictly base Stage 1 history)
            delta_ft = 0.0
            if residual_fn is not None:
                delta_ft = float(
                    residual_fn(i, True, fn_curr, ft_base, gvz, sim_fn[:i], base_ft_hist[:i])
                )

            base_ft_hist[i] = ft_base
            ft_total = max(0.0, ft_base + delta_ft)

            # Integrate object vertical kinematics under patched tangential force
            if gz <= 0.0605:
                obj_z = 0.06
                v_slip = 0.0
            else:
                net_down_acc = (weight_n - 2.0 * ft_total) / mass
                if net_down_acc > 0.05 or (base_slipping and v_slip > 0.003):
                    v_slip = float(np.clip(v_slip + max(0.0, net_down_acc) * dt, 0.0, 0.30))
                    obj_z = max(0.06, obj_z + (gvz - v_slip) * dt)
                    if obj_z <= 0.0601:
                        v_slip = 0.0
                else:
                    v_slip = max(0.0, v_slip - 1.5 * dt)
                    obj_z = max(0.06, min(gz, obj_z + (gvz - v_slip) * dt))

            sim_fn[i] = fn_curr
            sim_ft[i] = ft_total
            sim_obj_z[i] = obj_z
            in_contact[i] = True
            res_applied[i] = delta_ft
            if gz > 0.065 and v_slip > 0.008:
                slip_pred[i] = 1

        return SimRollout(
            t=episode.t.copy(),
            f_n=sim_fn,
            f_t=sim_ft,
            object_z=sim_obj_z,
            gripper_z=sim_grip_z,
            in_contact=in_contact,
            slip_pred=slip_pred,
            residual_applied=res_applied,
            backend="analytical_fallback",
        )
