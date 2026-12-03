"""Publication-quality benchmark chart and 30s side-by-side MuJoCo MP4 video renderer."""

from __future__ import annotations

from pathlib import Path

import imageio.v2 as imageio
import matplotlib

matplotlib.use("Agg")

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

from r2s_calib.adapters.base import TelemetryEpisode
from r2s_calib.eval.benchmark import BenchmarkReport
from r2s_calib.physics.mujoco_env import (
    DEFAULT_MUJOCO_PARAMS,
    MUJOCO_AVAILABLE,
    ContactParams,
    SimRollout,
    build_parallel_jaw_mjcf,
)

try:
    import mujoco  # type: ignore[import-not-found]
except ImportError:
    mujoco = None


def render_benchmark_plot(report: BenchmarkReport, output_path: Path | str) -> Path:
    """Render a publication-quality 3-panel comparison chart (`results/benchmark_plot.png`)."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    ep = report.sample_test_episode
    b_ro = report.sample_baseline_rollout
    s1_ro = report.sample_stage1_rollout
    s2_ro = report.sample_stage2_rollout

    fig = plt.figure(figsize=(14, 8.8), dpi=160)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1.0], hspace=0.34, wspace=0.26)

    fig.suptitle(
        "r2s-calib: 2-Stage Contact Physics Calibration (Held-Out Test Benchmark)",
        fontsize=14,
        fontweight="bold",
        y=0.97,
    )

    # Panel A (top-left): Tangential Shear Force F_t(t)
    ax1 = fig.add_subplot(gs[0, 0])
    free_end = float(ep.t[ep.in_contact_mask][0]) if np.any(ep.in_contact_mask) else 0.4
    ax1.axvspan(0.0, free_end, color="#e2e8f0", alpha=0.55, label="Free Space (Gate = 0.0)")
    ax1.plot(ep.t, ep.f_t, color="#0f172a", linewidth=2.0, label="Real Tactile (Ground Truth)")
    ax1.plot(
        b_ro.t, b_ro.f_t, color="#dc2626", linestyle="--", linewidth=1.4, label="Baseline MuJoCo"
    )
    ax1.plot(
        s1_ro.t, s1_ro.f_t, color="#d97706", linestyle="-.", linewidth=1.4, label="Stage 1 (SysID)"
    )
    ax1.plot(
        s2_ro.t,
        s2_ro.f_t,
        color="#16a34a",
        linewidth=1.8,
        label="Stage 1+2 (Contact-Gated Residual)",
    )
    ax1.set_title(f"A. Shear Force Replay — {ep.object_name} ({ep.mass_kg*1000:.0f}g)", loc="left")
    ax1.set_xlabel("Time (s)")
    ax1.set_ylabel("Tangential Shear Force F_t (N)")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(loc="upper right", fontsize=8, framealpha=0.92)

    # Panel B (top-right): Object Vertical Lift / Slip Trajectory
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.plot(
        ep.t,
        ep.pose[:, 0] * 1000.0,
        color="#64748b",
        linestyle=":",
        linewidth=1.4,
        label="Gripper Command Z",
    )
    ax2.plot(
        ep.t, ep.pose[:, 1] * 1000.0, color="#0f172a", linewidth=2.1, label="Real Object Z (GT)"
    )
    ax2.plot(
        b_ro.t,
        b_ro.object_z * 1000.0,
        color="#dc2626",
        linestyle="--",
        linewidth=1.5,
        label="Baseline MuJoCo (Slips Early)",
    )
    ax2.plot(
        s1_ro.t,
        s1_ro.object_z * 1000.0,
        color="#d97706",
        linestyle="-.",
        linewidth=1.5,
        label="Stage 1 (Friction SysID)",
    )
    ax2.plot(
        s2_ro.t,
        s2_ro.object_z * 1000.0,
        color="#16a34a",
        linewidth=1.9,
        label="Stage 1+2 (Calibrated)",
    )
    ax2.set_title("B. Object Lift & Slip Trajectory (Held-Out Test)", loc="left")
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Vertical Height Z (mm)")
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(loc="upper left", fontsize=8, framealpha=0.92)

    # Panel C (bottom, full width): Aggregated Held-Out Error Reduction
    ax3 = fig.add_subplot(gs[1, :])
    labels = ["Shear Force RMSE (N)", "Object Slip RMSE (mm)", "Slip-Onset Error (ms)"]
    base_vals = [
        report.baseline.ft_rmse_n,
        report.baseline.object_z_rmse_mm,
        report.baseline.slip_onset_error_ms,
    ]
    s1_vals = [
        report.stage1.ft_rmse_n,
        report.stage1.object_z_rmse_mm,
        report.stage1.slip_onset_error_ms,
    ]
    s2_vals = [
        report.stage1_stage2.ft_rmse_n,
        report.stage1_stage2.object_z_rmse_mm,
        report.stage1_stage2.slip_onset_error_ms,
    ]

    # Normalize bars per metric so all 3 units sit cleanly side by side, with exact raw annotations
    scales = [max(v, 1e-6) for v in base_vals]
    x = np.arange(len(labels))
    width = 0.24

    b_norm = [v / s * 100.0 for v, s in zip(base_vals, scales, strict=True)]
    s1_norm = [v / s * 100.0 for v, s in zip(s1_vals, scales, strict=True)]
    s2_norm = [v / s * 100.0 for v, s in zip(s2_vals, scales, strict=True)]

    r1 = ax3.bar(x - width, b_norm, width, color="#dc2626", alpha=0.85, label="Baseline MuJoCo")
    r2 = ax3.bar(x, s1_norm, width, color="#d97706", alpha=0.88, label="Stage 1 (SysID)")
    r3 = ax3.bar(
        x + width,
        s2_norm,
        width,
        color="#16a34a",
        alpha=0.90,
        label="Stage 1+2 (Contact-Gated Residual)",
    )

    formats = ["{:.3f} N", "{:.1f} mm", "{:.0f} ms"]
    for rects, raw_vals in ((r1, base_vals), (r2, s1_vals), (r3, s2_vals)):
        for rect, raw_v, fmt in zip(rects, raw_vals, formats, strict=True):
            h = rect.get_height()
            ax3.text(
                rect.get_x() + rect.get_width() / 2.0,
                h + 2.5,
                fmt.format(raw_v),
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
            )

    ax3.set_xticks(x)
    ax3.set_xticklabels(labels, fontsize=10)
    ax3.set_ylabel("Error (% of Baseline)")
    ax3.set_ylim(0, 122)
    ax3.set_title(
        f"C. Held-Out Test Error Summary ({report.num_test_episodes} unseen episodes | "
        f"Free-Space Max Residual = {report.stage1_stage2.free_space_max_residual_n:.4f} N)",
        loc="left",
    )
    ax3.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax3.legend(loc="upper right", fontsize=8.5, ncol=3, framealpha=0.92)

    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def _draw_gripper_scene(
    ax: plt.Axes,
    *,
    title: str,
    title_color: str,
    grip_z: float,
    obj_z: float,
    gt_obj_z: float,
    in_contact: bool,
    slipping: bool,
    f_t: float,
    gt_f_t: float,
    res_n: float,
) -> None:
    ax.clear()
    ax.set_xlim(-0.12, 0.12)
    ax.set_ylim(0.0, 0.26)
    ax.set_aspect("equal")
    ax.set_facecolor("#0f172a")

    # Table surface
    ax.add_patch(patches.Rectangle((-0.12, 0.0), 0.24, 0.012, facecolor="#334155"))

    # Ghost outline of Ground-Truth real object height
    ax.add_patch(
        patches.Rectangle(
            (-0.025, gt_obj_z - 0.048),
            0.050,
            0.096,
            fill=False,
            edgecolor="#38bdf8",
            linestyle="--",
            linewidth=1.6,
        )
    )

    # Simulated Object
    obj_color = "#ef4444" if slipping else "#f97316"
    ax.add_patch(
        patches.Rectangle(
            (-0.025, obj_z - 0.048),
            0.050,
            0.096,
            facecolor=obj_color,
            edgecolor="#f8fafc",
            linewidth=1.2,
            alpha=0.90,
        )
    )

    # Parallel-jaw gripper carriage & pads
    jaw_offset = 0.025 if in_contact else 0.040
    ax.add_patch(
        patches.Rectangle(
            (-0.058, grip_z + 0.050),
            0.116,
            0.016,
            facecolor="#94a3b8",
            edgecolor="#e2e8f0",
            linewidth=1.0,
        )
    )
    pad_color = "#22c55e" if in_contact else "#3b82f6"
    # Left & right fingers + pads
    ax.add_patch(
        patches.Rectangle((-jaw_offset - 0.012, grip_z - 0.020), 0.012, 0.072, facecolor=pad_color)
    )
    ax.add_patch(
        patches.Rectangle((jaw_offset, grip_z - 0.020), 0.012, 0.072, facecolor=pad_color)
    )

    status = "SLIPPING" if slipping else ("IN CONTACT" if in_contact else "FREE SPACE (GATE=0)")
    status_bg = "#991b1b" if slipping else ("#166534" if in_contact else "#1e293b")
    ax.text(
        0.0,
        0.242,
        status,
        color="white",
        ha="center",
        va="top",
        fontsize=9,
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.25", "facecolor": status_bg, "edgecolor": "none"},
    )
    ax.text(
        -0.112,
        0.020,
        f"F_t: {f_t:.2f} N (GT {gt_f_t:.2f} N)\n"
        f"Residual: {res_n:+.3f} N\n"
        f"Err Z: {(obj_z - gt_obj_z) * 1000:+.1f} mm",
        color="#e2e8f0",
        fontsize=7.8,
        va="bottom",
        family="monospace",
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#1e293b", "alpha": 0.85},
    )
    ax.set_title(title, color=title_color, fontsize=11, fontweight="bold", pad=6)
    ax.set_xticks([])
    ax.set_yticks([])


def _render_mujoco_3d_frame(
    renderer: object,
    model: object,
    data: object,
    *,
    grip_z: float,
    obj_z: float,
    in_contact: bool,
) -> np.ndarray:
    """Set exact kinematic poses in MuJoCo MjData and render a 3D studio RGB frame."""
    assert mujoco is not None
    # qpos layout: [obj_x, obj_y, obj_z, qw, qx, qy, qz, lift_z, left_jaw, right_jaw]
    data.qpos[:] = 0.0
    data.qpos[2] = obj_z
    data.qpos[3] = 1.0
    data.qpos[7] = grip_z - 0.06
    jaw_slide = 0.012 if in_contact else -0.008
    data.qpos[8] = jaw_slide
    data.qpos[9] = jaw_slide
    mujoco.mj_forward(model, data)
    renderer.update_scene(data, camera="demo_cam")
    return np.asarray(renderer.render(), dtype=np.uint8)


def _draw_3d_viewport(
    ax: plt.Axes,
    rgb: np.ndarray,
    *,
    title: str,
    title_color: str,
    obj_z: float,
    gt_obj_z: float,
    in_contact: bool,
    slipping: bool,
    f_t: float,
    gt_f_t: float,
    res_n: float,
) -> None:
    ax.clear()
    ax.imshow(rgb)
    status = "SLIPPING" if slipping else ("IN CONTACT" if in_contact else "FREE SPACE (GATE=0)")
    status_bg = "#991b1b" if slipping else ("#166534" if in_contact else "#1e293b")
    ax.text(
        0.5,
        0.96,
        status,
        transform=ax.transAxes,
        color="white",
        ha="center",
        va="top",
        fontsize=9,
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.25", "facecolor": status_bg, "edgecolor": "none"},
    )
    ax.text(
        0.03,
        0.05,
        f"F_t: {f_t:.2f} N (GT {gt_f_t:.2f} N)\n"
        f"Residual: {res_n:+.3f} N\n"
        f"Obj Z: {obj_z * 1000:.0f} mm (GT {gt_obj_z * 1000:.0f} mm)",
        transform=ax.transAxes,
        color="#f8fafc",
        fontsize=7.8,
        va="bottom",
        family="monospace",
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#0f172a", "alpha": 0.82},
    )
    ax.set_title(title, color=title_color, fontsize=10.5, fontweight="bold", pad=6)
    ax.set_xticks([])
    ax.set_yticks([])


def render_side_by_side_video(
    episode: TelemetryEpisode,
    baseline_rollout: SimRollout,
    calibrated_rollout: SimRollout,
    output_path: Path | str,
    *,
    duration_s: float = 30.0,
    fps: int = 24,
    calibrated_params: ContactParams | None = None,
    snapshot_path: Path | str | None = None,
) -> Path:
    """Render a 30-second side-by-side MP4 (native 3D MuJoCo when installed) + optional 3D PNG."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    total_frames = max(24, round(duration_s * fps))
    ep_indices = np.linspace(0, episode.n_steps - 1, total_frames).astype(int)

    # Pick the frame with maximum vertical separation between Calibrated and Baseline for snapshot
    z_gap = np.abs(calibrated_rollout.object_z - baseline_rollout.object_z)
    snap_ep_idx = int(np.argmax(z_gap))
    snap_frame_idx = int(np.argmin(np.abs(ep_indices - snap_ep_idx)))

    use_3d = MUJOCO_AVAILABLE and mujoco is not None
    m_base = d_base = r_base = None
    m_cal = d_cal = r_cal = None
    if use_3d:
        assert mujoco is not None
        m_base = mujoco.MjModel.from_xml_string(
            build_parallel_jaw_mjcf(episode.mass_kg, DEFAULT_MUJOCO_PARAMS)
        )
        d_base = mujoco.MjData(m_base)
        r_base = mujoco.Renderer(m_base, height=360, width=480)

        cal_p = calibrated_params or DEFAULT_MUJOCO_PARAMS
        m_cal = mujoco.MjModel.from_xml_string(build_parallel_jaw_mjcf(episode.mass_kg, cal_p))
        d_cal = mujoco.MjData(m_cal)
        r_cal = mujoco.Renderer(m_cal, height=360, width=480)

    fig = plt.figure(figsize=(10.67, 6.0), dpi=90, facecolor="#020617")
    gs = fig.add_gridspec(2, 2, height_ratios=[2.2, 1.0], hspace=0.22, wspace=0.10)
    ax_left = fig.add_subplot(gs[0, 0])
    ax_right = fig.add_subplot(gs[0, 1])
    ax_trace = fig.add_subplot(gs[1, :])

    backend_tag = "Native 3D MuJoCo" if use_3d else "2D Analytical Replay"
    fig.suptitle(
        f"r2s-calib 3D Side-by-Side ({backend_tag}) — Real ARQ-CRISP {episode.object_name} "
        f"({episode.mass_kg * 1000:.0f}g)",
        color="#f8fafc",
        fontsize=11,
        fontweight="bold",
        y=0.97,
    )

    writer = imageio.get_writer(str(out), fps=fps, codec="libx264", quality=7)
    try:
        for f_idx, idx in enumerate(ep_indices):
            ti = float(episode.t[idx])
            gt_z = float(episode.pose[idx, 1])
            gt_ft = float(episode.f_t[idx])

            if use_3d:
                rgb_left = _render_mujoco_3d_frame(
                    r_base,
                    m_base,
                    d_base,
                    grip_z=float(baseline_rollout.gripper_z[idx]),
                    obj_z=float(baseline_rollout.object_z[idx]),
                    in_contact=bool(baseline_rollout.in_contact[idx]),
                )
                rgb_right = _render_mujoco_3d_frame(
                    r_cal,
                    m_cal,
                    d_cal,
                    grip_z=float(calibrated_rollout.gripper_z[idx]),
                    obj_z=float(calibrated_rollout.object_z[idx]),
                    in_contact=bool(calibrated_rollout.in_contact[idx]),
                )
                _draw_3d_viewport(
                    ax_left,
                    rgb_left,
                    title="LEFT: Baseline MuJoCo (Slips / Fails to Lift)",
                    title_color="#f87171",
                    obj_z=float(baseline_rollout.object_z[idx]),
                    gt_obj_z=gt_z,
                    in_contact=bool(baseline_rollout.in_contact[idx]),
                    slipping=bool(baseline_rollout.slip_pred[idx] > 0),
                    f_t=float(baseline_rollout.f_t[idx]),
                    gt_f_t=gt_ft,
                    res_n=0.0,
                )
                _draw_3d_viewport(
                    ax_right,
                    rgb_right,
                    title="RIGHT: Calibrated MuJoCo (Stage 1 + Contact-Gated Stage 2)",
                    title_color="#4ade80",
                    obj_z=float(calibrated_rollout.object_z[idx]),
                    gt_obj_z=gt_z,
                    in_contact=bool(calibrated_rollout.in_contact[idx]),
                    slipping=bool(calibrated_rollout.slip_pred[idx] > 0),
                    f_t=float(calibrated_rollout.f_t[idx]),
                    gt_f_t=gt_ft,
                    res_n=float(calibrated_rollout.residual_applied[idx]),
                )
            else:
                _draw_gripper_scene(
                    ax_left,
                    title="LEFT: Baseline MuJoCo (Uncalibrated)",
                    title_color="#f87171",
                    grip_z=float(baseline_rollout.gripper_z[idx]),
                    obj_z=float(baseline_rollout.object_z[idx]),
                    gt_obj_z=gt_z,
                    in_contact=bool(baseline_rollout.in_contact[idx]),
                    slipping=bool(baseline_rollout.slip_pred[idx] > 0),
                    f_t=float(baseline_rollout.f_t[idx]),
                    gt_f_t=gt_ft,
                    res_n=0.0,
                )
                _draw_gripper_scene(
                    ax_right,
                    title="RIGHT: Calibrated (Stage 1 + Contact-Gated Stage 2)",
                    title_color="#4ade80",
                    grip_z=float(calibrated_rollout.gripper_z[idx]),
                    obj_z=float(calibrated_rollout.object_z[idx]),
                    gt_obj_z=gt_z,
                    in_contact=bool(calibrated_rollout.in_contact[idx]),
                    slipping=bool(calibrated_rollout.slip_pred[idx] > 0),
                    f_t=float(calibrated_rollout.f_t[idx]),
                    gt_f_t=gt_ft,
                    res_n=float(calibrated_rollout.residual_applied[idx]),
                )

            # Bottom synchronized live shear-force strip chart
            ax_trace.clear()
            ax_trace.set_facecolor("#0f172a")
            ax_trace.plot(
                episode.t[: idx + 1],
                episode.f_t[: idx + 1],
                color="#38bdf8",
                linewidth=2.0,
                label="Real uSkin Tactile F_t",
            )
            ax_trace.plot(
                baseline_rollout.t[: idx + 1],
                baseline_rollout.f_t[: idx + 1],
                color="#f87171",
                linestyle="--",
                linewidth=1.4,
                label="Baseline MuJoCo",
            )
            ax_trace.plot(
                calibrated_rollout.t[: idx + 1],
                calibrated_rollout.f_t[: idx + 1],
                color="#4ade80",
                linewidth=1.8,
                label="Calibrated (Stage 1+2)",
            )
            ax_trace.axvline(ti, color="#facc15", linewidth=1.0, alpha=0.8)
            ax_trace.set_xlim(0.0, float(episode.t[-1]))
            ax_trace.set_ylim(-0.05, max(float(np.max(episode.f_t)) * 1.25, 0.8))
            ax_trace.set_xlabel(
                f"Episode Time (s)   [t = {ti:.2f}s | Frame {f_idx + 1}/{total_frames}]",
                color="#cbd5e1",
                fontsize=9,
            )
            ax_trace.set_ylabel("Shear F_t (N)", color="#cbd5e1", fontsize=9)
            ax_trace.tick_params(colors="#94a3b8", labelsize=8)
            ax_trace.grid(True, linestyle="--", alpha=0.2, color="#64748b")
            ax_trace.legend(
                loc="upper left",
                fontsize=8,
                ncol=3,
                facecolor="#1e293b",
                edgecolor="#334155",
                labelcolor="#f8fafc",
            )

            fig.canvas.draw()
            buf = np.asarray(fig.canvas.buffer_rgba())
            rgb_frame = buf[:, :, :3].copy()
            writer.append_data(rgb_frame)

            if snapshot_path is not None and f_idx == snap_frame_idx:
                snap = Path(snapshot_path)
                snap.parent.mkdir(parents=True, exist_ok=True)
                imageio.imwrite(str(snap), rgb_frame)
    finally:
        writer.close()
        if r_base is not None:
            r_base.close()
        if r_cal is not None:
            r_cal.close()
        plt.close(fig)

    return out
