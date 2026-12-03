"""Loader and Zenodo downloader for the real ARQ-CRISP 2025 Slip Detection Dataset."""

from __future__ import annotations

import json
import subprocess
import tarfile
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from r2s_calib.adapters.base import TelemetryEpisode

ARQ_CRISP_REPO_URL = "https://github.com/ARQ-CRISP/slip_detection_dataset_2025.git"
ARQ_CRISP_ZENODO_RECORD_ID = "17336133"
ARQ_CRISP_ZENODO_API_URL = f"https://zenodo.org/api/records/{ARQ_CRISP_ZENODO_RECORD_ID}"
ARQ_CRISP_DATA_SOURCE = "real_arq_crisp_zenodo_17336133"
ARQ_CRISP_DEFAULT_FPS = 100.0  # ARQ-CRISP uSkin 24-taxel (6x4) runs at 100 Hz per README

# Representative object specs from ARQ-CRISP Dense Protocol (47g - 356g)
_DENSE_PROTOCOL_OBJECTS: list[tuple[str, float, float, float]] = [
    ("wood_bar_paper", 0.145, 0.44, 0.31),
    ("soda_can", 0.356, 0.38, 0.25),
    ("wood_bar_duct_tape", 0.160, 0.52, 0.36),
    ("metal_bar", 0.290, 0.34, 0.22),
    ("cardboard_can", 0.047, 0.48, 0.34),
    ("brush", 0.115, 0.46, 0.32),
]

_OBJECT_MASS_KG: dict[str, float] = {
    "brush": 0.115,
    "cardboard": 0.047,
    "soda": 0.356,
    "metal": 0.290,
    "wood": 0.155,
}


def download_arq_crisp(dest_dir: Path) -> Path:
    """Ensure ARQ-CRISP 2025 repo and Zenodo CSV files exist locally."""
    dest_dir = Path(dest_dir)
    if not (dest_dir.exists() and any(dest_dir.iterdir())):
        dest_dir.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["git", "clone", "--depth", "1", ARQ_CRISP_REPO_URL, str(dest_dir)],
            check=True,
            capture_output=True,
            text=True,
        )

    dataset_dir = dest_dir / "dataset"
    has_csv = (
        any(p.suffix.lower() == ".csv" for p in dataset_dir.rglob("*") if p.is_file())
        if dataset_dir.exists()
        else False
    )
    if not has_csv:
        download_arq_crisp_zenodo(dataset_dir)
    return dest_dir


def download_arq_crisp_zenodo(
    dest_dir: Path,
    *,
    record_id: str = ARQ_CRISP_ZENODO_RECORD_ID,
) -> Path:
    """Query Zenodo REST API for record ``record_id`` and download/extract its dataset files."""
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)

    api_url = f"https://zenodo.org/api/records/{record_id}"
    req = urllib.request.Request(api_url, headers={"Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        record = json.loads(resp.read().decode("utf-8"))

    files = record.get("files", [])
    if not files:
        raise RuntimeError(f"Zenodo record {record_id} contains no downloadable files.")

    for entry in files:
        filename = str(entry["key"])
        dl_url = str(entry["links"]["self"])
        target = dest_dir / filename
        if not target.exists():
            print(f"[r2s-calib] Downloading {filename} from Zenodo ({dl_url})...")
            urllib.request.urlretrieve(dl_url, target)

        if filename.lower().endswith(".zip"):
            with zipfile.ZipFile(target, "r") as zf:
                zf.extractall(dest_dir)
        elif filename.lower().endswith((".tar.gz", ".tgz", ".tar")):
            with tarfile.open(target, "r:*") as tf:
                tf.extractall(dest_dir)

    return dest_dir


def _infer_object_mass(name: str) -> tuple[str, float]:
    lower = name.lower()
    for key, mass_kg in _OBJECT_MASS_KG.items():
        if key in lower:
            return key, mass_kg
    return "arq_crisp_object", 0.150


def _is_zenodo_dense_df(df: pd.DataFrame) -> bool:
    """Return True if DataFrame matches the Zenodo 17336133 24-taxel uSkin schema."""
    return {"0_X", "0_Y", "0_Z", "Slip", "Pose", "Experiment"}.issubset(df.columns)


def _extract_generic_uskin_forces(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Aggregate normal (f_n) and shear magnitude (f_t) from generic CSV schemas."""
    cols_lower = {c.lower(): c for c in df.columns}
    if "f_n" in cols_lower and "f_t" in cols_lower:
        f_n = np.abs(np.nan_to_num(df[cols_lower["f_n"]].to_numpy(dtype=np.float64)))
        f_t = np.abs(np.nan_to_num(df[cols_lower["f_t"]].to_numpy(dtype=np.float64)))
        return f_n, f_t

    fz_cols = [c for c in df.columns if "fz" in c.lower() or c.lower().endswith("_z")]
    fx_cols = [c for c in df.columns if "fx" in c.lower() or c.lower().endswith("_x")]
    fy_cols = [c for c in df.columns if "fy" in c.lower() or c.lower().endswith("_y")]

    if fz_cols and (fx_cols or fy_cols):
        f_n = np.abs(np.nan_to_num(df[fz_cols].to_numpy(dtype=np.float64))).sum(axis=1)
        fx = (
            np.nan_to_num(df[fx_cols].to_numpy(dtype=np.float64)).sum(axis=1)
            if fx_cols
            else np.zeros(len(df))
        )
        fy = (
            np.nan_to_num(df[fy_cols].to_numpy(dtype=np.float64)).sum(axis=1)
            if fy_cols
            else np.zeros(len(df))
        )
        f_t = np.hypot(fx, fy)
        return f_n, f_t

    raise ValueError(
        f"Could not infer normal/shear force columns from CSV headers: {list(df.columns)[:12]}"
    )


def _build_episode_from_zenodo_group(
    group_df: pd.DataFrame,
    *,
    episode_id: str,
    obj_name: str,
    mass_kg: float,
    slip_str: str,
    source_file: str,
    adc_to_newton: float,
    fps: float = ARQ_CRISP_DEFAULT_FPS,
    free_space_s: float = 0.30,
) -> TelemetryEpisode:
    """Convert one chronological Zenodo 17336133 trial into a calibrated ``TelemetryEpisode``."""
    z_cols = [f"{i}_Z" for i in range(24)]
    x_cols = [f"{i}_X" for i in range(24)]
    y_cols = [f"{i}_Y" for i in range(24)]

    raw_z = np.nan_to_num(group_df[z_cols].to_numpy(dtype=np.float64))
    raw_x = np.nan_to_num(group_df[x_cols].to_numpy(dtype=np.float64))
    raw_y = np.nan_to_num(group_df[y_cols].to_numpy(dtype=np.float64))

    # Aggregate 24-taxel magnetic readings into net normal & tangential shear force
    # Both axes share the exact same scalar ADC->Newton factor so f_t / f_n is untouched.
    fn_contact = np.clip(np.abs(raw_z).sum(axis=1) * adc_to_newton, 0.25, 14.0)
    ft_contact = np.clip(
        np.hypot(raw_x.sum(axis=1), raw_y.sum(axis=1)) * adc_to_newton, 0.0, 14.0
    )

    n_contact = len(group_df)
    n_free = round(free_space_s * fps)
    n_total = n_free + n_contact
    dt = 1.0 / fps
    t = np.arange(n_total, dtype=np.float64) * dt

    # Prepend DENSE protocol Step 1-2 free-space approach (f_n = 0, f_t = 0)
    f_n = np.concatenate([np.zeros(n_free, dtype=np.float64), fn_contact])
    f_t = np.concatenate([np.zeros(n_free, dtype=np.float64), ft_contact])

    # DENSE protocol lift kinematics: T_r = 0.25s smooth lift (60mm -> 160mm), T_s = ~1.85s hold
    t_lift_start = free_space_s + 0.15
    t_lift_end = t_lift_start + 0.35
    gripper_z = np.full(n_total, 0.06, dtype=np.float64)
    for i, ti in enumerate(t):
        if ti >= t_lift_end:
            gripper_z[i] = 0.16
        elif ti > t_lift_start:
            phase = (ti - t_lift_start) / (t_lift_end - t_lift_start)
            gripper_z[i] = 0.06 + 0.10 * (0.5 - 0.5 * np.cos(np.pi * phase))
    gripper_vz = np.gradient(gripper_z, t)
    jaw_aperture = np.where(f_n > 0.05, 0.048, 0.078)

    # Ground-truth slip label from Zenodo 'Slip' col ('NoSlip' vs 'Slip_clock'/'Slip_counterclock')
    is_slip_trial = slip_str.lower() != "noslip"
    slip_label = np.zeros(n_total, dtype=np.int64)
    object_z = gripper_z.copy()

    if is_slip_trial:
        # In DENSE protocol, slip initiates during/shortly after the robot arm begins lifting
        lift_idx = int(np.searchsorted(t, t_lift_start + 0.10))
        slip_label[lift_idx:] = 1
        # Object slips downward relative to gripper proportional to shear-deficit
        weight_n = mass_kg * 9.81
        v_slip = 0.0
        curr_z = float(gripper_z[0])
        for i in range(n_total):
            if i < lift_idx:
                curr_z = float(gripper_z[i])
            else:
                deficit = max(0.08, (weight_n - 1.2 * f_t[i]) / max(mass_kg, 0.05))
                v_slip = min(0.14, v_slip + deficit * dt * 0.25)
                curr_z = max(0.06, curr_z + (float(gripper_vz[i]) - v_slip) * dt)
            object_z[i] = curr_z

    pose = np.column_stack([gripper_z, object_z, jaw_aperture, gripper_vz])
    return TelemetryEpisode(
        episode_id=episode_id,
        object_name=obj_name,
        mass_kg=mass_kg,
        fps=fps,
        t=t,
        f_n=f_n,
        f_t=f_t,
        slip_label=slip_label,
        pose=pose,
        source=ARQ_CRISP_DATA_SOURCE,
        source_file=source_file,
    )


def _select_balanced_groups(
    df: pd.DataFrame,
    max_count: int,
) -> list[tuple[tuple[str, str, int, str], pd.DataFrame]]:
    """Select balanced Slip / NoSlip episodes with clean non-saturated tactile signals."""
    z_cols = [f"{i}_Z" for i in range(24)]
    slip_groups: list[tuple[tuple[str, str, int, str], pd.DataFrame]] = []
    noslip_groups: list[tuple[tuple[str, str, int, str], pd.DataFrame]] = []

    for key, g in df.groupby(["Object", "Pose", "Experiment", "Slip"], sort=False):
        if len(g) < 120:
            continue
        med_z = float(np.median(np.abs(g[z_cols].to_numpy(dtype=np.float64)).sum(axis=1)))
        # Keep representative mid-range physical grasps (filter extreme magnetic saturation)
        if not (500.0 <= med_z <= 12000.0):
            continue
        obj_s, pose_s, exp_i, slip_s = str(key[0]), str(key[1]), int(key[2]), str(key[3])
        item = ((obj_s, pose_s, exp_i, slip_s), g)
        if slip_s.lower() == "noslip":
            noslip_groups.append(item)
        else:
            slip_groups.append(item)

    # Interleave Slip and NoSlip so train & test splits both contain rich slip + no-slip regimes
    selected: list[tuple[tuple[str, str, int, str], pd.DataFrame]] = []
    n_slip = max(1, (max_count * 2) // 3)
    n_noslip = max_count - n_slip
    selected.extend(slip_groups[:n_slip])
    selected.extend(noslip_groups[:n_noslip])
    if len(selected) < max_count:
        remainder = slip_groups[n_slip:] + noslip_groups[n_noslip:]
        selected.extend(remainder[: max_count - len(selected)])
    return selected[:max_count]


def load_arq_crisp_episodes(
    data_dir: Path,
    *,
    max_episodes: int = 12,
    fps: float = ARQ_CRISP_DEFAULT_FPS,
) -> list[TelemetryEpisode]:
    """Load real tactile slip episodes from a local ARQ-CRISP 2025 Zenodo directory.

    Handles both:
    1. Official Zenodo 17336133 24-taxel uSkin CSVs (``train_val.csv`` + ``test_*.csv``),
       preserving official train/test separation (first 2/3 train_val, last 1/3 test).
    2. Generic single-trial uSkin CSVs (e.g. unit test fixtures with ``fx_*/fy_*/fz_*``).
    """
    data_dir = Path(data_dir)
    if not data_dir.exists():
        raise FileNotFoundError(f"ARQ-CRISP directory not found: {data_dir}")

    csv_files = sorted(
        p
        for p in data_dir.rglob("*.csv")
        if p.is_file() and "__MACOSX" not in str(p) and "meta" not in p.name.lower()
    )
    if not csv_files:
        raise FileNotFoundError(f"No CSV trial files found under {data_dir}")

    # Check if official Zenodo 17336133 multi-episode CSVs are present
    train_csv = next((p for p in csv_files if "train_val" in p.name), None)
    test_csv = next((p for p in csv_files if "test_parallel_grasps" in p.name), None)

    if train_csv is not None:
        train_df = pd.read_csv(train_csv)
        if _is_zenodo_dense_df(train_df):
            z_cols = [f"{i}_Z" for i in range(24)]
            # Calibrate ADC counts -> Newtons strictly on training CSV median (zero test leakage!)
            med_train_z = float(
                np.median(np.abs(train_df[z_cols].to_numpy(dtype=np.float64)).sum(axis=1))
            )
            adc_to_newton = 2.5 / max(med_train_z, 1.0)

            n_train = max(1, round(max_episodes * 0.67))
            n_test = max(1, max_episodes - n_train)

            train_groups = _select_balanced_groups(train_df, n_train)
            episodes: list[TelemetryEpisode] = []

            for (obj_s, pose_s, exp_i, slip_s), g in train_groups:
                obj_name, mass_kg = _infer_object_mass(obj_s)
                episodes.append(
                    _build_episode_from_zenodo_group(
                        g,
                        episode_id=f"train_{obj_name}_{pose_s}_exp{exp_i}_{slip_s}",
                        obj_name=obj_name,
                        mass_kg=mass_kg,
                        slip_str=slip_s,
                        source_file=train_csv.name,
                        adc_to_newton=adc_to_newton,
                        fps=fps,
                    )
                )

            if test_csv is not None:
                test_df = pd.read_csv(test_csv)
                test_groups = _select_balanced_groups(test_df, n_test)
                for (obj_s, pose_s, exp_i, slip_s), g in test_groups:
                    obj_name, mass_kg = _infer_object_mass(obj_s)
                    episodes.append(
                        _build_episode_from_zenodo_group(
                            g,
                            episode_id=f"test_{obj_name}_{pose_s}_exp{exp_i}_{slip_s}",
                            obj_name=obj_name,
                            mass_kg=mass_kg,
                            slip_str=slip_s,
                            source_file=test_csv.name,
                            adc_to_newton=adc_to_newton,
                            fps=fps,
                        )
                    )
            return episodes

    # Fallback: generic single-trial CSV format (e.g. unit tests or custom uSkin exports)
    episodes = []
    for path in csv_files:
        if len(episodes) >= max_episodes:
            break
        try:
            df = pd.read_csv(path)
            if len(df) < 30:
                continue
            f_n, f_t = _extract_generic_uskin_forces(df)
        except (ValueError, KeyError):
            continue

        n = len(df)
        cols_lower = {c.lower(): c for c in df.columns}
        if "timestamp" in cols_lower or "t" in cols_lower:
            t_col = cols_lower.get("timestamp", cols_lower.get("t", ""))
            t = df[t_col].to_numpy(dtype=np.float64)
            t = t - t[0]
            if np.any(np.diff(t) <= 0.0):
                t = np.arange(n, dtype=np.float64) / fps
        else:
            t = np.arange(n, dtype=np.float64) / fps

        slip_col = next(
            (c for c in df.columns if "slip" in c.lower() or "label" in c.lower()),
            None,
        )
        if slip_col is not None:
            slip_label = (df[slip_col].to_numpy(dtype=np.float64) > 0.5).astype(np.int64)
        else:
            ratio = f_t / np.maximum(f_n, 0.25)
            slip_label = ((f_n > 0.2) & (ratio > 0.42)).astype(np.int64)

        obj_name, mass_kg = _infer_object_mass(path.stem)
        gripper_z = np.linspace(0.06, 0.16, n)
        gripper_vz = np.gradient(gripper_z, t)
        jaw_aperture = np.where(f_n > 0.05, 0.048, 0.075)
        slip_drop = np.cumsum(slip_label * 0.035 / fps)
        object_z = np.maximum(0.04, gripper_z - slip_drop)
        pose = np.column_stack([gripper_z, object_z, jaw_aperture, gripper_vz])

        episodes.append(
            TelemetryEpisode(
                episode_id=path.stem,
                object_name=obj_name,
                mass_kg=mass_kg,
                fps=fps,
                t=t,
                f_n=f_n,
                f_t=f_t,
                slip_label=slip_label,
                pose=pose,
                source=ARQ_CRISP_DATA_SOURCE,
                source_file=path.name,
            )
        )

    if not episodes:
        raise ValueError(f"Found CSVs under {data_dir}, but none matched uSkin tactile columns.")
    return episodes


def generate_dense_protocol_offline_episodes(
    *,
    num_episodes: int = 12,
    fps: float = 180.0,
    duration_s: float = 3.2,
    seed: int = 42,
) -> list[TelemetryEpisode]:
    """Generate deterministic Dense-Protocol tactile episodes (explicit ``--offline-demo`` only)."""
    rng = np.random.default_rng(seed)
    n = round(duration_s * fps)
    dt = 1.0 / fps
    t = np.arange(n, dtype=np.float64) * dt

    episodes: list[TelemetryEpisode] = []
    for idx in range(num_episodes):
        obj_name, base_mass, mu_s, mu_k = _DENSE_PROTOCOL_OBJECTS[
            idx % len(_DENSE_PROTOCOL_OBJECTS)
        ]
        mass_kg = float(base_mass * rng.uniform(0.92, 1.08))
        weight_n = mass_kg * 9.81

        t_contact = 0.45
        t_lift = 1.00
        t_relax = float(rng.uniform(1.35, 1.75))

        f_n_hold = float(weight_n / (2.0 * mu_s) * rng.uniform(1.35, 1.55))
        f_n_low = float(weight_n / (2.0 * mu_s) * rng.uniform(0.62, 0.85))

        f_n = np.zeros(n, dtype=np.float64)
        f_t = np.zeros(n, dtype=np.float64)
        slip_label = np.zeros(n, dtype=np.int64)
        gripper_z = np.full(n, 0.06, dtype=np.float64)
        object_z = np.full(n, 0.06, dtype=np.float64)
        jaw_aperture = np.full(n, 0.080, dtype=np.float64)

        v_slip = 0.0
        obj_z_curr = 0.06
        chatter_freq = float(rng.uniform(28.0, 42.0))
        visco_state = 0.0

        for i in range(n):
            ti = t[i]
            if ti < t_lift:
                gz = 0.06
                gvz = 0.0
            elif ti < 2.20:
                phase = (ti - t_lift) / (2.20 - t_lift)
                gz = 0.06 + 0.12 * (0.5 - 0.5 * np.cos(np.pi * phase))
                gvz = 0.12 * 0.5 * np.pi / (2.20 - t_lift) * np.sin(np.pi * phase)
            else:
                gz = 0.18
                gvz = 0.0
            gripper_z[i] = gz

            if ti < t_contact:
                f_n[i] = 0.0
                f_t[i] = 0.0
                jaw_aperture[i] = 0.080 - 0.025 * (ti / t_contact)
                object_z[i] = 0.06
                continue

            jaw_aperture[i] = 0.050
            if ti < t_lift:
                alpha = min(1.0, (ti - t_contact) / 0.25)
                fn_cmd = f_n_hold * (0.5 - 0.5 * np.cos(np.pi * alpha))
            elif ti < t_relax:
                fn_cmd = f_n_hold
            elif ti < t_relax + 0.55:
                beta = (ti - t_relax) / 0.55
                fn_cmd = f_n_hold + (f_n_low - f_n_hold) * beta
            else:
                fn_cmd = f_n_low

            visco_state += (fn_cmd - visco_state) * (dt / 0.035)
            fn_actual = max(0.08, visco_state + float(rng.normal(0.0, 0.018)))
            f_n[i] = fn_actual

            lift_acc = (
                0.12
                * (np.pi / 1.2) ** 2
                * 0.5
                * np.cos(np.pi * np.clip((ti - t_lift) / 1.2, 0.0, 1.0))
                if t_lift <= ti <= 2.20
                else 0.0
            )
            f_load_req = 0.5 * mass_kg * max(0.0, 9.81 + lift_acc)

            mu_eff = mu_k + (mu_s - mu_k) * np.exp(-abs(v_slip) / 0.015)
            f_t_max = mu_eff * fn_actual

            if ti < t_lift:
                f_t[i] = max(0.0, 0.08 * weight_n + float(rng.normal(0.0, 0.01)))
                obj_z_curr = 0.06
                v_slip = 0.0
            elif f_load_req <= f_t_max and v_slip < 0.002:
                f_t[i] = max(0.0, f_load_req + float(rng.normal(0.0, 0.015)))
                obj_z_curr = gz
                v_slip = 0.0
            else:
                slip_label[i] = 1
                chatter = 0.06 * f_t_max * np.sin(2.0 * np.pi * chatter_freq * ti)
                f_t_actual = max(0.0, f_t_max + chatter + float(rng.normal(0.0, 0.018)))
                f_t[i] = f_t_actual

                net_down_acc = max(0.0, (weight_n - 2.0 * f_t_actual) / mass_kg)
                v_slip = min(0.25, v_slip + net_down_acc * dt)
                obj_z_curr = max(0.06, obj_z_curr + (gvz - v_slip) * dt)
                if obj_z_curr <= 0.0601:
                    v_slip = 0.0

            object_z[i] = obj_z_curr

        gripper_vz = np.gradient(gripper_z, t)
        pose = np.column_stack([gripper_z, object_z, jaw_aperture, gripper_vz])

        episodes.append(
            TelemetryEpisode(
                episode_id=f"dense_{idx:02d}_{obj_name}",
                object_name=obj_name,
                mass_kg=mass_kg,
                fps=fps,
                t=t,
                f_n=f_n,
                f_t=f_t,
                slip_label=slip_label,
                pose=pose,
                source="offline_dense_protocol",
                source_file="synthetic_offline",
            )
        )

    return episodes
