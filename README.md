# `r2s-calib` — 2-Stage Reality-to-Sim Contact Physics Calibration in MuJoCo

**Closing the robotic "touch gap" on a single laptop CPU.**

Visual Real2Sim2Real (geometry and lighting) is rapidly commoditizing. The unsolved bottleneck in robotic manipulation is **contact physics**—friction, rubber-pad compliance, micro-slip, and what happens the moment fingers actually touch an object.

Default physics simulators use textbook Coulomb friction that breaks down on real objects: a virtual gripper drops an object that the real robot lifted cleanly. **`r2s-calib`** calibrates MuJoCo (`condim="4"`) directly from real tactile data in **two lightweight stages**—cutting real tactile shear-force error by **44%** and object slip-height error by **65%** on unseen grasp poses, while keeping free-space physics **100% untouched (`0.0000 N` residual)**.

---

## 3D MuJoCo Side-by-Side Comparison (Real Unseen Grasp)

![3D MuJoCo Side-by-Side Comparison](results/sim_vs_calib_3d_snapshot.png)

- **Left (Baseline MuJoCo — Uncalibrated):** The parallel-jaw fingers slide off the top of the real 115 g brush while the object stays stuck on the table (`74 mm`, shear force stuck flat at `0.56 N`).
- **Right (Calibrated MuJoCo — Stage 1 + Contact-Gated Stage 2):** The fingers grip and lift the brush cleanly into mid-air (`153 mm`), while the contact-gated causal residual tracks the climbing real uSkin tactile force curve.
- **Full 30-Second 3D Comparison Video:** [Watch `results/sim_vs_calib.mp4`](results/sim_vs_calib.mp4)

---

## Empirical Benchmark — 100% Real ARQ-CRISP Data in Native MuJoCo 4.1.0

Evaluated on real 100 Hz 24-taxel uSkin tactile grasp-and-lift trials from **ARQ-CRISP 2025** ([Zenodo DOI 10.5281/zenodo.17336133](https://doi.org/10.5281/zenodo.17336133)) in native **MuJoCo 4.1.0** (`condim="4"`).
- **Train split (8 episodes):** `brush_..._train_val.csv` (`Pose_45_15_90`, `Pose_60_15_90`)
- **Unseen test split (4 episodes):** `brush_..._test_parallel_grasps.csv` (unseen `Pose_100_50_90`, `Pose_70_50_90`)

| Condition | Shear Force MAE | Shear Force RMSE | Object Slip Z RMSE | Free-Space Max Residual |
| :--- | :---: | :---: | :---: | :---: |
| **Baseline MuJoCo** *(Uncalibrated)* | 0.851 N | 1.077 N | 69.87 mm | 0.0000 N |
| **Stage 1** *(Friction + `solref`/`solimp` SysID)* | 0.801 N *(-5.9%)* | 1.063 N *(-1.3%)* | **23.36 mm** *(-66.6%)* | 0.0000 N |
| **Stage 1 + Stage 2** *(Contact-Gated Residual)* | **0.512 N** *(-39.8%)* | **0.605 N** *(-43.8%)* | 24.41 mm *(-65.1%)* | **0.0000 N** |

![Real-Data Benchmark Chart](results/benchmark_plot.png)

> **Why this matters for robotics:** Pure Coulomb System ID (Stage 1) fixes macroscopic lift/drop height (-66.6% Z RMSE) but plateaus on real non-Coulomb rubber-pad shear dynamics (-1.3% shear RMSE). Adding our tiny, strictly causal contact-gated residual patch (Stage 2) cuts unseen shear-force RMSE by **43.8%** and MAE by **39.8%** after calibrating on just **8 real trials**, with **0.0000 N** perturbation in free space.

Full JSON manifest (including exact train/test CSV filenames and episode IDs): [`results/benchmark_metrics.json`](results/benchmark_metrics.json).

---

## How It Works (In Plain Terms)

1. **Hardware-Agnostic Adapter (`src/r2s_calib/adapters/`):** Converts real tactile recordings (currently ARQ-CRISP 24-taxel uSkin CSVs; Phase 2 plugs in our wrist-strap hardware) into a standardized `TelemetryEpisode` (`t`, normal force `f_n`, shear force `f_t`, `slip_label`, `pose`).
2. **Stage 1 — Tune the Simulator's Knobs (`stage1_sysid.py`):** Optimizes MuJoCo's `condim="4"` `friction`, `solref`, and `solimp` on training grasps only to match macroscopic lift/slip behavior.
3. **Stage 2 — Contact-Gated Causal Residual Patch (`stage2_residual.py`):** Trains a lightweight CPU PyTorch MLP to predict the dimensionless friction residual ($\Delta f_t = \Delta \mu_t \cdot f_n$) using **past-only causal features** (zero future look-ahead). A hard contact gate (`ncon > 0`) forces the output to **identically `0.0000 N` in free space**, guaranteeing zero mid-air drift or solver instability.
4. **Strict Verification (`tests/`):** Automated tests verify zero look-ahead bias, `0.0000 N` free-space gating, Zenodo 24-taxel CSV parsing, and held-out error reduction.

---

## Quickstart

```bash
git clone https://github.com/<your-username>/r2s-calib.git
cd r2s-calib
uv sync

# 1. Fetch real ARQ-CRISP 2025 CSVs from Zenodo record 17336133
uv run python scripts/fetch_arq_crisp_zenodo.py

# 2. Run strict real-data calibration, benchmark, and 3D MuJoCo video render
uv run python scripts/run_grant_demo.py --require-mujoco --no-synthetic-fallback

# 3. Run unit & causality tests + linter
uv run pytest -v
uv run ruff check src scripts tests
```

---

## Phase 2 Hardware Roadmap — Wired USB-CDC Wrist-Strap Rig

`r2s-calib` is strictly hardware-agnostic. Phase 2 connects a lean, off-the-shelf **wired USB-CDC** capture rig synchronized on a single MCU microsecond clock:

- **Master Clock MCU:** Seeed **XIAO ESP32-S3** (wired USB-CDC streaming—zero Wi-Fi/BLE ADC noise)
- **Bare-Finger Forearm FMG Band:** **4–6x FSR402** via **ADS1115** (16-bit external I²C ADC)
- **High-Rate Micro-Slip Sensing:** **Piezo contact mic + op-amp** via **MCP3008** (SPI kHz slip vibration)
- **Wrist Kinematics & Impact:** **BNO085 / ICM-42688-P IMU**
- **30-Second Newton Calibration Anchor:** **\$5 desk load cell**
- **Stereo Vision:** **Luxonis OAK-D Lite** RGB-D camera
