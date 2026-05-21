"""
test_invariant_model.py

Load a trained invariant model checkpoint (invariant_model.pt), generate spherical
pendulum trajectories consistent with training cameras/viewpoints, evaluate I_theta(y(t)),
and plot I_theta over time.

This version additionally constructs 5 specific initial conditions:
 q0: random
 q1: different but same energy as q0
 q2: different but same p_phi as q0
 q3: close to q0 but different energy and p_phi
 q4: farther from q0 than q3, different energy and p_phi

Usage:
    python test_invariant_model.py
Optional:
    python test_invariant_model.py --ckpt invariant_model.pt --t_final 12 --dt 0.01
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Any, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter

import Spherical_pendulum_data_collection as sp


# ----------------------------
# Model definition (must match training)
# ----------------------------

class InvariantMLP(nn.Module):
    def __init__(self, m: int, width: int = 256, depth: int = 4, dropout: float = 0.0):
        super().__init__()
        layers: List[nn.Module] = []
        in_dim = m
        for _ in range(depth - 1):
            layers.append(nn.Linear(in_dim, width))
            layers.append(nn.SiLU())
            if dropout and dropout > 0:
                layers.append(nn.Dropout(dropout))
            in_dim = width
        layers.append(nn.Linear(in_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


# ----------------------------
# Helpers: cameras + features
# ----------------------------

def build_cameras_from_meta(meta: dict) -> list[sp.OrthoCamera]:
    cams = meta.get("cameras", None)
    if cams is None:
        raise RuntimeError(
            "Checkpoint meta does not include 'cameras'. "
            "Regenerate the dataset with camera metadata and retrain, "
            "or add a fallback camera construction."
        )
    if not isinstance(cams, list) or len(cams) == 0:
        raise RuntimeError("meta['cameras'] is present but empty or invalid.")

    out: list[sp.OrthoCamera] = []
    for j, c in enumerate(cams):
        try:
            R_wc = np.array(c["R_wc"], dtype=float).reshape(3, 3)
            C_w = np.array(c["C_w"], dtype=float).reshape(3,)
            scale = float(c.get("scale", 300.0))
            offset = np.array(c.get("offset", [320.0, 240.0]), dtype=float).reshape(2,)
        except Exception as e:
            raise RuntimeError(f"Invalid camera meta at index {j}: {c}") from e
        out.append(sp.OrthoCamera(R_wc=R_wc, C_w=C_w, scale=scale, offset=offset))
    return out


def sample_initial_condition(
    rng: np.random.Generator,
    theta_min_deg: float = 10.0,
    theta_max_deg: float = 170.0,
    ptheta_range: Tuple[float, float] = (-0.8, 0.8),
    pphi_range: Tuple[float, float] = (-1.0, 1.0),
) -> np.ndarray:
    theta = rng.uniform(np.deg2rad(theta_min_deg), np.deg2rad(theta_max_deg))
    phi = rng.uniform(0.0, 2.0 * np.pi)
    p_theta = rng.uniform(*ptheta_range)
    p_phi = rng.uniform(*pphi_range)
    return np.array([theta, phi, p_theta, p_phi], dtype=float)


def multiview_measurements(
    state: np.ndarray,
    params: sp.SphericalPendulumParams,
    s_list: List[float],
    cameras: List[sp.OrthoCamera],
    noise_std: float,
    rng: np.random.Generator,
) -> np.ndarray:
    points_w = sp.trajectory_points_world(state, l=params.l, s_list=s_list)  # (T,N,3)
    per_cam = []
    for cam in cameras:
        y_img = sp.project_trajectory(points_w, cam, noise_std=noise_std, rng=rng)  # (T,N,2)
        T, N, _ = y_img.shape
        per_cam.append(y_img.reshape(T, 2 * N))
    Y_raw = np.concatenate(per_cam, axis=1)  # (T, 2*N*V)
    return Y_raw


def finite_difference_velocity(Y: np.ndarray, dt: float) -> np.ndarray:
    dY = np.zeros_like(Y)
    if Y.shape[0] < 3:
        return dY
    dY[1:-1] = (Y[2:] - Y[:-2]) / (2.0 * dt)
    dY[0] = (Y[1] - Y[0]) / dt
    dY[-1] = (Y[-1] - Y[-2]) / dt
    return dY


def build_features_matching_checkpoint(Y_raw: np.ndarray, dt: float, m_expected: int) -> np.ndarray:
    T, m_raw = Y_raw.shape
    if m_expected == m_raw:
        return Y_raw
    if m_expected == 2 * m_raw:
        dY = finite_difference_velocity(Y_raw, dt=dt)
        return np.concatenate([Y_raw, dY], axis=1)
    raise ValueError(
        f"Cannot match model input dimension. "
        f"Checkpoint expects m={m_expected}, but constructed raw m_raw={m_raw} "
        f"(and augmented would be {2*m_raw})."
    )

def marker_s_list_for_params_from_meta(meta: dict, params: sp.SphericalPendulumParams) -> list[float]:
    """
    Reconstruct the marker parameterization used during training.

    If meta indicates absolute marker radii, convert to per-experiment s_list = r / l.
    Otherwise fall back to fractional s_list directly.
    """
    mode = meta.get("marker_parameterization", "fractional_s_list")
    if mode == "absolute_radii":
        radii = meta.get("fixed_marker_radii", None)
        if radii is None:
            raise RuntimeError(
                "Checkpoint meta says marker_parameterization='absolute_radii' "
                "but fixed_marker_radii is missing."
            )
        radii = [float(r) for r in radii]
        if params.l <= 0:
            raise ValueError(f"Invalid rod length params.l={params.l}")
        if any(r > params.l + 1e-12 for r in radii):
            raise ValueError(
                f"Some fixed marker radii {radii} exceed rod length l={params.l}."
            )
        return [float(r / params.l) for r in radii]

    # Backward-compatible old behavior
    s_list = meta.get("s_list", [0.33, 0.66, 1.0])
    return [float(s) for s in s_list]


# ----------------------------
# Physics helpers: energy / constraints in (theta,phi,p_theta,p_phi)
# ----------------------------

def spherical_pendulum_energy(x: np.ndarray, params: sp.SphericalPendulumParams, eps: float = 1e-9) -> float:
    theta, phi, p_theta, p_phi = map(float, x)
    s = np.sin(theta)
    s2 = max(s * s, eps)
    return (0.5 / (params.m * params.l**2)) * (p_theta**2 + (p_phi**2) / s2) - params.m * params.g * params.l * np.cos(theta)


def energy_matched_initial_condition(
    rng: np.random.Generator,
    E_target: float,
    params: sp.SphericalPendulumParams,
    pphi_range: Tuple[float, float],
    theta_min_deg: float = 10.0,
    theta_max_deg: float = 170.0,
    max_tries: int = 50_000,
) -> np.ndarray:
    """Sample (theta,phi,p_phi) and solve for p_theta so that H=E_target, if feasible."""
    m, l, g = params.m, params.l, params.g
    theta_min = np.deg2rad(theta_min_deg)
    theta_max = np.deg2rad(theta_max_deg)

    for _ in range(max_tries):
        theta = rng.uniform(theta_min, theta_max)
        phi = rng.uniform(0.0, 2.0 * np.pi)
        p_phi = rng.uniform(*pphi_range)

        s = np.sin(theta)
        s2 = max(s * s, 1e-9)

        # Solve for p_theta^2:
        # E = (1/(2 m l^2)) (p_theta^2 + p_phi^2/sin^2 theta) - m g l cos theta
        rhs = 2.0 * m * l**2 * (E_target + m * g * l * np.cos(theta)) - (p_phi**2) / s2
        if rhs <= 0:
            continue

        p_theta = float(np.sqrt(rhs))
        if rng.random() < 0.5:
            p_theta = -p_theta

        x = np.array([theta, phi, p_theta, p_phi], dtype=float)
        # quick sanity check
        if abs(spherical_pendulum_energy(x, params) - E_target) < 1e-6:
            return x

    raise RuntimeError("Failed to construct an energy-matched initial condition (increase max_tries or adjust ranges).")


def perturb_initial_condition(
    rng: np.random.Generator,
    x0: np.ndarray,
    scale: np.ndarray,
    theta_min_deg: float = 10.0,
    theta_max_deg: float = 170.0,
) -> np.ndarray:
    """Add a scaled random perturbation to x0 and wrap phi to [0,2pi)."""
    x = x0 + rng.normal(size=(4,)) * scale
    # clamp theta away from singularities
    th_min = np.deg2rad(theta_min_deg)
    th_max = np.deg2rad(theta_max_deg)
    x[0] = float(np.clip(x[0], th_min, th_max))
    # wrap phi
    x[1] = float(np.mod(x[1], 2.0 * np.pi))
    return x.astype(float)


def make_special_initial_conditions(
    rng: np.random.Generator,
    params: sp.SphericalPendulumParams,
    ptheta_range: Tuple[float, float],
    pphi_range: Tuple[float, float],
    theta_min_deg: float = 10.0,
    theta_max_deg: float = 170.0,
    # thresholds for "different level sets"
    min_dE: float = 0.05,
    min_dpphi: float = 0.05,
) -> Tuple[List[np.ndarray], List[str]]:
    """Return [q0..q4] and corresponding labels."""
    q0 = sample_initial_condition(
        rng,
        theta_min_deg=theta_min_deg,
        theta_max_deg=theta_max_deg,
        ptheta_range=ptheta_range,
        pphi_range=pphi_range,
    )
    E0 = spherical_pendulum_energy(q0, params)
    L0 = float(q0[3])  # p_phi

    # q1: same energy, different point
    q1 = energy_matched_initial_condition(
        rng,
        E_target=E0,
        params=params,
        pphi_range=pphi_range,
        theta_min_deg=theta_min_deg,
        theta_max_deg=theta_max_deg,
    )
    # ensure q1 != q0 (almost surely), but we can enforce small difference
    if np.allclose(q1, q0):
        q1[1] = float(np.mod(q1[1] + 0.1, 2.0 * np.pi))

    # q2: same p_phi, different elsewhere
    max_tries = 50_000
    q2 = None
    for _ in range(max_tries):
        cand = sample_initial_condition(
            rng,
            theta_min_deg=theta_min_deg,
            theta_max_deg=theta_max_deg,
            ptheta_range=ptheta_range,
            pphi_range=(L0, L0),
        )
        # (L0,L0) makes it constant; but some RNGs treat uniform(a,a) well, still ok.
        cand[3] = L0
        if not np.allclose(cand, q0):
            q2 = cand
            break
    if q2 is None:
        raise RuntimeError("Failed to sample q2 with same p_phi.")

    # q3: close to q0 but different energy and p_phi
    q3 = None
    for _ in range(max_tries):
        cand = perturb_initial_condition(rng, q0, scale=np.array([0.02, 0.05, 0.05, 0.05]))
        dE = abs(spherical_pendulum_energy(cand, params) - E0)
        dL = abs(float(cand[3]) - L0)
        if dE >= min_dE and dL >= min_dpphi:
            q3 = cand
            break
    if q3 is None:
        raise RuntimeError("Failed to construct q3 satisfying dE and dL thresholds.")

    # q4: farther from q0 than q3, also different energy and p_phi
    q4 = None
    dist_q3 = float(np.linalg.norm(q3 - q0))
    for _ in range(max_tries):
        cand = perturb_initial_condition(rng, q0, scale=np.array([0.08, 0.20, 0.20, 0.20]))
        dE = abs(spherical_pendulum_energy(cand, params) - E0)
        dL = abs(float(cand[3]) - L0)
        dist = float(np.linalg.norm(cand - q0))
        if dist > dist_q3 and dE >= min_dE and dL >= min_dpphi:
            q4 = cand
            break
    if q4 is None:
        raise RuntimeError("Failed to construct q4 satisfying distance and level-set thresholds.")

    qs = [q0, q1, q2, q3, q4]
    labels = []
    for j, q in enumerate(qs):
        Ej = spherical_pendulum_energy(q, params)
        Lj = float(q[3])
        labels.append(
            rf"$q_{j}$: $\Delta H$={Ej-E0:+.3g}, $\Delta p_\phi$={Lj-L0:+.3g}"
        )
    # Make q0 label nicer
    labels[0] = rf"$q_0$ (reference): $H$={E0:.3g}, $p_\phi$={L0:.3g}"
    labels[1] = rf"$q_1$ (same $H$): $\Delta H$={spherical_pendulum_energy(q1, params)-E0:+.3g}, $\Delta p_\phi$={float(q1[3])-L0:+.3g}"
    labels[2] = rf"$q_2$ (same $p_\phi$): $\Delta H$={spherical_pendulum_energy(q2, params)-E0:+.3g}, $\Delta p_\phi$={float(q2[3])-L0:+.3g}"
    labels[3] = rf"$q_3$ (small perturbation): $\Delta H$={spherical_pendulum_energy(q3, params)-E0:+.3g}, $\Delta p_\phi$={float(q3[3])-L0:+.3g}"
    labels[4] = rf"$q_4$ (large perturbation): $\Delta H$={spherical_pendulum_energy(q4, params)-E0:+.3g}, $\Delta p_\phi$={float(q4[3])-L0:+.3g}"
    return qs, labels

def hamiltonian_from_state(state: np.ndarray, params: sp.SphericalPendulumParams, eps: float = 1e-9) -> np.ndarray:
    """
    state: (T,4) with columns [theta, phi, p_theta, p_phi]
    returns H: (T,)
    """
    theta = state[:, 0]
    p_theta = state[:, 2]
    p_phi = state[:, 3]
    s = np.sin(theta)
    s2 = np.maximum(s * s, eps)
    H = (0.5 / (params.m * params.l**2)) * (p_theta**2 + (p_phi**2) / s2) - params.m * params.g * params.l * np.cos(theta)
    return H

# ----------------------------
# Main evaluation
# ----------------------------



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, default="invariant_model_noether.pt", help="Trained model checkpoint")
    ap.add_argument("--t_final", type=float, default=12.0, help="Final time")
    ap.add_argument("--dt", type=float, default=None, help="Time step (default: training dt from checkpoint meta)")
    ap.add_argument("--noise_std", type=float, default=None, help="Measurement noise std (default: training noise from meta)")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--show", action="store_true", help="Show plot interactively")
    ap.add_argument("--save", type=str, default="", help="If set, save plot to this path")
    ap.add_argument("--min_dE", type=float, default=0.05, help="Min |ΔE| for q3,q4")
    ap.add_argument("--min_dpphi", type=float, default=0.05, help="Min |Δp_phi| for q3,q4")
    ap.add_argument("--savgol", action="store_true", help="Apply Savitzky–Golay filter to I(t) before plotting")
    ap.add_argument("--sg_window", type=int, default=51, help="Savitzky–Golay window length (odd)")
    ap.add_argument("--sg_poly", type=int, default=3, help="Savitzky–Golay polynomial order")
    args = ap.parse_args()

    if not os.path.exists(args.ckpt):
        raise FileNotFoundError(f"Checkpoint not found: {args.ckpt}")

    device = torch.device(args.device)

    # ---- load checkpoint FIRST (fixes UnboundLocalError on ckpt) ----
    ckpt = torch.load(args.ckpt, map_location="cpu")
    if not isinstance(ckpt, dict) or "model_state_dict" not in ckpt:
        raise ValueError("Checkpoint format not recognized. Expected a dict with 'model_state_dict'.")

    # ---- provenance prints (safe now that ckpt exists) ----
    print("Checkpoint path:", args.ckpt)
    print("Checkpoint data_path:", ckpt.get("data_path", "<missing>"))
    print("Checkpoint seed:", ckpt.get("seed", "<missing>"))
    print("Checkpoint best_val_inv:", ckpt.get("best_val_inv", "<missing>"))

    # Parse meta once
    meta = ckpt.get("meta", {})
    if isinstance(meta, str):
        try:
            meta = json.loads(meta)
        except Exception:
            meta = {}

    if isinstance(meta, dict):
        print("Meta keys:", sorted(list(meta.keys())))
        print("multi_experiment:", meta.get("multi_experiment", False))
        print("n_experiments:", meta.get("n_experiments", 1))
        if "experiments" in meta:
            print("Experiments:")
            for e in meta["experiments"]:
                print(" ", e)
    else:
        print("Meta keys: <meta is not a dict>", type(meta))
        meta = {}

    # ---- rebuild model ----
    m = int(ckpt["m"])
    width = int(ckpt.get("width", 256))
    depth = int(ckpt.get("depth", 4))
    dropout = float(ckpt.get("dropout", 0.0))

    model = InvariantMLP(m=m, width=width, depth=depth, dropout=dropout)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()

    # ---- normalizer ----
    norm_mean = ckpt.get("normalizer_mean", None)
    norm_std = ckpt.get("normalizer_std", None)
    if norm_mean is not None and norm_std is not None:
        norm_mean_t = torch.as_tensor(norm_mean, dtype=torch.float32, device=device).view(1, -1)
        norm_std_t = torch.as_tensor(norm_std, dtype=torch.float32, device=device).view(1, -1)
    else:
        norm_mean_t = None
        norm_std_t = None

    # ---- cameras / measurement settings from checkpoint meta ----
    cameras = build_cameras_from_meta(meta)

    # ---- physical params for evaluation ----
    # If checkpoint came from a multi-experiment dataset, choose one experiment explicitly (default: first).
    if meta.get("multi_experiment", False) and "experiments" in meta and len(meta["experiments"]) > 0:
        e0 = meta["experiments"][0]
        params = sp.SphericalPendulumParams(
            m=float(e0.get("m", 1.0)),
            l=float(e0.get("l", 1.0)),
            g=float(e0.get("g", meta.get("g_fixed", 9.81))),
        )
        print(f"Using experiment 0 params for evaluation: m={params.m}, l={params.l}, g={params.g}")
    else:
        params = sp.SphericalPendulumParams(
            m=float(meta.get("m", 1.0)),
            l=float(meta.get("l", 1.0)),
            g=float(meta.get("g", 9.81)),
        )
        print(f"Using single-experiment/default params for evaluation: m={params.m}, l={params.l}, g={params.g}")

    # Marker layout (must match training-time parameterization)
    s_list = marker_s_list_for_params_from_meta(meta, params)
    print("Marker parameterization:", meta.get("marker_parameterization", "fractional_s_list"))
    if meta.get("marker_parameterization", "fractional_s_list") == "absolute_radii":
        print("Fixed marker radii (m):", meta.get("fixed_marker_radii"))
    print("Effective s_list for current params:", s_list)

    rng = np.random.default_rng(args.seed)
    dt = float(args.dt) if args.dt is not None else float(meta.get("dt", 0.01))
    noise_std = float(args.noise_std) if args.noise_std is not None else float(meta.get("noise_std", 0.0))
    t_span = (0.0, float(args.t_final))

    # ---- structured ICs ----
    qs, labels = make_special_initial_conditions(
        rng=rng,
        params=params,
        ptheta_range=(-0.8, 0.8),
        pphi_range=(-1.0, 1.0),
        min_dE=float(args.min_dE),
        min_dpphi=float(args.min_dpphi),
    )

    # Figure 1: time traces
    fig1 = plt.figure()
    ax = plt.gca()

    for q, lab in zip(qs, labels):
        t, state = sp.simulate_spherical_pendulum(q, t_span=t_span, dt=dt, params=params)

        Y_raw = multiview_measurements(
            state=state,
            params=params,
            s_list=s_list,
            cameras=cameras,
            noise_std=noise_std,
            rng=rng,
        )
        Y = build_features_matching_checkpoint(Y_raw, dt=dt, m_expected=m)

        with torch.no_grad():
            x = torch.from_numpy(Y.astype(np.float32)).to(device)
            if norm_mean_t is not None and norm_std_t is not None:
                x = (x - norm_mean_t) / norm_std_t
            I = model(x).detach().cpu().numpy()

        I_plot = I
        if args.savgol:
            wl = int(args.sg_window)
            po = int(args.sg_poly)

            if wl >= len(I_plot):
                wl = len(I_plot) - 1 if (len(I_plot) % 2 == 0) else len(I_plot)
            if wl % 2 == 0:
                wl -= 1
            if wl <= po:
                wl = po + 3
                if wl % 2 == 0:
                    wl += 1
            if wl >= 3 and wl > po:
                I_plot = savgol_filter(I_plot, window_length=wl, polyorder=po)

        ax.plot(t, I_plot, label=lab)

    ax.set_title(r"Learned invariant $I_\theta(y(t))$ for structured initial conditions")
    ax.set_xlabel("time $t$")
    ax.set_ylabel(r"$I_\theta$")
    ax.grid(True)
    ax.legend(loc="best", fontsize=8)
    fig1.tight_layout()

    # -------------------------------------------------
    # Figure 2: scatter plot H vs I
    # -------------------------------------------------
    H_all = []
    I_all = []

    n_traj_scatter = 40
    max_points_per_traj = 250
    rng_scatter = np.random.default_rng(args.seed + 12345)

    for _ in range(n_traj_scatter):
        x0 = sample_initial_condition(rng_scatter)
        t, state = sp.simulate_spherical_pendulum(x0, t_span=t_span, dt=dt, params=params)

        H = hamiltonian_from_state(state, params)

        Y_raw = multiview_measurements(
            state=state,
            params=params,
            s_list=s_list,
            cameras=cameras,
            noise_std=noise_std,
            rng=rng_scatter,
        )
        Y = build_features_matching_checkpoint(Y_raw, dt=dt, m_expected=m)

        with torch.no_grad():
            x = torch.from_numpy(Y.astype(np.float32)).to(device)
            if norm_mean_t is not None and norm_std_t is not None:
                x = (x - norm_mean_t) / norm_std_t
            I = model(x).cpu().numpy()

        T = len(t)
        if T > max_points_per_traj:
            idx = rng_scatter.choice(T, size=max_points_per_traj, replace=False)
            H = H[idx]
            I = I[idx]

        H_all.append(H)
        I_all.append(I)

    H_all = np.concatenate(H_all)
    I_all = np.concatenate(I_all)

    fig2 = plt.figure()
    plt.scatter(H_all, I_all, s=8, alpha=0.35)
    plt.xlabel(r"Hamiltonian $H$")
    plt.ylabel(r"Learned invariant $I_\theta$")
    plt.title(r"$I_\theta$ vs Hamiltonian")
    plt.grid(True)
    fig2.tight_layout()

    corr = np.corrcoef(H_all, I_all)[0, 1]
    print(f"Correlation corr(H, I_theta) = {corr:.6f}")

    def traj_mean_scatter(
        n_traj_scatter: int = 80,
        max_points_per_traj: Optional[int] = None,
        seed_offset: int = 54321,
    ):
        rng_scatter_local = np.random.default_rng(args.seed + seed_offset)

        H_bar = []
        I_bar = []

        for _ in range(n_traj_scatter):
            x0 = sample_initial_condition(rng_scatter_local)
            t_loc, state = sp.simulate_spherical_pendulum(x0, t_span=t_span, dt=dt, params=params)

            H = hamiltonian_from_state(state, params)

            Y_raw = multiview_measurements(
                state=state,
                params=params,
                s_list=s_list,
                cameras=cameras,
                noise_std=noise_std,
                rng=rng_scatter_local,
            )
            Y = build_features_matching_checkpoint(Y_raw, dt=dt, m_expected=m)

            if max_points_per_traj is not None and len(t_loc) > max_points_per_traj:
                idx = rng_scatter_local.choice(len(t_loc), size=max_points_per_traj, replace=False)
                Y = Y[idx]
                H = H[idx]

            with torch.no_grad():
                x = torch.from_numpy(Y.astype(np.float32)).to(device)
                if norm_mean_t is not None and norm_std_t is not None:
                    x = (x - norm_mean_t) / norm_std_t
                I = model(x).detach().cpu().numpy()

            H_bar.append(float(np.mean(H)))
            I_bar.append(float(np.mean(I)))

        H_bar = np.array(H_bar, dtype=np.float64)
        I_bar = np.array(I_bar, dtype=np.float64)

        corr_bar_local = float(np.corrcoef(H_bar, I_bar)[0, 1])
        print(f"Correlation corr(mean(H), mean(I_theta)) = {corr_bar_local:.6f}")

        fig3 = plt.figure()
        plt.scatter(H_bar, I_bar, s=18, alpha=0.7)
        plt.xlabel(r"Trajectory mean Hamiltonian $\bar H$")
        plt.ylabel(r"Trajectory mean invariant $\overline{I_\theta}$")
        plt.title(r"Diagnostic: $\overline{I_\theta}$ vs $\bar H$ (trajectory means)")
        plt.grid(True)

        # Best-fit line (guard against degenerate input)
        if len(H_bar) >= 2 and np.std(H_bar) > 0:
            a, b = np.polyfit(H_bar, I_bar, deg=1)
            H_line = np.linspace(H_bar.min(), H_bar.max(), 300)
            I_line = a * H_line + b
            plt.plot(
                H_line, I_line, "k--", linewidth=2,
                label=rf"best fit: $I \approx {a:.3f} H + {b:.3f}$"
            )
            plt.legend()

        fig3.tight_layout()
        return H_bar, I_bar, corr_bar_local

    H_bar, I_bar, corr_bar = traj_mean_scatter(
        n_traj_scatter=80,
        max_points_per_traj=300,
    )

    PPHI_all = []
    I_pphi_all = []

    n_traj_scatter_pphi = 40
    max_points_per_traj_pphi = 250

    rng_scatter_pphi = np.random.default_rng(args.seed + 24680)

    for _ in range(n_traj_scatter_pphi):
        x0 = sample_initial_condition(rng_scatter_pphi)
        t_pphi, state_pphi = sp.simulate_spherical_pendulum(
            x0, t_span=t_span, dt=dt, params=params
        )

        # p_phi is constant along each trajectory, but we replicate across time
        # so this scatter mirrors the H-vs-I pointwise plotting style.
        pphi = state_pphi[:, 3].copy()

        Y_raw_pphi = multiview_measurements(
            state=state_pphi,
            params=params,
            s_list=s_list,
            cameras=cameras,
            noise_std=noise_std,
            rng=rng_scatter_pphi,
        )
        Y_pphi = build_features_matching_checkpoint(Y_raw_pphi, dt=dt, m_expected=m)

        with torch.no_grad():
            x_pphi = torch.from_numpy(Y_pphi.astype(np.float32)).to(device)
            if norm_mean_t is not None and norm_std_t is not None:
                x_pphi = (x_pphi - norm_mean_t) / norm_std_t
            I_pphi = model(x_pphi).cpu().numpy()

        # Subsample time points
        T_pphi = len(t_pphi)
        if T_pphi > max_points_per_traj_pphi:
            idx = rng_scatter_pphi.choice(T_pphi, size=max_points_per_traj_pphi, replace=False)
            pphi = pphi[idx]
            I_pphi = I_pphi[idx]

        PPHI_all.append(pphi)
        I_pphi_all.append(I_pphi)

    PPHI_all = np.concatenate(PPHI_all)
    I_pphi_all = np.concatenate(I_pphi_all)

    plt.figure()
    plt.scatter(PPHI_all, I_pphi_all, s=8, alpha=0.35)
    plt.xlabel(r"Angular momentum $p_\phi$")
    plt.ylabel(r"Learned invariant $I_\theta$")
    plt.title(r"$I_\theta$ vs $p_\phi$")
    plt.grid(True)

    corr_pphi = np.corrcoef(PPHI_all, I_pphi_all)[0, 1]
    print(f"Correlation corr(p_phi, I_theta) = {corr_pphi:.6f}")

    # Optional: trajectory-mean diagnostic for p_phi (cleaner since p_phi is constant on trajectories)
    def traj_mean_scatter_pphi(
        n_traj_scatter: int = 80,
        max_points_per_traj: Optional[int] = None,
        seed_offset: int = 97531,
    ):
        rng_scatter_local = np.random.default_rng(args.seed + seed_offset)

        pphi_bar = []
        I_bar_pphi = []

        for _ in range(n_traj_scatter):
            x0 = sample_initial_condition(rng_scatter_local)
            t_loc, state_loc = sp.simulate_spherical_pendulum(
                x0, t_span=t_span, dt=dt, params=params
            )

            pphi_loc = state_loc[:, 3]  # constant along trajectory (up to solver noise)

            Y_raw_loc = multiview_measurements(
                state=state_loc,
                params=params,
                s_list=s_list,
                cameras=cameras,
                noise_std=noise_std,
                rng=rng_scatter_local,
            )
            Y_loc = build_features_matching_checkpoint(Y_raw_loc, dt=dt, m_expected=m)

            if max_points_per_traj is not None and len(t_loc) > max_points_per_traj:
                idx = rng_scatter_local.choice(len(t_loc), size=max_points_per_traj, replace=False)
                Y_loc = Y_loc[idx]
                pphi_loc = pphi_loc[idx]

            with torch.no_grad():
                x_loc = torch.from_numpy(Y_loc.astype(np.float32)).to(device)
                if norm_mean_t is not None and norm_std_t is not None:
                    x_loc = (x_loc - norm_mean_t) / norm_std_t
                I_loc = model(x_loc).detach().cpu().numpy()

            pphi_bar.append(float(np.mean(pphi_loc)))
            I_bar_pphi.append(float(np.mean(I_loc)))

        pphi_bar = np.array(pphi_bar, dtype=np.float64)
        I_bar_pphi = np.array(I_bar_pphi, dtype=np.float64)

        corr_bar_pphi = float(np.corrcoef(pphi_bar, I_bar_pphi)[0, 1])
        print(f"Correlation corr(mean(p_phi), mean(I_theta)) = {corr_bar_pphi:.6f}")

        plt.figure()
        plt.scatter(pphi_bar, I_bar_pphi, s=18, alpha=0.7)
        plt.xlabel(r"Trajectory mean angular momentum $\overline{p_\phi}$")
        plt.ylabel(r"Trajectory mean invariant $\overline{I_\theta}$")
        plt.title(r"Diagnostic: $\overline{I_\theta}$ vs $\overline{p_\phi}$ (trajectory means)")
        plt.grid(True)

        if len(pphi_bar) >= 2 and np.std(pphi_bar) > 0:
            a_pphi, b_pphi = np.polyfit(pphi_bar, I_bar_pphi, deg=1)
            pphi_line = np.linspace(pphi_bar.min(), pphi_bar.max(), 300)
            I_line_pphi = a_pphi * pphi_line + b_pphi
            plt.plot(
                pphi_line,
                I_line_pphi,
                "k--",
                linewidth=2,
                label=rf"best fit: $I \approx {a_pphi:.3f}\,p_\phi + {b_pphi:.3f}$"
            )
            plt.legend()

        return pphi_bar, I_bar_pphi, corr_bar_pphi

    # Run the trajectory-mean p_phi diagnostic
    pphi_bar, I_bar_pphi, corr_bar_pphi = traj_mean_scatter_pphi(
        n_traj_scatter=80,
        max_points_per_traj=300,
    )

    # Save figures (if requested). If multiple figures exist, save numbered files.
    if args.save:
        base, ext = os.path.splitext(args.save)
        if ext == "":
            ext = ".png"
        fig1.savefig(f"{base}_traces{ext}", dpi=200)
        fig2.savefig(f"{base}_scatter_H_vs_I{ext}", dpi=200)
        plt.figure(plt.get_fignums()[-1])  # current is typically the traj-mean figure
        plt.gcf().savefig(f"{base}_trajmean_H_vs_I{ext}", dpi=200)
        print(f"Saved plots to: {base}_traces{ext}, {base}_scatter_H_vs_I{ext}, {base}_trajmean_H_vs_I{ext}")

    # Safer show handling (avoids ugly Tk teardown traceback after Ctrl+C)
    try:
        if args.show or not args.save:
            plt.show()
    except KeyboardInterrupt:
        print("Plot display interrupted by user (Ctrl+C).")
    finally:
        plt.close("all")


if __name__ == "__main__":
    main()
