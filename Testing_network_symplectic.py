r"""
Testing_network_symplectic.py

Robust invariance diagnostics for a trained symplectic-form network alpha_θ.

Model learns a 1-form alpha_θ: R^d -> R^d and uses
  Ω_θ(x) = D alpha_θ(x) - D alpha_θ(x)^T (skew matrix field)
and the scalar pairing
  s_θ(x, ξ, η) = ξ^T Ω_θ(x) η.

This script provides TWO kinds of checks:

(A) In-distribution invariance test on the training NPZ:
    Compute s0, s1 on stored random-lag pairs and report:
      - abs MSE/MAE of (s0 - s1)
      - scale-invariant MSE/MAE matching training objective:
          E[(Δs)^2 / (s0^2 + s1^2 + eps_scale)]
          E[|Δs|   / (|s0| + |s1| + eps_scale)]
      - s RMS / std diagnostics

(B) Time-series invariance test on freshly simulated trajectories:
    Construct a base trajectory and two nearby trajectories to produce tangent proxies.
    Two tangent modes:
      - secant  : ξ(t) = x_neighbor(t) - x_base(t)   (matches training if you used secants)
      - central : ξ(t) = (x_plus(t) - x_minus(t)) / (2 eps) (closer to variational derivative)

    Evaluate s(t) and report:
      - abs drift max-min
      - std(s), RMS(s)
      - random-lag invariance (abs + scale + relative-to-RMS)

Notes:
- If training used ydot from finite differences of noisy y, run with --use_fd_ydot.
- If training tangents were secants (neighbor - base), run with --tangent_method secant.
- Correlation with the *TS^2* symplectic pairing is included as a sanity comparison, but
  it is *not* expected to be high unless the learned form matches the induced pushforward.

Usage:
  python Testing_network_symplectic.py --ckpt symplectic_model.pt --npz spherical_pendulum_symplectic_tangent_pairs_multi_exp.npz --show
  python Testing_network_symplectic.py --ckpt symplectic_model.pt --npz spherical_pendulum_symplectic_tangent_pairs_debug_idealized.npz --show
"""

from __future__ import annotations

import argparse
import json
import os
from typing import List, Tuple, Optional, Dict

import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

import Spherical_pendulum_data_collection as sp


# ----------------------------
# Model (must match training)
# ----------------------------

class AlphaMLP(nn.Module):
    def __init__(self, d: int, width: int = 256, depth: int = 4, dropout: float = 0.0):
        super().__init__()
        layers: List[nn.Module] = []
        in_dim = d
        for _ in range(depth - 1):
            layers.append(nn.Linear(in_dim, width))
            layers.append(nn.SiLU())
            if dropout and dropout > 0.0:
                layers.append(nn.Dropout(dropout))
            in_dim = width
        layers.append(nn.Linear(in_dim, d))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
    


# ----------------------------
# Metadata helpers
# ----------------------------

def build_cameras_from_meta(meta: dict) -> list[sp.OrthoCamera]:
    cams = meta.get("cameras", None)
    if cams is None:
        raise RuntimeError("Checkpoint meta does not include 'cameras'.")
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


def marker_s_list_for_params_from_meta(meta: dict, params: sp.SphericalPendulumParams) -> list[float]:
    mode = meta.get("marker_parameterization", "fractional_s_list")
    if mode == "absolute_radii":
        radii = meta.get("fixed_marker_radii", None)
        if radii is None:
            raise RuntimeError("meta says absolute_radii but fixed_marker_radii is missing.")
        radii = [float(r) for r in radii]
        if any(r > params.l + 1e-12 for r in radii):
            raise ValueError(f"Some fixed marker radii {radii} exceed rod length l={params.l}.")
        return [float(r / params.l) for r in radii]

    s_list = meta.get("s_list", [0.33, 0.66, 1.0])
    return [float(s) for s in s_list]


# ----------------------------
# T*Q <-> TQ conversions
# ----------------------------

def canonical_to_velocity(state_cot: np.ndarray, params: sp.SphericalPendulumParams, eps: float = 1e-12) -> np.ndarray:
    theta = state_cot[:, 0]
    phi = state_cot[:, 1]
    p_theta = state_cot[:, 2]
    p_phi = state_cot[:, 3]

    m, l = float(params.m), float(params.l)
    dtheta = p_theta / (m * l * l)
    s2 = np.maximum(np.sin(theta) ** 2, eps)
    dphi = p_phi / (m * l * l * s2)
    return np.stack([theta, phi, dtheta, dphi], axis=1).astype(np.float64)


def velocity_to_canonical(z_tan: np.ndarray, params: sp.SphericalPendulumParams) -> np.ndarray:
    z = np.asarray(z_tan, dtype=float)
    theta = z[..., 0]
    phi = z[..., 1]
    dtheta = z[..., 2]
    dphi = z[..., 3]

    m, l = float(params.m), float(params.l)
    p_theta = m * l * l * dtheta
    p_phi = m * l * l * (np.sin(theta) ** 2) * dphi
    return np.stack([theta, phi, p_theta, p_phi], axis=-1).astype(np.float64)


def clip_wrap_TS2(z_tan: np.ndarray, theta_min_deg: float = 10.0, theta_max_deg: float = 170.0) -> np.ndarray:
    z = np.asarray(z_tan, dtype=float).copy()
    th_min = np.deg2rad(theta_min_deg)
    th_max = np.deg2rad(theta_max_deg)
    z[0] = float(np.clip(z[0], th_min, th_max))
    z[1] = float(np.mod(z[1], 2.0 * np.pi))
    return z


# ----------------------------
# Measurement: y and ydot analytically (orthographic)
# ----------------------------

def rod_points_and_velocities_world(
    theta: float,
    phi: float,
    dtheta: float,
    dphi: float,
    l: float,
    s_list: List[float],
) -> Tuple[np.ndarray, np.ndarray]:
    st = np.sin(theta)
    ct = np.cos(theta)
    cp = np.cos(phi)
    sp_ = np.sin(phi)

    rhat = np.array([st * cp, st * sp_, ct], dtype=float)

    drhat = np.array([
        ct * dtheta * cp - st * sp_ * dphi,
        ct * dtheta * sp_ + st * cp * dphi,
        -st * dtheta,
    ], dtype=float)

    P = np.stack([s * l * rhat for s in s_list], axis=0).astype(float)   # (N,3)
    V = np.stack([s * l * drhat for s in s_list], axis=0).astype(float)  # (N,3)
    return P, V


def multiview_y_and_ydot(
    state_tan: np.ndarray,                 # (T,4) (theta,phi,dtheta,dphi)
    params: sp.SphericalPendulumParams,
    s_list: List[float],
    cameras: List[sp.OrthoCamera],
) -> Tuple[np.ndarray, np.ndarray]:
    T = state_tan.shape[0]
    N = len(s_list)
    Vn = len(cameras)
    m_raw = Vn * N * 2

    Y = np.zeros((T, m_raw), dtype=np.float64)
    Ydot = np.zeros((T, m_raw), dtype=np.float64)
    l = float(params.l)

    for k in range(T):
        theta, phi, dtheta, dphi = map(float, state_tan[k])
        Pw, Vw = rod_points_and_velocities_world(theta, phi, dtheta, dphi, l=l, s_list=s_list)

        per_cam_y = []
        per_cam_yd = []
        for cam in cameras:
            Xc = (cam.R_wc @ (Pw - cam.C_w).T).T      # (N,3)
            Vc = (cam.R_wc @ Vw.T).T                  # (N,3)

            uv = cam.scale * Xc[:, :2] + cam.offset   # (N,2)
            uvdot = cam.scale * Vc[:, :2]             # (N,2)

            per_cam_y.append(uv.reshape(-1))          # (2N,)
            per_cam_yd.append(uvdot.reshape(-1))      # (2N,)

        Y[k] = np.concatenate(per_cam_y, axis=0)
        Ydot[k] = np.concatenate(per_cam_yd, axis=0)

    return Y.astype(np.float32), Ydot.astype(np.float32)


def finite_difference_velocity(Y: np.ndarray, dt: float) -> np.ndarray:
    dY = np.zeros_like(Y)
    if Y.shape[0] < 3:
        return dY
    dY[1:-1] = (Y[2:] - Y[:-2]) / (2.0 * dt)
    dY[0] = (Y[1] - Y[0]) / dt
    dY[-1] = (Y[-1] - Y[-2]) / dt
    return dY


def build_x_from_y_ydot(Y: np.ndarray, Ydot: np.ndarray) -> np.ndarray:
    return np.concatenate([Y, Ydot], axis=1).astype(np.float32)


# ----------------------------
# True induced symplectic form on TS^2 (velocity coords)
# ----------------------------

def omega_TS2_matrix(theta: float, dphi: float, params: sp.SphericalPendulumParams) -> np.ndarray:
    m = float(params.m)
    l = float(params.l)
    st = np.sin(theta)
    ct = np.cos(theta)

    A = m * l * l
    B = m * l * l * (st * st)
    C = 2.0 * m * l * l * st * ct * dphi

    Ω = np.array([
        [0.0, -C,  A, 0.0],
        [C,  0.0, 0.0, B],
        [-A, 0.0, 0.0, 0.0],
        [0.0, -B, 0.0, 0.0],
    ], dtype=float)
    return Ω


def omega_pairing_TS2(z_base: np.ndarray, dzX: np.ndarray, dzY: np.ndarray, params: sp.SphericalPendulumParams) -> np.ndarray:
    T = z_base.shape[0]
    out = np.zeros((T,), dtype=np.float64)
    for k in range(T):
        theta = float(z_base[k, 0])
        dphi = float(z_base[k, 3])
        Ω = omega_TS2_matrix(theta, dphi, params)
        out[k] = float(dzX[k].T @ Ω @ dzY[k])
    return out


# ----------------------------
# Tangents via nearby trajectories
# ----------------------------

def sample_random_tangent_vector(
    rng: np.random.Generator,
    scale: Tuple[float, float, float, float] = (0.01, 0.01, 0.05, 0.05),
) -> np.ndarray:
    sc = np.asarray(scale, dtype=float)
    return (rng.normal(size=(4,)) * sc).astype(np.float64)


def central_difference_trajectory(z_plus: np.ndarray, z_minus: np.ndarray, eps: float) -> np.ndarray:
    return (z_plus - z_minus) / (2.0 * eps)


def secant_trajectory(z_neighbor: np.ndarray, z_base: np.ndarray) -> np.ndarray:
    return (z_neighbor - z_base)


# ----------------------------
# Learned pairing helper (batched over time)
# ----------------------------

def pairing_batch(
    model: nn.Module,
    x: torch.Tensor,     # (B,d) normalized, requires_grad=True inside
    xi: torch.Tensor,    # (B,d) normalized tangent
    eta: torch.Tensor,   # (B,d) normalized tangent
) -> torch.Tensor:
    """
    Compute s = xi^T (Dα - Dα^T) eta for a batch.
    """
    x = x.detach().requires_grad_(True)
    a = model(x)  # (B,d)
    B, d = a.shape

    cols_eta = []
    cols_xi = []
    for j in range(d):
        gj = torch.autograd.grad(
            outputs=a[:, j].sum(),
            inputs=x,
            create_graph=False,
            retain_graph=True,
            allow_unused=False,
        )[0]  # (B,d)
        cols_eta.append(torch.sum(gj * eta, dim=1))
        cols_xi.append(torch.sum(gj * xi, dim=1))

    Jeta = torch.stack(cols_eta, dim=1)  # (B,d)
    Jxi  = torch.stack(cols_xi,  dim=1)  # (B,d)
    return torch.sum(xi * Jeta, dim=1) - torch.sum(eta * Jxi, dim=1)


def learned_pairing_time_series(
    model: nn.Module,
    x: np.ndarray,          # (T,d) base points (UN-normalized)
    dxX: np.ndarray,        # (T,d) tangent (UN-normalized)
    dxY: np.ndarray,        # (T,d) tangent (UN-normalized)
    norm_mean: torch.Tensor,
    norm_std: torch.Tensor,
    device: torch.device,
) -> np.ndarray:
    """
    IMPORTANT: normalize both base points and tangents consistently.
      x_norm  = (x - mean) / std
      xi_norm = xi / std
      eta_norm= eta / std
    """
    x_t = torch.from_numpy(x.astype(np.float32)).to(device)
    xi_t = torch.from_numpy(dxX.astype(np.float32)).to(device)
    eta_t = torch.from_numpy(dxY.astype(np.float32)).to(device)

    # broadcastable (1,d)
    norm_mean = norm_mean.view(1, -1)
    norm_std  = norm_std.view(1, -1)

    x_n = (x_t - norm_mean) / norm_std
    xi_n = xi_t / norm_std
    eta_n = eta_t / norm_std

    model.eval()
    with torch.enable_grad():
        s = pairing_batch(model, x_n, xi_n, eta_n)

    return s.detach().cpu().numpy().astype(np.float64)


# ----------------------------
# Diagnostics
# ----------------------------

def invariance_metrics(s: np.ndarray, eps: float = 1e-12) -> Dict[str, float]:
    s = np.asarray(s, dtype=float)
    abs_drift = float(np.max(s) - np.min(s))
    std = float(np.std(s))
    rms = float(np.sqrt(np.mean(s * s)))
    # median-based "relative drift" can explode when median ~ 0; keep it but don't trust it alone
    rel_median = abs_drift / (abs(float(np.median(s))) + eps)
    rel_rms = abs_drift / (rms + eps)
    return {"abs_drift": abs_drift, "std": std, "rms": rms, "rel_median": rel_median, "rel_rms": rel_rms}


def random_lag_diffs(
    s: np.ndarray,
    rng: np.random.Generator,
    n_samples: int = 2000,
    lag_choices: Tuple[int, ...] = (4, 8, 16, 32, 64),
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Sample Δs = s[k+n]-s[k] plus (s0,s1) endpoints for scale-normalized scores.
    """
    s = np.asarray(s, dtype=np.float64)
    T = len(s)

    diffs = []
    s0_list = []
    s1_list = []

    for _ in range(int(n_samples)):
        k = int(rng.integers(0, max(1, T - 1)))
        feasible = [n for n in lag_choices if k + n < T]
        if not feasible:
            continue
        n = int(rng.choice(feasible))
        s0 = float(s[k])
        s1 = float(s[k + n])
        diffs.append(s1 - s0)
        s0_list.append(s0)
        s1_list.append(s1)

    return (
        np.asarray(diffs, dtype=np.float64),
        np.asarray(s0_list, dtype=np.float64),
        np.asarray(s1_list, dtype=np.float64),
    )


def lag_invariance_scores(
    s: np.ndarray,
    rng: np.random.Generator,
    n_samples: int,
    lag_choices: Tuple[int, ...],
    eps_scale: float,
) -> Dict[str, float]:
    diffs, s0, s1 = random_lag_diffs(s, rng=rng, n_samples=n_samples, lag_choices=lag_choices)
    if diffs.size == 0:
        return {
            "mse_abs": float("nan"),
            "mae_abs": float("nan"),
            "mse_scale": float("nan"),
            "mae_scale": float("nan"),
            "mse_rel_rms": float("nan"),
        }

    mse_abs = float(np.mean(diffs * diffs))
    mae_abs = float(np.mean(np.abs(diffs)))

    denom_mse = (s0 * s0) + (s1 * s1) + float(eps_scale)
    mse_scale = float(np.mean((diffs * diffs) / denom_mse))

    denom_mae = np.abs(s0) + np.abs(s1) + float(eps_scale)
    mae_scale = float(np.mean(np.abs(diffs) / denom_mae))

    s_rms = float(np.sqrt(np.mean(s * s)))
    mse_rel_rms = float(mse_abs / (s_rms * s_rms + 1e-30))

    return {
        "mse_abs": mse_abs,
        "mae_abs": mae_abs,
        "mse_scale": mse_scale,
        "mae_scale": mae_scale,
        "mse_rel_rms": mse_rel_rms,
    }


# ----------------------------
# NPZ invariance test (in-distribution)
# ----------------------------

def npz_invariance_test(
    model: nn.Module,
    npz_path: str,
    norm_mean: torch.Tensor,
    norm_std: torch.Tensor,
    device: torch.device,
    n_batches: int,
    batch_size: int,
    seed: int,
    eps_scale: float,
) -> dict:
    blob = dict(np.load(npz_path, allow_pickle=True))
    for k in ("X0", "XI0", "ETA0", "X1", "XI1", "ETA1"):
        if k not in blob:
            raise ValueError(f"NPZ missing key {k}; expected symplectic dataset npz.")

    X0 = blob["X0"].astype(np.float32)
    XI0 = blob["XI0"].astype(np.float32)
    ETA0 = blob["ETA0"].astype(np.float32)
    X1 = blob["X1"].astype(np.float32)
    XI1 = blob["XI1"].astype(np.float32)
    ETA1 = blob["ETA1"].astype(np.float32)

    N = X0.shape[0]
    rng = np.random.default_rng(seed)

    total = min(N, n_batches * batch_size)
    idx = rng.choice(N, size=total, replace=False if total <= N else True)

    norm_mean = norm_mean.view(1, -1)
    norm_std  = norm_std.view(1, -1)

    model.eval()

    s0_all = []
    s1_all = []
    diffs_all = []

    for b in range(0, total, batch_size):
        sl = slice(b, min(total, b + batch_size))
        ii = idx[sl]

        x0 = torch.from_numpy(X0[ii]).to(device)
        x1 = torch.from_numpy(X1[ii]).to(device)
        xi0 = torch.from_numpy(XI0[ii]).to(device)
        eta0 = torch.from_numpy(ETA0[ii]).to(device)
        xi1 = torch.from_numpy(XI1[ii]).to(device)
        eta1 = torch.from_numpy(ETA1[ii]).to(device)

        # Normalize base points
        x0n = (x0 - norm_mean) / norm_std
        x1n = (x1 - norm_mean) / norm_std

        # Normalize tangents consistently
        xi0n = xi0 / norm_std
        eta0n = eta0 / norm_std
        xi1n = xi1 / norm_std
        eta1n = eta1 / norm_std

        with torch.enable_grad():
            s0 = pairing_batch(model, x0n, xi0n, eta0n)
            s1 = pairing_batch(model, x1n, xi1n, eta1n)

        s0_np = s0.detach().cpu().numpy().astype(np.float64)
        s1_np = s1.detach().cpu().numpy().astype(np.float64)
        diffs = (s0_np - s1_np)

        s0_all.append(s0_np)
        s1_all.append(s1_np)
        diffs_all.append(diffs)

    s0_all = np.concatenate(s0_all, axis=0)
    s1_all = np.concatenate(s1_all, axis=0)
    diffs_all = np.concatenate(diffs_all, axis=0)

    mse_abs = float(np.mean(diffs_all ** 2))
    mae_abs = float(np.mean(np.abs(diffs_all)))

    denom_mse = (s0_all * s0_all) + (s1_all * s1_all) + eps_scale
    mse_scale = float(np.mean((diffs_all ** 2) / denom_mse))

    denom_mae = np.abs(s0_all) + np.abs(s1_all) + eps_scale
    mae_scale = float(np.mean(np.abs(diffs_all) / denom_mae))

    s_mid = 0.5 * (s0_all + s1_all)
    return {
        "npz_n": int(diffs_all.size),
        "npz_mse_abs": mse_abs,
        "npz_mae_abs": mae_abs,
        "npz_mse_scale": mse_scale,
        "npz_mae_scale": mae_scale,
        "npz_s_std": float(np.std(s_mid)),
        "npz_s_rms": float(np.sqrt(np.mean(s_mid ** 2))),
    }


# ----------------------------
# Main
# ----------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, default="symplectic_model.pt")
    ap.add_argument("--npz", type=str, default="", help="Optional: evaluate invariance directly on this training NPZ")
    ap.add_argument("--t_final", type=float, default=12.0)
    ap.add_argument("--dt", type=float, default=None)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--n_trials", type=int, default=10)

    ap.add_argument("--tangent_method", type=str, default="central", choices=["central", "secant"],
                    help="central: (x+ - x-)/(2eps); secant: (x_neighbor - x_base).")
    ap.add_argument("--eps", type=float, default=1e-4, help="Only used for tangent_method=central.")
    ap.add_argument("--tangent_scale", type=float, nargs=4, default=(0.01, 0.01, 0.05, 0.05),
                    help="Stddev for random tangent coefficients in (theta,phi,dtheta,dphi).")

    ap.add_argument("--use_fd_ydot", action="store_true",
                    help="Construct x=(y,ydot) with ydot from finite differences on y (and add meta noise_std).")

    ap.add_argument("--lag_samples", type=int, default=2000)
    ap.add_argument("--lag_choices", type=int, nargs="*", default=[4, 8, 16, 32, 64])
    ap.add_argument("--eps_scale", type=float, default=1e-6,
                    help="Epsilon used in scale-invariant invariance metric; should match training.")

    ap.add_argument("--npz_batches", type=int, default=5)
    ap.add_argument("--npz_batch_size", type=int, default=256)

    ap.add_argument("--plot_one", action="store_true")
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--save", type=str, default="")
    args = ap.parse_args()

    if not os.path.exists(args.ckpt):
        raise FileNotFoundError(f"Checkpoint not found: {args.ckpt}")

    device = torch.device(args.device)

    ckpt = torch.load(args.ckpt, map_location="cpu")
    if not isinstance(ckpt, dict) or "model_state_dict" not in ckpt:
        raise ValueError("Checkpoint format not recognized.")

    meta = ckpt.get("meta", {})
    if isinstance(meta, str):
        try:
            meta = json.loads(meta)
        except Exception:
            meta = {}
    if not isinstance(meta, dict):
        meta = {}

    print("Checkpoint path:", args.ckpt)
    print("Checkpoint data_path:", ckpt.get("data_path", "<missing>"))
    print("Checkpoint seed:", ckpt.get("seed", "<missing>"))
    print("Checkpoint best_val_inv:", ckpt.get("best_val_inv", "<missing>"))
    print("Meta keys:", sorted(list(meta.keys())))

    d = int(ckpt.get("d", 0))
    width = int(ckpt.get("width", 256))
    depth = int(ckpt.get("depth", 4))
    dropout = float(ckpt.get("dropout", 0.0))
    if d <= 0:
        raise ValueError("Checkpoint missing valid 'd'.")

    model = AlphaMLP(d=d, width=width, depth=depth, dropout=dropout)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()

    norm_mean = ckpt.get("normalizer_mean", None)
    norm_std = ckpt.get("normalizer_std", None)
    if norm_mean is None or norm_std is None:
        raise ValueError("Checkpoint missing normalizer_mean/normalizer_std.")
    norm_mean_t = torch.as_tensor(norm_mean, dtype=torch.float32, device=device).view(1, -1)
    norm_std_t = torch.as_tensor(norm_std, dtype=torch.float32, device=device).view(1, -1)

    # Optional in-distribution check
    if args.npz:
        if not os.path.exists(args.npz):
            raise FileNotFoundError(f"NPZ not found: {args.npz}")
        print("\n[NPZ invariance test] evaluating on training-distribution samples...")
        npz_stats = npz_invariance_test(
            model=model,
            npz_path=args.npz,
            norm_mean=norm_mean_t,
            norm_std=norm_std_t,
            device=device,
            n_batches=int(args.npz_batches),
            batch_size=int(args.npz_batch_size),
            seed=int(args.seed + 123),
            eps_scale=float(args.eps_scale),
        )
        print("  npz_n         :", npz_stats["npz_n"])
        print("  npz_mse_abs   :", f"{npz_stats['npz_mse_abs']:.6g}")
        print("  npz_mae_abs   :", f"{npz_stats['npz_mae_abs']:.6g}")
        print("  npz_mse_scale :", f"{npz_stats['npz_mse_scale']:.6g}   <-- compare to best_val_inv")
        print("  npz_mae_scale :", f"{npz_stats['npz_mae_scale']:.6g}")
        print("  npz_s_std     :", f"{npz_stats['npz_s_std']:.6g}")
        print("  npz_s_rms     :", f"{npz_stats['npz_s_rms']:.6g}")

    cameras = build_cameras_from_meta(meta)

    # evaluation params (exp0 if multi)
    if meta.get("multi_experiment", False) and "experiments" in meta and len(meta["experiments"]) > 0:
        e0 = meta["experiments"][0]
        params = sp.SphericalPendulumParams(
            m=float(e0.get("m", 1.0)),
            l=float(e0.get("l", 1.0)),
            g=float(e0.get("g", meta.get("g_fixed", 9.81))),
        )
        print(f"\nUsing experiment 0 params: m={params.m}, l={params.l}, g={params.g}")
    else:
        params = sp.SphericalPendulumParams(
            m=float(meta.get("m", 1.0)),
            l=float(meta.get("l", 1.0)),
            g=float(meta.get("g", 9.81)),
        )
        print(f"\nUsing params: m={params.m}, l={params.l}, g={params.g}")

    s_list = marker_s_list_for_params_from_meta(meta, params)
    if d == 24:
        print("Marker parameterization:", meta.get("marker_parameterization", "fractional_s_list"))
        print("Effective s_list:", s_list)
    else:
        print("Using idealized 4D state representation for trajectory diagnostics.")

    dt = float(args.dt) if args.dt is not None else float(meta.get("dt", 0.02))
    t_span = (0.0, float(args.t_final))

    rng = np.random.default_rng(args.seed)
    eps = float(args.eps)
    tan_scale = tuple(float(x) for x in args.tangent_scale)
    lag_choices = tuple(int(x) for x in args.lag_choices)

    noise_std_meta = float(meta.get("noise_std", 0.0))

    metrics_net = []
    metrics_true = []
    lag_net = []
    lag_true = []
    corr_list = []

    for trial in range(int(args.n_trials)):
        # base IC in canonical coords
        x0_cot = sp.sample_initial_condition(rng)
        t, state_cot = sp.simulate_spherical_pendulum(x0_cot, t_span=t_span, dt=dt, params=params)
        z_base = canonical_to_velocity(state_cot, params)  # (T,4)

        # two random tangents at t=0 in TS^2 velocity coords
        X0 = sample_random_tangent_vector(rng, scale=tan_scale)
        Y0 = sample_random_tangent_vector(rng, scale=tan_scale)
        z0 = z_base[0].copy()

        if args.tangent_method == "central":
            zX_plus = clip_wrap_TS2(z0 + eps * X0)
            zX_minus = clip_wrap_TS2(z0 - eps * X0)
            zY_plus = clip_wrap_TS2(z0 + eps * Y0)
            zY_minus = clip_wrap_TS2(z0 - eps * Y0)

            xX_plus_cot = velocity_to_canonical(zX_plus, params)
            xX_minus_cot = velocity_to_canonical(zX_minus, params)
            xY_plus_cot = velocity_to_canonical(zY_plus, params)
            xY_minus_cot = velocity_to_canonical(zY_minus, params)

            _, state_Xp = sp.simulate_spherical_pendulum(xX_plus_cot, t_span=t_span, dt=dt, params=params)
            _, state_Xm = sp.simulate_spherical_pendulum(xX_minus_cot, t_span=t_span, dt=dt, params=params)
            _, state_Yp = sp.simulate_spherical_pendulum(xY_plus_cot, t_span=t_span, dt=dt, params=params)
            _, state_Ym = sp.simulate_spherical_pendulum(xY_minus_cot, t_span=t_span, dt=dt, params=params)

            z_Xp = canonical_to_velocity(state_Xp, params)
            z_Xm = canonical_to_velocity(state_Xm, params)
            z_Yp = canonical_to_velocity(state_Yp, params)
            z_Ym = canonical_to_velocity(state_Ym, params)

            dZ_X = central_difference_trajectory(z_Xp, z_Xm, eps=eps)
            dZ_Y = central_difference_trajectory(z_Yp, z_Ym, eps=eps)

        else:  # secant
            zX_nb = clip_wrap_TS2(z0 + X0)
            zY_nb = clip_wrap_TS2(z0 + Y0)

            xX_nb_cot = velocity_to_canonical(zX_nb, params)
            xY_nb_cot = velocity_to_canonical(zY_nb, params)

            _, state_Xn = sp.simulate_spherical_pendulum(xX_nb_cot, t_span=t_span, dt=dt, params=params)
            _, state_Yn = sp.simulate_spherical_pendulum(xY_nb_cot, t_span=t_span, dt=dt, params=params)

            z_Xn = canonical_to_velocity(state_Xn, params)
            z_Yn = canonical_to_velocity(state_Yn, params)

            dZ_X = secant_trajectory(z_Xn, z_base)
            dZ_Y = secant_trajectory(z_Yn, z_base)

        # True pairing in TS^2 coords
        S_true = omega_pairing_TS2(z_base, dZ_X, dZ_Y, params=params)

        # measurement trajectories (analytic y, ydot)
                # ------------------------------------------------------------
        # Build test representation to match the checkpoint input space
        # ------------------------------------------------------------
        if d == 4:
            # Idealized representation: x = (theta, phi, dtheta, dphi)
            X_base = z_base.astype(np.float32)
            dX_X = dZ_X.astype(np.float32)
            dX_Y = dZ_Y.astype(np.float32)

        elif d == 24:
            # Old multiview measurement representation
            Y_base, Ydot_base_analytic = multiview_y_and_ydot(z_base, params, s_list=s_list, cameras=cameras)
            Y_Xp,   Ydot_Xp_analytic   = multiview_y_and_ydot(z_Xp,   params, s_list=s_list, cameras=cameras)
            Y_Xm,   Ydot_Xm_analytic   = multiview_y_and_ydot(z_Xm,   params, s_list=s_list, cameras=cameras)
            Y_Yp,   Ydot_Yp_analytic   = multiview_y_and_ydot(z_Yp,   params, s_list=s_list, cameras=cameras)
            Y_Ym,   Ydot_Ym_analytic   = multiview_y_and_ydot(z_Ym,   params, s_list=s_list, cameras=cameras)

            if args.use_fd_ydot:
                noise_std = float(meta.get("noise_std", 0.0))
                if noise_std > 0.0:
                    Y_base = (Y_base + rng.normal(scale=noise_std, size=Y_base.shape)).astype(np.float32)
                    Y_Xp   = (Y_Xp   + rng.normal(scale=noise_std, size=Y_Xp.shape)).astype(np.float32)
                    Y_Xm   = (Y_Xm   + rng.normal(scale=noise_std, size=Y_Xm.shape)).astype(np.float32)
                    Y_Yp   = (Y_Yp   + rng.normal(scale=noise_std, size=Y_Yp.shape)).astype(np.float32)
                    Y_Ym   = (Y_Ym   + rng.normal(scale=noise_std, size=Y_Ym.shape)).astype(np.float32)

                Ydot_base = finite_difference_velocity(Y_base, dt=dt).astype(np.float32)
                Ydot_Xp   = finite_difference_velocity(Y_Xp,   dt=dt).astype(np.float32)
                Ydot_Xm   = finite_difference_velocity(Y_Xm,   dt=dt).astype(np.float32)
                Ydot_Yp   = finite_difference_velocity(Y_Yp,   dt=dt).astype(np.float32)
                Ydot_Ym   = finite_difference_velocity(Y_Ym,   dt=dt).astype(np.float32)
            else:
                Ydot_base = Ydot_base_analytic
                Ydot_Xp   = Ydot_Xp_analytic
                Ydot_Xm   = Ydot_Xm_analytic
                Ydot_Yp   = Ydot_Yp_analytic
                Ydot_Ym   = Ydot_Ym_analytic

            X_base = build_x_from_y_ydot(Y_base, Ydot_base)
            X_Xp   = build_x_from_y_ydot(Y_Xp,   Ydot_Xp)
            X_Xm   = build_x_from_y_ydot(Y_Xm,   Ydot_Xm)
            X_Yp   = build_x_from_y_ydot(Y_Yp,   Ydot_Yp)
            X_Ym   = build_x_from_y_ydot(Y_Ym,   Ydot_Ym)

            dX_X = central_difference_trajectory(X_Xp, X_Xm, eps=eps)
            dX_Y = central_difference_trajectory(X_Yp, X_Ym, eps=eps)

        else:
            raise ValueError(
                f"Unsupported checkpoint input dimension d={d}. "
                f"Expected either d=4 (idealized state representation) or d=24 (multiview measurement representation)."
            )

        if X_base.shape[1] != d:
            raise ValueError(
                f"Model expects d={d}, but built X has dim {X_base.shape[1]}."
            )

        # Learned pairing time series
        S_net = learned_pairing_time_series(
            model=model,
            x=X_base,
            dxX=dX_X,
            dxY=dX_Y,
            norm_mean=norm_mean_t,
            norm_std=norm_std_t,
            device=device,
        )

        m_net = invariance_metrics(S_net)
        m_true = invariance_metrics(S_true)

        lag_net_i = lag_invariance_scores(S_net, rng=rng, n_samples=args.lag_samples, lag_choices=lag_choices, eps_scale=float(args.eps_scale))
        lag_true_i = lag_invariance_scores(S_true, rng=rng, n_samples=args.lag_samples, lag_choices=lag_choices, eps_scale=float(args.eps_scale))

        corr = float(np.corrcoef(S_true, S_net)[0, 1])
        corr_list.append(corr)

        metrics_net.append(m_net)
        metrics_true.append(m_true)
        lag_net.append(lag_net_i)
        lag_true.append(lag_true_i)

        print(
            f"[trial {trial+1:02d}/{int(args.n_trials)}] "
            f"net(abs={m_net['abs_drift']:.3g}, std={m_net['std']:.3g}, rms={m_net['rms']:.3g}, relRMS={m_net['rel_rms']:.3g}, "
            f"lagMSE_abs={lag_net_i['mse_abs']:.3g}, lagMAE_abs={lag_net_i['mae_abs']:.3g}, "
            f"lagMSE_sc={lag_net_i['mse_scale']:.3g}, lagMAE_sc={lag_net_i['mae_scale']:.3g}, "
            f"mse_rel={lag_net_i['mse_rel_rms']:.3g}) | "
            f"true(abs={m_true['abs_drift']:.3g}, std={m_true['std']:.3g}, rms={m_true['rms']:.3g}, relRMS={m_true['rel_rms']:.3g}, "
            f"lagMSE_abs={lag_true_i['mse_abs']:.3g}, lagMAE_abs={lag_true_i['mae_abs']:.3g}, "
            f"lagMSE_sc={lag_true_i['mse_scale']:.3g}, lagMAE_sc={lag_true_i['mae_scale']:.3g}, "
            f"mse_rel={lag_true_i['mse_rel_rms']:.3g}) | corr={corr:.3g}"
        )

        if args.plot_one and trial == 0:
            plt.figure()
            plt.plot(t, S_true, label=r"$s_{\mathrm{true}}(t)$")
            plt.plot(t, S_net, label=r"$s_{\theta}(t)$")
            plt.xlabel("time t")
            plt.ylabel("pairing")
            plt.title(f"trial 0 | tangent_method={args.tangent_method} | use_fd_ydot={bool(args.use_fd_ydot)}")
            plt.grid(True)
            plt.legend()

    def agg(vals: List[float]) -> Tuple[float, float]:
        v = np.asarray(vals, dtype=float)
        return float(np.mean(v)), float(np.std(v))

    net_abs_mean, net_abs_std = agg([m["abs_drift"] for m in metrics_net])
    net_std_mean, net_std_std = agg([m["std"] for m in metrics_net])
    net_rms_mean, net_rms_std = agg([m["rms"] for m in metrics_net])
    net_relrms_mean, net_relrms_std = agg([m["rel_rms"] for m in metrics_net])

    net_mse_abs_mean, net_mse_abs_std = agg([m["mse_abs"] for m in lag_net])
    net_mse_sc_mean, net_mse_sc_std = agg([m["mse_scale"] for m in lag_net])
    net_mse_rel_mean, net_mse_rel_std = agg([m["mse_rel_rms"] for m in lag_net])

    true_abs_mean, true_abs_std = agg([m["abs_drift"] for m in metrics_true])
    true_std_mean, true_std_std = agg([m["std"] for m in metrics_true])
    true_rms_mean, true_rms_std = agg([m["rms"] for m in metrics_true])
    true_relrms_mean, true_relrms_std = agg([m["rel_rms"] for m in metrics_true])

    corr_mean, corr_std = agg(corr_list)

    print("\nSummary over trials:")
    print(f"  tangent_method = {args.tangent_method}")
    print(f"  use_fd_ydot    = {bool(args.use_fd_ydot)}")
    print(f"  eps_scale      = {float(args.eps_scale):.3g}")
    print(f"  net abs_drift  : mean={net_abs_mean:.4g}, std={net_abs_std:.4g}")
    print(f"  net std        : mean={net_std_mean:.4g}, std={net_std_std:.4g}")
    print(f"  net rms        : mean={net_rms_mean:.4g}, std={net_rms_std:.4g}")
    print(f"  net relRMSdrift: mean={net_relrms_mean:.4g}, std={net_relrms_std:.4g}")
    print(f"  net lag MSE_abs: mean={net_mse_abs_mean:.4g}, std={net_mse_abs_std:.4g}")
    print(f"  net lag MSE_sc : mean={net_mse_sc_mean:.4g}, std={net_mse_sc_std:.4g}")
    print(f"  net mse_rel    : mean={net_mse_rel_mean:.4g}, std={net_mse_rel_std:.4g}")
    print(f"  true abs_drift : mean={true_abs_mean:.4g}, std={true_abs_std:.4g}")
    print(f"  true std       : mean={true_std_mean:.4g}, std={true_std_std:.4g}")
    print(f"  true rms       : mean={true_rms_mean:.4g}, std={true_rms_std:.4g}")
    print(f"  true relRMSdrift: mean={true_relrms_mean:.4g}, std={true_relrms_std:.4g}")
    print(f"  corr(true,net) : mean={corr_mean:.4g}, std={corr_std:.4g}")

    if args.save:
        plt.savefig(args.save, dpi=200)
        print(f"Saved plot to: {args.save}")

    if args.show or not args.save:
        plt.show()


if __name__ == "__main__":
    main()