"""
test_integrator_rollout.py

Roll out a learned one-step measurement-space integrator F_theta and compare against
"exact" spherical pendulum dynamics projected to measurement space.

Also roll out a projection-corrected variant:
    y_{k+1} = Proj_{I_theta = C_k}( F_theta(y_k, ydot_k) )
with C_k = I_theta(y_k, ydot_k).

Notes:
- F_theta checkpoint (integrator_model.pt) predicts *normalized* y_next, so we unnormalize.
- I_theta checkpoint (invariant_model.pt) expects features of dimension m_inv (often 2*m_raw).
- Projection solves scalar constraint g(z)=I([z,(z-y_k)/h]) - C_k = 0 via a few gradient-based steps.

Usage:
  python test_integrator_rollout.py \
      --integrator_ckpt integrator_model.pt \
      --invariant_ckpt invariant_model.pt \
      --t_final 20.0 --dt 0.02 --seed 0 --noise_std 0.0 \
      --plot_dims 0,1,2 \
      --proj_iters 3 --proj_step_scale 1.0 \
      --save rollout.png

"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

# Used for "exact" dynamics + camera/measurement utilities
import Spherical_pendulum_data_collection as sp


# -----------------------------
# Models (must match training)
# -----------------------------

class IntegratorMLP(nn.Module):
    """Matches Integrator_network.py: forward(y, ydot) -> y_next (normalized)."""
    def __init__(self, m: int, hidden: List[int], dropout: float = 0.0):
        super().__init__()
        if len(hidden) < 1:
            raise ValueError("hidden must be non-empty")
        layers: List[nn.Module] = []
        in_dim = 2 * m
        for h in hidden:
            layers.append(nn.Linear(in_dim, h))
            layers.append(nn.SiLU())
            if dropout and dropout > 0:
                layers.append(nn.Dropout(dropout))
            in_dim = h
        layers.append(nn.Linear(in_dim, m))
        self.net = nn.Sequential(*layers)

    def forward(self, y: torch.Tensor, ydot: torch.Tensor) -> torch.Tensor:
        x = torch.cat([y, ydot], dim=1)
        return self.net(x)


class InvariantMLP(nn.Module):
    """Matches network.py / Testing_network.py: forward(x)-> scalar."""
    def __init__(self, m: int, width: int = 256, depth: int = 4, dropout: float = 0.0):
        super().__init__()
        if depth < 2:
            raise ValueError("depth must be >= 2")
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


# -----------------------------
# Cameras + measurements
# -----------------------------

def build_cameras_from_meta(meta: dict) -> List[sp.OrthoCamera]:
    cams = meta.get("cameras", None)
    if cams is None or (not isinstance(cams, list)) or len(cams) == 0:
        raise RuntimeError(
            "Checkpoint meta does not include a valid 'cameras' list. "
            "Regenerate dataset with camera metadata and retrain."
        )
    out: List[sp.OrthoCamera] = []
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


def multiview_measurements(
    state: np.ndarray,
    params: sp.SphericalPendulumParams,
    s_list: List[float],
    cameras: List[sp.OrthoCamera],
    noise_std: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Return Y_raw of shape (T, m_raw) where m_raw = 2*N_points*V."""
    points_w = sp.trajectory_points_world(state, l=params.l, s_list=s_list)  # (T,N,3)
    per_cam = []
    for cam in cameras:
        y_img = sp.project_trajectory(points_w, cam, noise_std=noise_std, rng=rng)  # (T,N,2)
        T, N, _ = y_img.shape
        per_cam.append(y_img.reshape(T, 2 * N))
    Y_raw = np.concatenate(per_cam, axis=1)
    return Y_raw


def finite_difference_velocity(Y: np.ndarray, dt: float) -> np.ndarray:
    """Central interior, one-sided endpoints."""
    dY = np.zeros_like(Y)
    if Y.shape[0] < 3:
        return dY
    dY[1:-1] = (Y[2:] - Y[:-2]) / (2.0 * dt)
    dY[0] = (Y[1] - Y[0]) / dt
    dY[-1] = (Y[-1] - Y[-2]) / dt
    return dY


# -----------------------------
# Loading checkpoints
# -----------------------------

@dataclass
class IntegratorBundle:
    model: IntegratorMLP
    m: int
    y_mean: torch.Tensor
    y_std: torch.Tensor
    ydot_mean: torch.Tensor
    ydot_std: torch.Tensor
    meta: dict


@dataclass
class InvariantBundle:
    model: InvariantMLP
    m: int
    norm_mean: Optional[torch.Tensor]
    norm_std: Optional[torch.Tensor]
    meta: dict


def load_integrator(ckpt_path: str, device: torch.device) -> IntegratorBundle:
    ckpt = torch.load(ckpt_path, map_location="cpu")
    if not isinstance(ckpt, dict) or "model_state_dict" not in ckpt:
        raise ValueError("Integrator checkpoint format not recognized.")

    m = int(ckpt["m"])
    hidden = list(map(int, ckpt.get("hidden", [256, 256, 256])))
    dropout = float(ckpt.get("dropout", 0.0))

    model = IntegratorMLP(m=m, hidden=hidden, dropout=dropout)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()

    y_mean = torch.as_tensor(ckpt["normalizer_y_mean"], dtype=torch.float32, device=device).view(1, -1)
    y_std = torch.as_tensor(ckpt["normalizer_y_std"], dtype=torch.float32, device=device).view(1, -1)
    ydot_mean = torch.as_tensor(ckpt["normalizer_ydot_mean"], dtype=torch.float32, device=device).view(1, -1)
    ydot_std = torch.as_tensor(ckpt["normalizer_ydot_std"], dtype=torch.float32, device=device).view(1, -1)

    meta = ckpt.get("meta", {})
    if isinstance(meta, str):
        try:
            meta = json.loads(meta)
        except Exception:
            meta = {}

    return IntegratorBundle(
        model=model,
        m=m,
        y_mean=y_mean, y_std=y_std,
        ydot_mean=ydot_mean, ydot_std=ydot_std,
        meta=meta,
    )


def load_invariant(ckpt_path: str, device: torch.device) -> InvariantBundle:
    ckpt = torch.load(ckpt_path, map_location="cpu")
    if not isinstance(ckpt, dict) or "model_state_dict" not in ckpt:
        raise ValueError("Invariant checkpoint format not recognized.")

    m = int(ckpt["m"])
    width = int(ckpt.get("width", 256))
    depth = int(ckpt.get("depth", 4))
    dropout = float(ckpt.get("dropout", 0.0))

    model = InvariantMLP(m=m, width=width, depth=depth, dropout=dropout)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()

    norm_mean = ckpt.get("normalizer_mean", None)
    norm_std = ckpt.get("normalizer_std", None)
    if norm_mean is not None and norm_std is not None:
        norm_mean_t = torch.as_tensor(norm_mean, dtype=torch.float32, device=device).view(1, -1)
        norm_std_t = torch.as_tensor(norm_std, dtype=torch.float32, device=device).view(1, -1)
    else:
        norm_mean_t = None
        norm_std_t = None

    meta = ckpt.get("meta", {})
    if isinstance(meta, str):
        try:
            meta = json.loads(meta)
        except Exception:
            meta = {}

    return InvariantBundle(
        model=model,
        m=m,
        norm_mean=norm_mean_t,
        norm_std=norm_std_t,
        meta=meta,
    )


# -----------------------------
# Core rollout + projection
# -----------------------------

@torch.no_grad()
def integrator_step(
    integ: IntegratorBundle,
    y_k: torch.Tensor,         # (1,m_raw)
    ydot_k: torch.Tensor,      # (1,m_raw)
) -> torch.Tensor:
    """Return y_{k+1} in *raw* units (unnormalized)."""
    y_n = (y_k - integ.y_mean) / integ.y_std
    ydot_n = (ydot_k - integ.ydot_mean) / integ.ydot_std
    y_next_n = integ.model(y_n, ydot_n)
    y_next = y_next_n * integ.y_std + integ.y_mean
    return y_next


def invariant_eval(
    inv: InvariantBundle,
    x: torch.Tensor,           # (1,m_inv)
) -> torch.Tensor:
    """Return scalar I(x) without gauge-fixing, using checkpoint normalization if present."""
    if inv.norm_mean is not None and inv.norm_std is not None:
        x = (x - inv.norm_mean) / inv.norm_std
    return inv.model(x)


def project_to_energy_level(
    inv: InvariantBundle,
    y_prev: torch.Tensor,      # (1,m_raw)  y_{k-1}
    y_k: torch.Tensor,         # (1,m_raw)  y_k
    y_next: torch.Tensor,      # (1,m_raw)  initial prediction for y_{k+1}
    dt: float,
    C_target: torch.Tensor,    # (1,) target invariant value computed with SAME feature rule
    iters: int = 3,
    step_scale: float = 1.0,
    eps: float = 1e-10,
) -> torch.Tensor:
    """
    Project y_next onto the level set defined by inv.m:

    - If inv.m == m_raw: enforce I(y_next) = C_target.
    - If inv.m == 2*m_raw: enforce I([y_next, ydot_next]) = C_target,
      where we define ydot_next causally as backward difference:
          ydot_next = (y_next - y_k)/dt

    IMPORTANT: C_target must be computed using the same feature definition.
    """
    z = y_next.clone()
    m_raw = z.shape[1]

    for _ in range(max(0, iters)):
        z.requires_grad_(True)

        if inv.m == m_raw:
            x = z
        elif inv.m == 2 * m_raw:
            ydot_next = (z - y_k) / dt
            x = torch.cat([z, ydot_next], dim=1)
        else:
            raise ValueError(f"Invariant input dim inv.m={inv.m} incompatible with m_raw={m_raw}")

        I = invariant_eval(inv, x)        # (1,)
        g = I - C_target                 # (1,)

        grad_x = torch.autograd.grad(I.sum(), x, create_graph=False)[0]

        if inv.m == m_raw:
            grad_g = grad_x              # dI/dy
        else:
            dI_dy = grad_x[:, :m_raw]
            dI_dydot = grad_x[:, m_raw:]
            # x(z) = [z, (z - y_k)/dt]  =>  d/dz = dI/dy + (1/dt)dI/dydot
            grad_g = dI_dy + (1.0 / dt) * dI_dydot

        denom = (grad_g * grad_g).sum(dim=1, keepdim=True) + eps
        z = (z - step_scale * (g.view(1, 1) / denom) * grad_g).detach()

    return z



def rollout_models(
    integ: IntegratorBundle,
    inv: Optional[InvariantBundle],
    y0: np.ndarray,
    ydot0: np.ndarray,
    dt: float,
    n_steps: int,
    proj: bool,
    proj_iters: int,
    proj_step_scale: float,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Roll out:
      - plain: y_{k+1} = F_theta(y_k, ydot_k)
      - proj : y_{k+1} = projection( F_theta(...) ) onto energy level C_k

    Returns:
      Y: (n_steps+1, m_raw)
      I: (n_steps+1,) invariant values along rollout (if inv provided else nan)
    """
    m_raw = y0.shape[0]

    Y = np.zeros((n_steps + 1, m_raw), dtype=np.float64)
    Ivals = np.full((n_steps + 1,), np.nan, dtype=np.float64)

    Y[0] = y0

    y_k = torch.from_numpy(y0.astype(np.float32)).to(device).view(1, -1)
    ydot_k = torch.from_numpy(ydot0.astype(np.float32)).to(device).view(1, -1)

    # invariant at k=0
    if inv is not None:
        with torch.no_grad():
            x0 = torch.cat([y_k, ydot_k], dim=1)
            I0 = invariant_eval(inv, x0).detach().cpu().numpy().ravel()[0]
        Ivals[0] = float(I0)

    for k in range(n_steps):
        # Predict next position
        y_next = integrator_step(integ, y_k, ydot_k)  # (1,m_raw)

        if proj:
            if inv is None:
                raise RuntimeError("Projection requested but no invariant model was provided.")

            # target energy level = I(y_k, ydot_k)
            with torch.no_grad():
                xk = torch.cat([y_k, ydot_k], dim=1)
                Ck = invariant_eval(inv, xk).detach()  # (1,)

            # project y_next so that I([y_next, (y_next-y_k)/dt]) == Ck
            y_next = project_to_energy_level(
                inv=inv,
                y_k=y_k,
                y_next=y_next,
                dt=dt,
                C_target=Ck,
                iters=proj_iters,
                step_scale=proj_step_scale,
            )

        # update velocity proxy for next step (simple forward difference)
        ydot_next = (y_next - y_k) / dt

        # store
        Y[k + 1] = y_next.detach().cpu().numpy().reshape(-1)

        if inv is not None:
            with torch.no_grad():
                xnext = torch.cat([y_next, ydot_next], dim=1)
                Inext = invariant_eval(inv, xnext).detach().cpu().numpy().ravel()[0]
            Ivals[k + 1] = float(Inext)

        # advance
        y_k = y_next.detach()
        ydot_k = ydot_next.detach()

    return Y, Ivals

def build_features_matching_checkpoint(Y_raw: np.ndarray, dt: float, m_expected: int) -> np.ndarray:
    """
    Mirrors Testing_network.py behavior:
      - if checkpoint expects m_raw, return Y_raw
      - if expects 2*m_raw, return [Y_raw, finite-difference Ydot]
    """
    m_raw = Y_raw.shape[1]
    if m_expected == m_raw:
        return Y_raw
    if m_expected == 2 * m_raw:
        Ydot = finite_difference_velocity(Y_raw, dt=dt)
        return np.concatenate([Y_raw, Ydot], axis=1)
    raise ValueError(f"Cannot match features: m_expected={m_expected}, m_raw={m_raw}")

def eval_invariant_over_trajectory(inv: InvariantBundle, Y_raw: np.ndarray, dt: float, device: torch.device) -> np.ndarray:
    m_raw = Y_raw.shape[1]
    if inv.m == m_raw:
        Y_feat = Y_raw
    elif inv.m == 2 * m_raw:
        Ydot = finite_difference_velocity(Y_raw, dt=dt)
        Y_feat = np.concatenate([Y_raw, Ydot], axis=1)
    else:
        raise ValueError(f"inv.m={inv.m} incompatible with m_raw={m_raw}")

    x = torch.from_numpy(Y_feat.astype(np.float32)).to(device)
    if inv.norm_mean is not None and inv.norm_std is not None:
        x = (x - inv.norm_mean) / inv.norm_std
    with torch.no_grad():
        return inv.model(x).detach().cpu().numpy().reshape(-1)



# -----------------------------
# Main
# -----------------------------

def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--integrator_ckpt", type=str, default="integrator_model.pt")
    ap.add_argument("--invariant_ckpt", type=str, default="invariant_model.pt")

    ap.add_argument("--t_final", type=float, default=20.0)
    ap.add_argument("--dt", type=float, default=None, help="If None, uses dt from integrator ckpt meta if present.")
    ap.add_argument("--noise_std", type=float, default=None, help="If None, uses noise_std from meta if present.")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")

    ap.add_argument("--plot_dims", type=str, default="0,1", help="Comma-separated measurement coordinates to plot.")
    ap.add_argument("--plot_invariant", action="store_true", help="Also plot I_theta(t) for exact and learned rollouts.")
    ap.add_argument("--save", type=str, default="", help="If set, save figure to this path.")
    ap.add_argument("--no_plot", action="store_true", help="Show interactively.")

    # Projection controls
    ap.add_argument("--no_projection", action="store_true", help="Disable projection-corrected rollout.")
    ap.add_argument("--proj_iters", type=int, default=3)
    ap.add_argument("--proj_step_scale", type=float, default=1.0)

    # Debug/progress
    ap.add_argument("--progress_every", type=int, default=200, help="Print progress every N rollout steps (0 disables).")

    args = ap.parse_args()

    if not os.path.exists(args.integrator_ckpt):
        raise FileNotFoundError(f"Integrator checkpoint not found: {args.integrator_ckpt}")
    if not os.path.exists(args.invariant_ckpt):
        raise FileNotFoundError(f"Invariant checkpoint not found: {args.invariant_ckpt}")

    device = torch.device(args.device)
    rng = np.random.default_rng(args.seed)

    print(f"[INFO] device = {device}")
    print("[INFO] Loading models...")

    # Load models
    integ = load_integrator(args.integrator_ckpt, device=device)
    inv = load_invariant(args.invariant_ckpt, device=device)

    print(f"[INFO] Integrator m_raw = {integ.m}")
    print(f"[INFO] Invariant  m     = {inv.m}")

    # Force CUDA + cuBLAS initialization early (eliminates cuBLAS warning in most cases)
    if device.type == "cuda":
        print("[INFO] Warming up CUDA/cuBLAS...")
        with torch.no_grad():
            dummy = torch.zeros(1, integ.m, device=device)
            _ = integ.model(dummy, dummy)  # Linear => cuBLAS
        torch.cuda.synchronize()

    # Pull meta (prefer integrator meta for dt/noise/params if present)
    meta_i = integ.meta if isinstance(integ.meta, dict) else {}
    meta_I = inv.meta if isinstance(inv.meta, dict) else {}

    dt = float(args.dt) if args.dt is not None else float(meta_i.get("dt", meta_I.get("dt", 0.02)))
    noise_std = float(args.noise_std) if args.noise_std is not None else 0.0


    print(f"[INFO] noise_std = {noise_std} (meta had {meta_i.get('noise_std', meta_I.get('noise_std', 'N/A'))})")


    # Cameras + s_list: use invariant meta if available, otherwise integrator meta
    meta_cam = meta_I if ("cameras" in meta_I) else meta_i
    cameras = build_cameras_from_meta(meta_cam)

    s_list = meta_cam.get("s_list", [0.33, 0.66, 1.0])
    s_list = [float(s) for s in s_list]

    # Physical parameters
    params_blob = meta_i.get("params", None)
    if isinstance(params_blob, dict):
        params = sp.SphericalPendulumParams(
            m=float(params_blob.get("m", 1.0)),
            l=float(params_blob.get("l", 1.0)),
            g=float(params_blob.get("g", 9.81)),
        )
    else:
        params = sp.SphericalPendulumParams(
            m=float(meta_cam.get("m", 1.0)),
            l=float(meta_cam.get("l", 1.0)),
            g=float(meta_cam.get("g", 9.81)),
        )

    # Exact simulation
    t_span = (0.0, float(args.t_final))
    x0 = sp.sample_initial_condition(rng)

    print(f"[INFO] Simulating exact dynamics on t in [{t_span[0]}, {t_span[1]}] ...")
    t, state = sp.simulate_spherical_pendulum(x0, t_span=t_span, dt=dt, params=params)

    print("[INFO] Projecting exact trajectory to measurement space...")
    Y_exact = multiview_measurements(
        state=state,
        params=params,
        s_list=s_list,
        cameras=cameras,
        noise_std=noise_std,
        rng=rng,
    )

    # Initial y0 and ydot0 for learned rollouts
    Ydot_exact = finite_difference_velocity(Y_exact, dt=dt)
    y0 = Y_exact[0].astype(np.float64)
    ydot0 = Ydot_exact[0].astype(np.float64)

    n_steps = len(t) - 1

    # Dimension checks (fail fast with clear message)
    if Y_exact.shape[1] != integ.m:
        raise ValueError(
            f"Integrator expects m_raw={integ.m}, but exact measurement produced m_raw={Y_exact.shape[1]}. "
            "This usually means camera/s_list mismatch between checkpoint meta and this test script."
        )
    if inv.m not in (Y_exact.shape[1], 2 * Y_exact.shape[1]):
        raise ValueError(
            f"Invariant expects m={inv.m}, but constructed raw m_raw={Y_exact.shape[1]} "
            f"(and augmented would be {2*Y_exact.shape[1]})."
        )

    # Patch: progress printing inside rollout_models without editing that function:
    # wrap rollout_models to inject periodic progress.
    def rollout_with_progress(*, proj: bool):
        m_raw = y0.shape[0]
        Y = np.zeros((n_steps + 1, m_raw), dtype=np.float64)
        Y[0] = y0

        # Initialize y_prev using one backward Euler step from (y0,ydot0)
        # so that ydot0 ≈ (y0 - y_prev)/dt holds.
        y_k = torch.from_numpy(y0.astype(np.float32)).to(device).view(1, -1)
        ydot0_t = torch.from_numpy(ydot0.astype(np.float32)).to(device).view(1, -1)
        y_prev = (y_k - dt * ydot0_t).detach()   # (1,m_raw)

        # Define ydot_k consistently as backward difference
        ydot_k = (y_k - y_prev) / dt

        for k in range(n_steps):
            if args.progress_every and (k % args.progress_every == 0):
                tag = "proj" if proj else "plain"
                print(f"[INFO] rollout({tag}) step {k}/{n_steps}")

            # Predict next position using consistent ydot_k
            y_next = integrator_step(integ, y_k, ydot_k)

            if proj:
                # Compute C_target using the SAME feature definition used in projection
                if inv.m == m_raw:
                    xk = y_k
                elif inv.m == 2 * m_raw:
                    xk = torch.cat([y_k, ydot_k], dim=1)
                else:
                    raise ValueError(f"inv.m={inv.m} incompatible with m_raw={m_raw}")

                with torch.no_grad():
                    Ck = invariant_eval(inv, xk).detach()

                y_next = project_to_energy_level(
                    inv=inv,
                    y_prev=y_prev,
                    y_k=y_k,
                    y_next=y_next,
                    dt=dt,
                    C_target=Ck,
                    iters=args.proj_iters,
                    step_scale=args.proj_step_scale,
                )

            # Advance: shift (y_prev, y_k) and recompute ydot_k as backward difference
            y_prev = y_k.detach()
            y_k = y_next.detach()
            ydot_k = (y_k - y_prev) / dt

            Y[k + 1] = y_k.detach().cpu().numpy().reshape(-1)

        return Y



    print("[INFO] Rolling out plain F_theta...")
    Y_plain = rollout_with_progress(proj=False)

    do_proj = (not args.no_projection)
    if do_proj:
        print("[INFO] Rolling out projected F_theta (this can be slow; reduce --t_final or --proj_iters for triage)...")
        Y_proj = rollout_with_progress(proj=True)
    else:
        Y_proj = None

    # Compute errors vs exact
    err_plain = np.linalg.norm(Y_plain - Y_exact, axis=1)
    err_proj = np.linalg.norm(Y_proj - Y_exact, axis=1) if (do_proj and Y_proj is not None) else None

    # Exact invariant along exact trajectory (optional)
    if args.plot_invariant:
        print("[INFO] Computing I_theta along trajectories (Testing_network.py-consistent features)...")
        I_exact = eval_invariant_over_trajectory(inv, Y_exact, dt, device)
        I_plain_plot = eval_invariant_over_trajectory(inv, Y_plain, dt, device)
        I_proj_plot = eval_invariant_over_trajectory(inv, Y_proj, dt, device) if do_proj else None
    else:
        I_exact = None
        I_plain_plot = None
        I_proj_plot = None


    # Plot
    dims = [int(s.strip()) for s in args.plot_dims.split(",") if s.strip() != ""]
    print("[INFO] Plotting...")

    fig = plt.figure(figsize=(12, 9))

    ax1 = plt.subplot(3, 1, 1)
    for d in dims:
        ax1.plot(t, Y_exact[:, d], linewidth=2, label=f"exact y[{d}]")
        ax1.plot(t, Y_plain[:, d], linewidth=1.5, linestyle="--", label=f"F_theta y[{d}]")
        if do_proj and (Y_proj is not None):
            ax1.plot(t, Y_proj[:, d], linewidth=1.5, linestyle=":", label=f"F_theta+proj y[{d}]")
    ax1.set_title("Measurement coordinates: exact vs learned rollouts")
    ax1.set_xlabel("time")
    ax1.set_ylabel("measurement")
    ax1.grid(True)
    ax1.legend(loc="best", ncol=2)

    ax2 = plt.subplot(3, 1, 2)
    ax2.plot(t, err_plain, linewidth=2, label="||F_theta - exact||_2")
    if err_proj is not None:
        ax2.plot(t, err_proj, linewidth=2, label="||F_theta+proj - exact||_2")
    ax2.set_title("Trajectory error in measurement space")
    ax2.set_xlabel("time")
    ax2.set_ylabel("L2 error")
    ax2.grid(True)
    ax2.legend(loc="best")

    ax3 = plt.subplot(3, 1, 3)
    if args.plot_invariant:
        ax3.plot(t, I_exact, linewidth=2, label="I_theta(exact traj)")
        ax3.plot(t, I_plain_plot, linewidth=1.5, linestyle="--", label="I_theta(F_theta rollout)")
        if do_proj and (I_proj_plot is not None):
            ax3.plot(t, I_proj_plot, linewidth=1.5, linestyle=":", label="I_theta(F_theta+proj rollout)")
        ax3.set_title("Learned invariant along trajectories (drift vs projection correction)")
        ax3.set_xlabel("time")
        ax3.set_ylabel("I_theta")
        ax3.grid(True)
        ax3.legend(loc="best")
    else:
        ax3.axis("off")
        ax3.text(0.01, 0.5, "Use --plot_invariant to visualize I_theta drift and correction.", fontsize=11)

    plt.tight_layout()

    # Always encourage saving for Windows/IDE robustness
    if args.save:
        plt.savefig(args.save, dpi=200)
        print(f"[INFO] Saved figure to: {args.save}")
    else:
        print("[WARN] No --save path provided; figure will not be written to disk.")

    if not args.no_plot:
        plt.show()
    else:
        print("[INFO] Not showing interactively (pass --show to display).")



if __name__ == "__main__":
    main()
