"""
Spherical pendulum simulation + multi-view "video-like" measurements.

This version is intentionally minimal and produces supervised-learning tuples:

    (y_k^i, ydot_k^i, y_{k+1}^i)

where:
  - y_k^i    is the flattened multi-view measurement at time index k on trajectory i
  - ydot_k^i is a finite-difference approximation of dy/dt at time index k
  - y_{k+1}^i is the next-step measurement

The saved dataset is designed for supervised learning of a one-step map:
    F_theta(y_k, ydot_k) ≈ y_{k+1}

Outputs are stored in a compressed NPZ file with keys:
  y, ydot, y_next, traj_id, k, x0, t, meta_json
"""

import json
import os
from dataclasses import dataclass, field
from typing import List, Tuple, Optional

import numpy as np
from scipy.integrate import solve_ivp


# ----------------------------
# Dynamics
# ----------------------------

@dataclass
class SphericalPendulumParams:
    m: float = 1.0
    l: float = 1.0
    g: float = 9.81


def spherical_pendulum_rhs(t: float, x: np.ndarray, p: SphericalPendulumParams, eps: float = 1e-9) -> np.ndarray:
    """
    State x = [theta, phi, p_theta, p_phi].
    """
    theta, phi, p_theta, p_phi = x

    s = float(np.sin(theta))
    c = float(np.cos(theta))

    # Avoid division blow-ups near theta = 0 or pi
    s2 = max(s * s, eps)
    s3 = max(s * s * s, eps)

    theta_dot = p_theta / (p.m * p.l**2)
    phi_dot = p_phi / (p.m * p.l**2 * s2)

    p_theta_dot = (p_phi**2 * c) / (p.m * p.l**2 * s3) - p.m * p.g * p.l * s
    p_phi_dot = 0.0

    return np.array([theta_dot, phi_dot, p_theta_dot, p_phi_dot], dtype=float)


def simulate_spherical_pendulum(
    x0: np.ndarray,
    t_span: Tuple[float, float] = (0.0, 12.0),
    dt: float = 0.01,
    params: SphericalPendulumParams = SphericalPendulumParams(),
    rtol: float = 1e-9,
    atol: float = 1e-9,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Returns:
      t: (T,)
      state: (T, 4)
    """
    t0, tf = float(t_span[0]), float(t_span[1])
    t_eval = np.arange(t0, tf + dt, dt, dtype=float)

    sol = solve_ivp(
        fun=lambda tt, xx: spherical_pendulum_rhs(tt, xx, params),
        t_span=(t0, tf),
        y0=np.array(x0, dtype=float),
        t_eval=t_eval,
        method="DOP853",
        rtol=rtol,
        atol=atol,
    )
    if not sol.success:
        raise RuntimeError(f"ODE solver failed: {sol.message}")

    return sol.t.astype(float), sol.y.T.astype(float)


# ----------------------------
# Geometry: 3D rod points
# ----------------------------

def rod_points_world(theta: float, phi: float, l: float, s_list: List[float]) -> np.ndarray:
    """
    Points along the rod at fractions s in s_list, with pivot at origin.
    Output shape: (N, 3)
    """
    st = np.sin(theta)
    ct = np.cos(theta)
    cp = np.cos(phi)
    sp = np.sin(phi)

    rhat = np.array([st * cp, st * sp, ct], dtype=float)  # unit direction on S^2
    pts = np.array([float(s) * l * rhat for s in s_list], dtype=float)
    return pts  # (N,3)


def trajectory_points_world(states: np.ndarray, l: float, s_list: List[float]) -> np.ndarray:
    """
    states: (T,4) -> points_world: (T, N, 3)
    """
    T = states.shape[0]
    N = len(s_list)
    out = np.zeros((T, N, 3), dtype=float)
    for k in range(T):
        out[k] = rod_points_world(states[k, 0], states[k, 1], l, s_list)
    return out


# ----------------------------
# Camera models
# ----------------------------

def rotation_matrix_from_euler_xyz(rx: float, ry: float, rz: float) -> np.ndarray:
    """
    R = Rz(rz) * Ry(ry) * Rx(rx)
    """
    cx, sx = np.cos(rx), np.sin(rx)
    cy, sy = np.cos(ry), np.sin(ry)
    cz, sz = np.cos(rz), np.sin(rz)

    Rx = np.array([[1, 0, 0],
                   [0, cx, -sx],
                   [0, sx, cx]], dtype=float)
    Ry = np.array([[cy, 0, sy],
                   [0, 1, 0],
                   [-sy, 0, cy]], dtype=float)
    Rz = np.array([[cz, -sz, 0],
                   [sz, cz, 0],
                   [0, 0, 1]], dtype=float)
    return Rz @ Ry @ Rx


@dataclass
class OrthoCamera:
    """
    Orthographic camera:
      X_c = R_wc (X_w - C_w)
      uv  = scale * X_c[:2] + offset
    """
    R_wc: np.ndarray
    C_w: np.ndarray
    scale: float = 300.0
    offset: np.ndarray = field(default_factory=lambda: np.array([320.0, 240.0], dtype=float))

    def project(self, X_w: np.ndarray) -> np.ndarray:
        X_c = (self.R_wc @ (X_w - self.C_w).T).T  # (...,3)
        uv = self.scale * X_c[..., :2] + self.offset
        return uv


def default_two_cameras() -> List[OrthoCamera]:
    """
    Two fixed orthographic cameras with known extrinsics.
    """
    R1 = rotation_matrix_from_euler_xyz(rx=np.deg2rad(-20.0), ry=np.deg2rad(30.0), rz=np.deg2rad(0.0))
    C1 = np.array([0.0, 0.0, -3.0], dtype=float)
    cam1 = OrthoCamera(R_wc=R1, C_w=C1, scale=300.0)

    R2 = rotation_matrix_from_euler_xyz(rx=np.deg2rad(-15.0), ry=np.deg2rad(-35.0), rz=np.deg2rad(0.0))
    C2 = np.array([0.0, 0.0, -3.0], dtype=float)
    cam2 = OrthoCamera(R_wc=R2, C_w=C2, scale=300.0)

    return [cam1, cam2]


def project_trajectory(points_world: np.ndarray, camera: OrthoCamera, noise_std: float, rng: np.random.Generator) -> np.ndarray:
    """
    points_world: (T, N, 3)
    returns y_img: (T, N, 2)
    """
    T, N, _ = points_world.shape
    y_img = np.zeros((T, N, 2), dtype=float)
    for k in range(T):
        y_img[k] = camera.project(points_world[k])

    if noise_std > 0.0:
        y_img += rng.normal(scale=noise_std, size=y_img.shape)

    return y_img


def flatten_multiview(y_views: np.ndarray) -> np.ndarray:
    """
    y_views: (T, V, N, 2) -> y_flat: (T, m)
    where m = V * N * 2
    """
    T, V, N, D = y_views.shape
    assert D == 2
    return y_views.reshape(T, V * N * 2)


# ----------------------------
# Initial condition sampling
# ----------------------------

def sample_initial_condition(
    rng: np.random.Generator,
    theta_min_deg: float = 10.0,
    theta_max_deg: float = 170.0,
    p_theta_range: Tuple[float, float] = (-0.75, 0.75),
    p_phi_range: Tuple[float, float] = (-1.0, 1.0),
) -> np.ndarray:
    theta = rng.uniform(np.deg2rad(theta_min_deg), np.deg2rad(theta_max_deg))
    phi = rng.uniform(0.0, 2.0 * np.pi)
    p_theta = rng.uniform(p_theta_range[0], p_theta_range[1])
    p_phi = rng.uniform(p_phi_range[0], p_phi_range[1])
    return np.array([theta, phi, p_theta, p_phi], dtype=float)


# ----------------------------
# Finite-difference velocity
# ----------------------------

def finite_difference_velocity(y: np.ndarray, dt: float) -> np.ndarray:
    """
    y: (T, m) -> ydot: (T, m)
    central differences interior, one-sided at endpoints
    """
    T, m = y.shape
    ydot = np.zeros((T, m), dtype=np.float32)
    if T < 3:
        return ydot

    ydot[1:-1] = (y[2:] - y[:-2]) / (2.0 * dt)
    ydot[0] = (y[1] - y[0]) / dt
    ydot[-1] = (y[-1] - y[-2]) / dt
    return ydot


# ----------------------------
# Dataset generation
# ----------------------------

def generate_supervised_nextstep_dataset_npz(
    out_path: str,
    n_traj: int = 200,
    t_span: Tuple[float, float] = (0.0, 12.0),
    dt: float = 0.01,
    params: SphericalPendulumParams = SphericalPendulumParams(),
    s_list: Tuple[float, ...] = (0.33, 0.66, 1.0),
    cameras: Optional[List[OrthoCamera]] = None,
    noise_std: float = 0.2,
    seed: int = 0,
    save_full_trajectories: bool = False,
) -> str:
    """
    Writes NPZ with:
      y       : (N, m)
      ydot    : (N, m)
      y_next  : (N, m)
      traj_id : (N,)
      k       : (N,)
      x0      : (n_traj, 4)
      t       : (T,)
      meta_json : JSON string (minimal reproducibility metadata)

    Here N = n_traj*(T-1).
    """
    if cameras is None:
        cameras = default_two_cameras()

    rng = np.random.default_rng(seed)
    s_list = [float(s) for s in s_list]

    # Dry run to determine shapes
    x0_test = sample_initial_condition(rng)
    t_grid, state_test = simulate_spherical_pendulum(x0_test, t_span=t_span, dt=dt, params=params)
    T = t_grid.shape[0]

    points_w = trajectory_points_world(state_test, l=params.l, s_list=s_list)
    y_views = np.stack(
        [project_trajectory(points_w, cam, noise_std=noise_std, rng=rng) for cam in cameras],
        axis=1
    )  # (T, V, N, 2)
    y_flat = flatten_multiview(y_views).astype(np.float32)
    m = y_flat.shape[1]

    # Allocate pair arrays
    N = n_traj * (T - 1)
    y = np.zeros((N, m), dtype=np.float32)
    ydot = np.zeros((N, m), dtype=np.float32)
    y_next = np.zeros((N, m), dtype=np.float32)
    traj_id = np.zeros((N,), dtype=np.int64)
    k_idx = np.zeros((N,), dtype=np.int64)
    x0_all = np.zeros((n_traj, 4), dtype=np.float64)

    # Optional: keep full trajectories
    Y_full = np.zeros((n_traj, T, m), dtype=np.float32) if save_full_trajectories else None
    Ydot_full = np.zeros((n_traj, T, m), dtype=np.float32) if save_full_trajectories else None

    # Reset RNG for reproducibility independent of dry run
    rng = np.random.default_rng(seed)

    idx = 0
    for i in range(n_traj):
        x0 = sample_initial_condition(rng)
        x0_all[i] = x0

        t_i, state = simulate_spherical_pendulum(x0, t_span=t_span, dt=dt, params=params)
        if t_i.shape[0] != T or np.max(np.abs(t_i - t_grid)) > 1e-12:
            raise RuntimeError("Time grid mismatch across trajectories; check dt/t_span.")

        points_w = trajectory_points_world(state, l=params.l, s_list=s_list)
        y_views = np.stack(
            [project_trajectory(points_w, cam, noise_std=noise_std, rng=rng) for cam in cameras],
            axis=1
        )
        y_flat = flatten_multiview(y_views).astype(np.float32)  # (T, m)
        ydot_flat = finite_difference_velocity(y_flat, dt=float(dt))  # (T, m)

        if save_full_trajectories:
            Y_full[i] = y_flat
            Ydot_full[i] = ydot_flat

        # Build (y_k, ydot_k, y_{k+1}) for k=0..T-2
        for k in range(T - 1):
            y[idx] = y_flat[k]
            ydot[idx] = ydot_flat[k]
            y_next[idx] = y_flat[k + 1]
            traj_id[idx] = i
            k_idx[idx] = k
            idx += 1

    meta = {
        "n_traj": int(n_traj),
        "T": int(T),
        "dt": float(dt),
        "t_span": [float(t_span[0]), float(t_span[1])],
        "m": int(m),
        "s_list": list(map(float, s_list)),
        "noise_std": float(noise_std),
        "seed": int(seed),
        "n_cameras": int(len(cameras)),
        "measurement_layout": "concat_views_then_markers_then_uv",
        "target": "y_next",
        "input": ["y", "ydot"],
        "cameras": [],
        "params": {"m": float(params.m), "l": float(params.l), "g": float(params.g)},
    }

    for cam in cameras:
        meta["cameras"].append({
            "model": cam.__class__.__name__,
            "R_wc": np.asarray(cam.R_wc, dtype=float).tolist(),
            "C_w": np.asarray(cam.C_w, dtype=float).tolist(),
            "scale": float(cam.scale),
            "offset": np.asarray(cam.offset, dtype=float).tolist(),
        })

    payload = {
        "y": y,
        "ydot": ydot,
        "y_next": y_next,
        "traj_id": traj_id,
        "k": k_idx,
        "x0": x0_all,
        "t": t_grid.astype(np.float64),
        "meta_json": json.dumps(meta),
    }

    if save_full_trajectories:
        payload["Y"] = Y_full
        payload["Ydot"] = Ydot_full

    np.savez_compressed(out_path, **payload)
    return out_path


# ----------------------------
# Example usage
# ----------------------------

if __name__ == "__main__":
    script_dir = os.path.dirname(os.path.abspath(__file__))
    out_file = os.path.join(script_dir, "spherical_pendulum_nextstep_supervised.npz")

    p = SphericalPendulumParams(m=1.0, l=1.0, g=9.81)

    generate_supervised_nextstep_dataset_npz(
        out_path=out_file,
        n_traj=50,
        t_span=(0.0, 12.0),
        dt=0.02,
        params=p,
        s_list=(0.33, 0.66, 1.0),
        cameras=default_two_cameras(),
        noise_std=0.1,
        seed=0,
        save_full_trajectories=False,
    )
    print(f"Wrote dataset: {out_file}")
