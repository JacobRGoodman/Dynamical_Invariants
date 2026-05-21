"""
Spherical pendulum simulation + "video-like" measurements.

Model:
  Configuration: (theta, phi) on S^2, rod length l, mass m, gravity g.
  Hamiltonian variables: (theta, phi, p_theta, p_phi).
  Equations (standard spherical pendulum):
    theta_dot   = p_theta / (m*l^2)
    phi_dot     = p_phi / (m*l^2*sin(theta)^2)
    p_theta_dot = (p_phi^2 * cos(theta)) / (m*l^2*sin(theta)^3) - m*g*l*sin(theta)
    p_phi_dot   = 0

Measurement:
  We compute 3D positions of multiple points along the rod (including bob),
  then project to 2D using either:
    - orthographic camera (reasonable for far-field video), or
    - pinhole camera (perspective).
"""

import json
import os
import numpy as np
from dataclasses import dataclass, field
from scipy.integrate import solve_ivp


# ----------------------------
# Dynamics
# ----------------------------

@dataclass
class SphericalPendulumParams:
    m: float = 1.0     # mass
    l: float = 1.0     # rod length
    g: float = 9.81    # gravity


def spherical_pendulum_rhs(t, x, p: SphericalPendulumParams, eps=1e-9):
    """
    x = [theta, phi, p_theta, p_phi]
    """
    theta, phi, p_theta, p_phi = x

    s = np.sin(theta)
    c = np.cos(theta)
    # Avoid division blow-ups near theta=0 or pi
    s2 = max(s*s, eps)
    s3 = max(s*s*s, eps)

    theta_dot = p_theta / (p.m * p.l**2)
    phi_dot = p_phi / (p.m * p.l**2 * s2)

    p_theta_dot = (p_phi**2 * c) / (p.m * p.l**2 * s3) - p.m * p.g * p.l * s
    p_phi_dot = 0.0

    return np.array([theta_dot, phi_dot, p_theta_dot, p_phi_dot], dtype=float)


def simulate_spherical_pendulum(
    x0,
    t_span=(0.0, 10.0),
    dt=0.01,
    params=SphericalPendulumParams(),
    rtol=1e-9,
    atol=1e-9,
):
    """
    Simulate the spherical pendulum using solve_ivp.

    Returns:
      t: shape (T,)
      state: shape (T,4)
    """
    t0, tf = t_span
    t_eval = np.arange(t0, tf + dt, dt)

    sol = solve_ivp(
        fun=lambda t, x: spherical_pendulum_rhs(t, x, params),
        t_span=(t0, tf),
        y0=np.array(x0, dtype=float),
        t_eval=t_eval,
        method="DOP853",
        rtol=rtol,
        atol=atol,
    )
    if not sol.success:
        raise RuntimeError(f"ODE solver failed: {sol.message}")

    state = sol.y.T  # (T,4)
    return sol.t, state


# ----------------------------
# Geometry: 3D positions
# ----------------------------

def rod_points_world(theta, phi, l, s_list):
    """
    Given angles (theta,phi), the position of points along the pendulum in R^3 are given by:
      r_hat = [slsin(theta)cos(phi), slsin(theta)sin(phi), slcos(theta)]
      with s in [0,1].
      We sample such points for a given list of s values.
    """
    st = np.sin(theta)
    ct = np.cos(theta)
    cp = np.cos(phi)
    sp = np.sin(phi)

    rhat = np.array([st * cp, st * sp, ct], dtype=float)  # unit direction on sphere
    pts = np.array([s * l * rhat for s in s_list], dtype=float)  # (N,3)
    return pts


def trajectory_points_world(states, l, s_list):
    """
    Convert trajectory state (T,4) -> world points (T,N,3).
    """
    thetas = states[:, 0]
    phis = states[:, 1]
    T = states.shape[0]  # number of time-steps in the simulation
    N = len(s_list)  # number of points along pendulum that we sample at each time-step

    out = np.zeros((T, N, 3), dtype=float)
    for k in range(T):
        out[k] = rod_points_world(thetas[k], phis[k], l, s_list)
    return out


# ----------------------------
# Camera models
# ----------------------------

def rotation_matrix_from_euler_xyz(rx, ry, rz):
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
    Orthographic camera: y_img = S * (R*(X - C))[:2] + offset
      - R: world-to-camera rotation
      - C: camera center in world coords (translation)
      - scale: pixels per meter (or arbitrary scale)
      - offset: (u0, v0) principal point / image center
    """
    R_wc: np.ndarray
    C_w: np.ndarray
    scale: float = 300.0
    offset: np.ndarray = field(default_factory=lambda: np.array([320.0, 240.0], dtype=float))

    def project(self, X_w):
        X_c = (self.R_wc @ (X_w - self.C_w).T).T  # (...,3)
        uv = self.scale * X_c[..., :2] + self.offset
        return uv


@dataclass
class PinholeCamera:
    """
    Pinhole camera:
      X_c = R*(X - C)
      u = fx * X_cx / X_cz + cx
      v = fy * X_cy / X_cz + cy
    """
    R_wc: np.ndarray
    C_w: np.ndarray
    fx: float = 800.0
    fy: float = 800.0
    cx: float = 320.0
    cy: float = 240.0
    z_min: float = 1e-6  # avoid divide by 0

    def project(self, X_w):
        X_c = (self.R_wc @ (X_w - self.C_w).T).T  # (...,3)
        z = np.maximum(X_c[..., 2], self.z_min)
        u = self.fx * (X_c[..., 0] / z) + self.cx
        v = self.fy * (X_c[..., 1] / z) + self.cy
        return np.stack([u, v], axis=-1)


def project_trajectory(points_world, camera, noise_std=0.0, rng=None):
    """
    points_world: (T,N,3)
    Returns points_img: (T,N,2) with optional Gaussian noise.
    """
    if rng is None:
        rng = np.random.default_rng(0)

    T, N, _ = points_world.shape
    points_img = np.zeros((T, N, 2), dtype=float)
    for k in range(T):
        points_img[k] = camera.project(points_world[k])

    if noise_std > 0.0:
        points_img += rng.normal(scale=noise_std, size=points_img.shape)

    return points_img


# ----------------------------
# Dataset generation utilities
# ----------------------------

def _flatten_multiview_measurements(y_views: np.ndarray) -> np.ndarray:
    """Flatten multi-view marker measurements into a single feature vector per time.

    Args:
        y_views: shape (T, V, N, 2)

    Returns:
        y_flat: shape (T, m) where m = V * N * 2
    """
    T, V, N, D = y_views.shape
    assert D == 2
    return y_views.reshape(T, V * N * 2)


def sample_initial_condition(
    rng,
    theta_min=np.deg2rad(10.0),
    theta_max=np.deg2rad(170.0),
    p_theta_range=(-0.75, 0.75),
    p_phi_range=(-1.0, 1.0),
):
    """Sample a random initial condition away from the coordinate singularities."""
    theta = rng.uniform(theta_min, theta_max)
    phi = rng.uniform(0.0, 2.0 * np.pi)
    p_theta = rng.uniform(p_theta_range[0], p_theta_range[1])
    p_phi = rng.uniform(p_phi_range[0], p_phi_range[1])
    return np.array([theta, phi, p_theta, p_phi], dtype=float)


def simulate_and_measure_multiview(
    x0,
    params: SphericalPendulumParams,
    cameras,
    s_list,
    t_span,
    dt,
    noise_std=0.0,
    rng=None,
    rtol=1e-9,
    atol=1e-9,
):
    """Simulate and generate multi-view orthographic measurements.

    Returns:
        t: (T,)
        state: (T,4)
        y_flat: (T, m) where m = V*N*2
        y_views: (T, V, N, 2) (useful for debugging/visualization)
    """
    if rng is None:
        rng = np.random.default_rng(0)

    t, state = simulate_spherical_pendulum(x0, t_span=t_span, dt=dt, params=params, rtol=rtol, atol=atol)
    points_w = trajectory_points_world(state, l=params.l, s_list=s_list)  # (T,N,3)

    y_list = []
    for cam in cameras:
        y_list.append(project_trajectory(points_w, cam, noise_std=noise_std, rng=rng))  # (T,N,2)
    y_views = np.stack(y_list, axis=1)  # (T,V,N,2)
    y_flat = _flatten_multiview_measurements(y_views)
    return t, state, y_flat.astype(np.float32), y_views.astype(np.float32)


def add_velocity_features(Y_by_traj: np.ndarray, dt: float) -> np.ndarray:
    """Augment measurements with a finite-difference velocity proxy.

    Given Y(t_k) in R^m, form dY/dt via centered differences and return
    [Y, dY/dt] in R^{2m}.
    """
    n_traj, T, m = Y_by_traj.shape
    dY = np.zeros_like(Y_by_traj, dtype=np.float32)

    # Centered differences for interior points
    dY[:, 1:-1, :] = (Y_by_traj[:, 2:, :] - Y_by_traj[:, :-2, :]) / (2.0 * dt)
    # One-sided for endpoints
    dY[:, 0, :] = (Y_by_traj[:, 1, :] - Y_by_traj[:, 0, :]) / dt
    dY[:, -1, :] = (Y_by_traj[:, -1, :] - Y_by_traj[:, -2, :]) / dt

    return np.concatenate([Y_by_traj.astype(np.float32), dY], axis=-1)


def build_random_lag_pairs(
    Y_by_traj: np.ndarray,
    rng,
    lag_choices=(4, 8, 16, 32, 64),
    n_max: int = 128,
):
    """Create training pairs (y_k^i, y_{k+n}^i) with random lags."""
    n_traj, T, m = Y_by_traj.shape

    num_pairs = n_traj * (T - 1)
    Y0 = np.zeros((num_pairs, m), dtype=np.float32)
    Y1 = np.zeros((num_pairs, m), dtype=np.float32)
    traj_id = np.zeros((num_pairs,), dtype=np.int64)
    k0 = np.zeros((num_pairs,), dtype=np.int64)
    k1 = np.zeros((num_pairs,), dtype=np.int64)
    lag = np.zeros((num_pairs,), dtype=np.int64)

    lag_choices = tuple(int(x) for x in lag_choices)

    idx = 0
    for i in range(n_traj):
        for k in range(T - 1):
            max_lag_here = min(n_max, (T - 1) - k)
            feasible = [n for n in lag_choices if n <= max_lag_here]
            if feasible:
                n = int(rng.choice(feasible))
            else:
                n = int(max(1, max_lag_here))
            Y0[idx] = Y_by_traj[i, k]
            Y1[idx] = Y_by_traj[i, k + n]
            traj_id[idx] = i
            k0[idx] = k
            k1[idx] = k + n
            lag[idx] = n
            idx += 1
    return Y0, Y1, traj_id, k0, k1, lag


def build_time_lag_pairs(
    Y_by_traj: np.ndarray,
    lag_time: int = 1,
):
    """Create short-lag temporal pairs (y_k^i, y_{k+lag_time}^i) for smoothness penalties."""
    n_traj, T, m = Y_by_traj.shape
    lag_time = int(lag_time)
    if lag_time <= 0:
        raise ValueError("lag_time must be a positive integer.")
    if lag_time >= T:
        raise ValueError(f"lag_time={lag_time} must be < T={T}.")

    num_time_pairs = n_traj * (T - lag_time)

    Y0_time = np.zeros((num_time_pairs, m), dtype=np.float32)
    Y1_time = np.zeros((num_time_pairs, m), dtype=np.float32)
    traj_id_time = np.zeros((num_time_pairs,), dtype=np.int64)
    k0_time = np.zeros((num_time_pairs,), dtype=np.int64)
    k1_time = np.zeros((num_time_pairs,), dtype=np.int64)
    lag_time_arr = np.full((num_time_pairs,), lag_time, dtype=np.int64)

    idx = 0
    for i in range(n_traj):
        for k in range(T - lag_time):
            Y0_time[idx] = Y_by_traj[i, k]
            Y1_time[idx] = Y_by_traj[i, k + lag_time]
            traj_id_time[idx] = i
            k0_time[idx] = k
            k1_time[idx] = k + lag_time
            idx += 1

    return Y0_time, Y1_time, traj_id_time, k0_time, k1_time, lag_time_arr


def default_two_cameras():
    """Two fixed orthographic cameras with known extrinsics"""
    R1 = rotation_matrix_from_euler_xyz(rx=np.deg2rad(-20), ry=np.deg2rad(30), rz=np.deg2rad(0))
    C1 = np.array([0.0, 0.0, -3.0], dtype=float)
    cam1 = OrthoCamera(R_wc=R1, C_w=C1, scale=300.0)

    R2 = rotation_matrix_from_euler_xyz(rx=np.deg2rad(-15), ry=np.deg2rad(-35), rz=np.deg2rad(0))
    C2 = np.array([0.0, 0.0, -3.0], dtype=float)
    cam2 = OrthoCamera(R_wc=R2, C_w=C2, scale=300.0)
    return [cam1, cam2]


def _sample_experiment_params(
    rng,
    n_experiments: int,
    m_range=(0.5, 2.0),
    l_range=(0.5, 2.0),
    g: float = 9.81,
):
    """Sample a list of experiment parameter sets (m, l, g)."""
    exps = []
    for _ in range(int(n_experiments)):
        m_i = float(rng.uniform(m_range[0], m_range[1]))
        l_i = float(rng.uniform(l_range[0], l_range[1]))
        exps.append(SphericalPendulumParams(m=m_i, l=l_i, g=float(g)))
    return exps


def generate_multiview_randomlag_dataset_npz(
    out_path: str,
    n_traj: int = 200,
    t_span=(0.0, 12.0),
    dt: float = 0.01,
    params: SphericalPendulumParams = SphericalPendulumParams(),
    s_list=(0.33, 0.66, 1.0),
    fixed_marker_radii=None,  # NEW: absolute marker radii (meters), shared across experiments
    cameras=None,
    noise_std: float = 0.2,
    seed: int = 0,
    n_max_lag: int = 128,
    lag_choices=(4, 8, 16, 32, 64),
    save_full_trajectories: bool = True,
    lag_time: int = 1,

    # multi-experiment controls
    n_experiments: int = 1,
    m_range=(0.5, 2.0),
    l_range=(0.5, 2.0),
    vary_params_across_experiments: bool = True,
):
    """Generate a multi-view, random-lag pair dataset and save to .npz.

    Supports combining data from multiple experiments with different physical
    parameters (m, l), while keeping the output format compatible with the
    existing training/testing code.

    If fixed_marker_radii is provided, those are interpreted as absolute marker
    radii (meters from the pivot) shared across all experiments. For each
    experiment with rod length l, the internal s_list is computed as r/l.
    """
    if cameras is None:
        cameras = default_two_cameras()

    # Ensure the lag cap is compatible with the chosen lag set.
    lag_choices = tuple(int(x) for x in lag_choices)
    if len(lag_choices) > 0:
        n_max_lag = int(max(int(n_max_lag), max(lag_choices)))

    n_experiments = int(max(1, n_experiments))
    rng = np.random.default_rng(seed)

    # ------------------------------------------------------------
    # Choose experiment parameter sets (first pass: dry-run sizing)
    # ------------------------------------------------------------
    if vary_params_across_experiments and n_experiments > 1:
        exp_params_list = _sample_experiment_params(
            rng=rng,
            n_experiments=n_experiments,
            m_range=m_range,
            l_range=l_range,
            g=params.g,
        )
    else:
        exp_params_list = [SphericalPendulumParams(m=params.m, l=params.l, g=params.g) for _ in range(n_experiments)]

    # Split trajectories across experiments as evenly as possible
    trajs_per_exp = np.full(n_experiments, n_traj // n_experiments, dtype=int)
    trajs_per_exp[: (n_traj % n_experiments)] += 1

    # NOTE: We can validate fixed_marker_radii against this first pass too (cheap), but
    # final validation is done after RNG reset and experiment re-sampling.

    # ------------------------------------------------------------
    # Dry run to determine T and raw measurement dimension m
    # ------------------------------------------------------------
    dry_params = exp_params_list[0]

    # Build per-experiment marker layout helper for the dry run (using current exp_params_list)
    if fixed_marker_radii is not None:
        fixed_marker_radii = tuple(float(r) for r in fixed_marker_radii)
        if len(fixed_marker_radii) == 0:
            raise ValueError("fixed_marker_radii must be non-empty if provided.")
        if any(r < 0.0 for r in fixed_marker_radii):
            raise ValueError("fixed_marker_radii must be nonnegative.")
        l_min_exp_dry = min(float(p_i.l) for p_i in exp_params_list) if len(exp_params_list) > 0 else float(params.l)
        if max(fixed_marker_radii) > l_min_exp_dry + 1e-12:
            raise ValueError(
                f"fixed_marker_radii={fixed_marker_radii} do not fit on all rods. "
                f"Need max(radius) <= min experiment length = {l_min_exp_dry:.6g}."
            )

        def s_list_for_params(p_exp):
            return tuple(float(r / p_exp.l) for r in fixed_marker_radii)
    else:
        def s_list_for_params(p_exp):
            return tuple(float(s) for s in s_list)

    x0_test = sample_initial_condition(rng)
    t, _state, y_flat, _y_views = simulate_and_measure_multiview(
        x0_test,
        params=dry_params,
        cameras=cameras,
        s_list=s_list_for_params(dry_params),  # CHANGED
        t_span=t_span,
        dt=dt,
        noise_std=noise_std,
        rng=rng,
    )
    T, m = y_flat.shape

    # Allocate storage for all trajectories
    Y = np.zeros((n_traj, T, m), dtype=np.float32)
    X0 = np.zeros((n_traj, 4), dtype=np.float64)

    # Bookkeeping for multi-experiment provenance
    exp_id_by_traj = np.zeros((n_traj,), dtype=np.int64)
    params_by_traj = np.zeros((n_traj, 3), dtype=np.float64)  # columns = [m, l, g]

    # Reset RNG so dataset is reproducible and independent of the dry run.
    rng = np.random.default_rng(seed)

    # Re-sample experiment params after RNG reset so exact reproducibility is tied to `seed`
    if vary_params_across_experiments and n_experiments > 1:
        exp_params_list = _sample_experiment_params(
            rng=rng,
            n_experiments=n_experiments,
            m_range=m_range,
            l_range=l_range,
            g=params.g,
        )
    else:
        exp_params_list = [SphericalPendulumParams(m=params.m, l=params.l, g=params.g) for _ in range(n_experiments)]

    # Rebuild marker-layout helper using the FINAL experiment list (after RNG reset)
    if fixed_marker_radii is not None:
        l_min_exp = min(float(p_i.l) for p_i in exp_params_list) if len(exp_params_list) > 0 else float(params.l)
        if max(fixed_marker_radii) > l_min_exp + 1e-12:
            raise ValueError(
                f"fixed_marker_radii={fixed_marker_radii} do not fit on all rods. "
                f"Need max(radius) <= min experiment length = {l_min_exp:.6g}."
            )

        def s_list_for_params(p_exp):
            return tuple(float(r / p_exp.l) for r in fixed_marker_radii)
    else:
        def s_list_for_params(p_exp):
            return tuple(float(s) for s in s_list)

    global_traj_idx = 0
    for exp_id, (p_exp, n_this_exp) in enumerate(zip(exp_params_list, trajs_per_exp)):
        for _ in range(int(n_this_exp)):
            x0 = sample_initial_condition(rng)
            X0[global_traj_idx] = x0
            exp_id_by_traj[global_traj_idx] = exp_id
            params_by_traj[global_traj_idx] = np.array([p_exp.m, p_exp.l, p_exp.g], dtype=np.float64)

            t_i, _state_i, y_flat_i, _y_views_i = simulate_and_measure_multiview(
                x0,
                params=p_exp,
                cameras=cameras,
                s_list=s_list_for_params(p_exp),  # CHANGED
                t_span=t_span,
                dt=dt,
                noise_std=noise_std,
                rng=rng,
            )
            if len(t_i) != len(t) or np.max(np.abs(t_i - t)) > 1e-12:
                raise RuntimeError("Time grid mismatch across trajectories; check dt/t_span.")

            Y[global_traj_idx] = y_flat_i
            global_traj_idx += 1

    if global_traj_idx != n_traj:
        raise RuntimeError(f"Internal error: filled {global_traj_idx} trajectories, expected {n_traj}.")

    # Add velocity proxy so learning code sees approximately (y(t), y'(t))
    Y_aug = add_velocity_features(Y, dt=dt)  # (n_traj, T, 2m)

    # Build multi-scale random-lag pairs
    Y0, Y1, traj_id, k0, k1, lag = build_random_lag_pairs(
        Y_aug,
        rng=rng,
        lag_choices=lag_choices,
        n_max=n_max_lag,
    )

    # Build short-lag temporal pairs for temporal smoothness penalties
    Y0_time, Y1_time, traj_id_time, k0_time, k1_time, lag_time_arr = build_time_lag_pairs(
        Y_aug,
        lag_time=lag_time,
    )

    # Pair-level experiment IDs (optional, but useful for analysis/debugging)
    exp_id_pairs = exp_id_by_traj[traj_id]
    exp_id_time_pairs = exp_id_by_traj[traj_id_time]

    meta = {
        "n_traj": int(n_traj),
        "T": int(T),
        "m_raw": int(m),
        "m": int(Y_aug.shape[-1]),
        "dt": float(dt),
        "t_span": [float(t_span[0]), float(t_span[1])],
        "s_list": list(map(float, s_list)),  # kept for backward compatibility
        "fixed_marker_radii": None if fixed_marker_radii is None else list(map(float, fixed_marker_radii)),
        "marker_parameterization": "absolute_radii" if fixed_marker_radii is not None else "fractional_s_list",
        "noise_std": float(noise_std),
        "n_cameras": int(len(cameras)),
        "camera_scales": [float(getattr(c, "scale", 1.0)) for c in cameras],
        "seed": int(seed),
        "n_max_lag": int(n_max_lag),
        "lag_choices": list(map(int, lag_choices)),
        "has_velocity_features": True,
        "pos_dim": int(m),
        "vel_dim": int(m),
        "feature_layout": "pos_then_vel",
        "lag_time": int(lag_time),
        "measurement_layout": "concat_views_then_markers_then_uv",

        # multi-experiment metadata
        "multi_experiment": bool(n_experiments > 1 and vary_params_across_experiments),
        "n_experiments": int(n_experiments),
        "m_range": [float(m_range[0]), float(m_range[1])],
        "l_range": [float(l_range[0]), float(l_range[1])],
        "g_fixed": float(params.g),
        "experiments": [
            {"exp_id": int(i), "m": float(p_i.m), "l": float(p_i.l), "g": float(p_i.g), "n_traj": int(trajs_per_exp[i])}
            for i, p_i in enumerate(exp_params_list)
        ],
    }

    # Record full camera parameters needed to reproduce the measurement map.
    meta["cameras"] = []
    for cam in cameras:
        cam_entry = {
            "model": cam.__class__.__name__,
            "R_wc": np.asarray(getattr(cam, "R_wc")).tolist(),
            "C_w": np.asarray(getattr(cam, "C_w")).tolist(),
        }
        if hasattr(cam, "scale"):
            cam_entry["scale"] = float(getattr(cam, "scale"))
        if hasattr(cam, "offset"):
            cam_entry["offset"] = np.asarray(getattr(cam, "offset")).tolist()
        if hasattr(cam, "fx"):
            cam_entry["fx"] = float(getattr(cam, "fx"))
        if hasattr(cam, "fy"):
            cam_entry["fy"] = float(getattr(cam, "fy"))
        if hasattr(cam, "cx"):
            cam_entry["cx"] = float(getattr(cam, "cx"))
        if hasattr(cam, "cy"):
            cam_entry["cy"] = float(getattr(cam, "cy"))
        meta["cameras"].append(cam_entry)

    # Save (same core keys as before, plus optional provenance arrays)
    payload = {
        "Y0": Y0,
        "Y1": Y1,
        "traj_id": traj_id,
        "k0": k0,
        "k1": k1,
        "lag": lag,
        "x0": X0,

        "Y0_time": Y0_time,
        "Y1_time": Y1_time,
        "traj_id_time": traj_id_time,
        "k0_time": k0_time,
        "k1_time": k1_time,
        "lag_time": lag_time_arr,

        "t": t.astype(np.float64),
        "meta_json": json.dumps(meta),

        # provenance arrays
        "exp_id_by_traj": exp_id_by_traj,
        "params_by_traj": params_by_traj,         # columns [m, l, g]
        "exp_id_pairs": exp_id_pairs,
        "exp_id_time_pairs": exp_id_time_pairs,
    }

    if save_full_trajectories:
        payload["Y"] = Y
        payload["Y_aug"] = Y_aug

    np.savez_compressed(out_path, **payload)
    return out_path


# ----------------------------
# Example usage
# ----------------------------

if __name__ == "__main__":
    # Physical parameters
    p = SphericalPendulumParams(m=1.0, l=1.0, g=9.81)

    # Initial condition:
    x0 = [
        np.deg2rad(35.0),  # theta0
        np.deg2rad(10.0),  # phi0
        0.2,               # p_theta0
        0.6,               # p_phi0  (constant of motion)
    ]

    # Simulate
    t, state = simulate_spherical_pendulum(x0, t_span=(0.0, 12.0), dt=0.01, params=p)

    # Choose multiple points along the rod (example single-trajectory visualization)
    s_list = [0.3, 0.6, 1.00]
    points_w = trajectory_points_world(state, l=p.l, s_list=s_list)  # (T,N,3)

    # Define a camera viewpoint (single fixed angle)
    R_wc = rotation_matrix_from_euler_xyz(rx=np.deg2rad(-20), ry=np.deg2rad(30), rz=np.deg2rad(0))
    C_w = np.array([0.0, 0.0, -3.0], dtype=float)

    # Orthographic camera
    cam = OrthoCamera(R_wc=R_wc, C_w=C_w, scale=300.0, offset=np.array([320.0, 240.0]))

    # Project to 2D "video measurements"
    y_img = project_trajectory(points_w, cam, noise_std=0.5)

    # Example: generate a multi-view dataset with random time-lag pairs.
    out_file = os.path.join(os.path.dirname(__file__), "spherical_pendulum_pairs_multiview_randomlag_multi_exp.npz")
    generate_multiview_randomlag_dataset_npz(
        out_path=out_file,
        n_traj=200,                    # total trajectories across all experiments
        n_experiments=5,
        m_range=(0.5, 2.0),
        l_range=(0.7, 1.5),
        vary_params_across_experiments=True,
        t_span=(0.0, 12.0),
        dt=0.02,
        params=SphericalPendulumParams(m=1.0, l=1.0, g=9.81),  # g used as fixed gravity

        # Original fractional markers (kept for backward compatibility; ignored if fixed_marker_radii is set)
        s_list=(0.33, 0.66, 1.0),

        # NEW: fixed absolute marker radii across all experiments (must fit on shortest rod: min l = 0.7)
        #fixed_marker_radii=(0.2, 0.4, 0.6),

        cameras=default_two_cameras(),
        noise_std=0.1,
        seed=0,
        n_max_lag=50,
        save_full_trajectories=True,
        lag_time=1,
    )
    print(f"Wrote dataset: {out_file}")