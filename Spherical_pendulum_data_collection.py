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
    """Create training pairs (y_k^i, y_{k+n}^i) with random lags.

    Args:
        Y_by_traj: (n_traj, T, m)
        rng: numpy Generator
        lag_choices: candidate lags (in steps). For each k we sample uniformly
            among those <= min(n_max, T-1-k). If none are feasible, we fall back
            to the largest feasible lag.
        n_max: cap on lag.

    Returns:
        Y0, Y1: (num_pairs, m)
        traj_id: (num_pairs,)
        k0, k1: (num_pairs,)
        lag: (num_pairs,)
    """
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
                # Fall back: choose the largest feasible lag (at least 1)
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
    """Create short-lag temporal pairs (y_k^i, y_{k+lag_time}^i) for smoothness penalties.

    Args:
        Y_by_traj: (n_traj, T, m)
        lag_time: positive integer lag (usually 1). Must satisfy lag_time < T.

    Returns:
        Y0_time, Y1_time: (num_time_pairs, m)
        traj_id_time: (num_time_pairs,)
        k0_time, k1_time: (num_time_pairs,)
        lag_time_arr: (num_time_pairs,) filled with lag_time
    """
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
    # Camera 1
    R1 = rotation_matrix_from_euler_xyz(rx=np.deg2rad(-20), ry=np.deg2rad(30), rz=np.deg2rad(0))
    C1 = np.array([0.0, 0.0, -3.0], dtype=float)
    cam1 = OrthoCamera(R_wc=R1, C_w=C1, scale=300.0)

    # Camera 2: yawed around vertical + slightly different tilt
    R2 = rotation_matrix_from_euler_xyz(rx=np.deg2rad(-15), ry=np.deg2rad(-35), rz=np.deg2rad(0))
    C2 = np.array([0.0, 0.0, -3.0], dtype=float)
    cam2 = OrthoCamera(R_wc=R2, C_w=C2, scale=300.0)
    return [cam1, cam2]


def generate_multiview_randomlag_dataset_npz(
    out_path: str,
    n_traj: int = 200,
    t_span=(0.0, 12.0),
    dt: float = 0.01,
    params: SphericalPendulumParams = SphericalPendulumParams(),
    s_list=(0.33, 0.66, 1.0),
    cameras=None,
    noise_std: float = 0.2,
    seed: int = 0,
    n_max_lag: int = 128,
    lag_choices=(4, 8, 16, 32, 64),
    save_full_trajectories: bool = True,
    lag_time: int = 1,   # <-- ADD THIS
):

    """Generate a multi-view, random-lag pair dataset and save to .npz.

    The measurement vector is the concatenation of all cameras and markers:
        y_k in R^m, m = V * N_points * 2.

    We augment each measurement y_k with a finite-difference velocity proxy
    (computed from the full trajectory) and then sample multi-scale random-lag
    pairs (y_k^i, y_{k+n}^i).
    """
    if cameras is None:
        cameras = default_two_cameras()

    # Ensure the lag cap is compatible with the chosen lag set.
    lag_choices = tuple(int(x) for x in lag_choices)
    if len(lag_choices) > 0:
        n_max_lag = int(max(int(n_max_lag), max(lag_choices)))

    rng = np.random.default_rng(seed)

    # Determine T and m by a single dry run.
    x0_test = sample_initial_condition(rng)
    t, _state, y_flat, _y_views = simulate_and_measure_multiview(
        x0_test, params=params, cameras=cameras, s_list=s_list, t_span=t_span, dt=dt,
        noise_std=noise_std, rng=rng
    )
    T, m = y_flat.shape

    Y = np.zeros((n_traj, T, m), dtype=np.float32)
    X0 = np.zeros((n_traj, 4), dtype=np.float64)

    # Reset RNG so dataset is reproducible and independent of the dry run.
    rng = np.random.default_rng(seed)
    for i in range(n_traj):
        x0 = sample_initial_condition(rng)
        X0[i] = x0
        t_i, _state_i, y_flat_i, _y_views_i = simulate_and_measure_multiview(
            x0, params=params, cameras=cameras, s_list=s_list, t_span=t_span, dt=dt,
            noise_std=noise_std, rng=rng
        )
        if len(t_i) != len(t) or np.max(np.abs(t_i - t)) > 1e-12:
            raise RuntimeError("Time grid mismatch across trajectories; check dt/t_span.")
        Y[i] = y_flat_i

    """ Add a velocity proxy so the learning code has access to (approximately)
    (y(t), y'(t))."""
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


    meta = {
        "n_traj": int(n_traj),
        "T": int(T),
        "m_raw": int(m),
        "m": int(Y_aug.shape[-1]),
        "dt": float(dt),
        "t_span": [float(t_span[0]), float(t_span[1])],
        "s_list": list(map(float, s_list)),
        "noise_std": float(noise_std),
        "n_cameras": int(len(cameras)),
        "camera_scales": [float(getattr(c, "scale", 1.0)) for c in cameras],
        "seed": int(seed),
        "n_max_lag": int(n_max_lag),
        "lag_choices": list(map(int, lag_choices)),
        "has_velocity_features": True,
        "pos_dim": int(m),                 # original measurement dimension (before velocity augmentation)
        "vel_dim": int(m),                 # same size, since Y_aug = [pos, vel]
        "feature_layout": "pos_then_vel",  # explicit ordering
        "lag_time": int(lag_time),         # store temporal lag used for time pairs

        "measurement_layout": "concat_views_then_markers_then_uv",
    }

    # Record full camera parameters needed to reproduce the measurement map.
    # Without this, any test script would have to guess camera extrinsics, which
    # generally makes I_\theta(y) incomparable across runs.
    meta["cameras"] = []
    for cam in cameras:
        cam_entry = {
            "model": cam.__class__.__name__,
            "R_wc": np.asarray(getattr(cam, "R_wc")).tolist(),
            "C_w": np.asarray(getattr(cam, "C_w")).tolist(),
        }
        # OrthoCamera fields
        if hasattr(cam, "scale"):
            cam_entry["scale"] = float(getattr(cam, "scale"))
        if hasattr(cam, "offset"):
            cam_entry["offset"] = np.asarray(getattr(cam, "offset")).tolist()
        # PinholeCamera fields (if ever used)
        if hasattr(cam, "fx"):
            cam_entry["fx"] = float(getattr(cam, "fx"))
        if hasattr(cam, "fy"):
            cam_entry["fy"] = float(getattr(cam, "fy"))
        if hasattr(cam, "cx"):
            cam_entry["cx"] = float(getattr(cam, "cx"))
        if hasattr(cam, "cy"):
            cam_entry["cy"] = float(getattr(cam, "cy"))
        meta["cameras"].append(cam_entry)

    # Save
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
    }
    if save_full_trajectories:
        payload["Y"] = Y  # raw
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
    # theta in (0, pi), phi arbitrary.
    # p_phi is conserved and controls precession; p_theta sets initial polar speed.
    x0 = [
        np.deg2rad(35.0),  # theta0
        np.deg2rad(10.0),  # phi0
        0.2,               # p_theta0
        0.6,               # p_phi0  (constant of motion)
    ]

    # Simulate
    t, state = simulate_spherical_pendulum(x0, t_span=(0.0, 12.0), dt=0.01, params=p)

    # Choose multiple points along the rod (as if you track several markers)
    # s=1 is the bob, s<1 are interior markers.
    s_list = [0.3, 0.6, 1.00]  # 3 points along the rod
    points_w = trajectory_points_world(state, l=p.l, s_list=s_list)  # (T,N,3)

    # Define a camera viewpoint (single fixed angle)
    # World-to-camera rotation: tilt down and yaw to get a generic view.
    R_wc = rotation_matrix_from_euler_xyz(rx=np.deg2rad(-20), ry=np.deg2rad(30), rz=np.deg2rad(0))
    C_w = np.array([0.0, 0.0, -3.0], dtype=float)  # camera located "behind" origin

    # Orthographic camera
    cam = OrthoCamera(R_wc=R_wc, C_w=C_w, scale=300.0, offset=np.array([320.0, 240.0]))

    # Pinhole camera:
    # cam = PinholeCamera(R_wc=R_wc, C_w=C_w, fx=900, fy=900, cx=320, cy=240)

    # Project to 2D "video measurements"
    y_img = project_trajectory(points_w, cam, noise_std=0.5)  # add pixel noise

    # At this point:
    # - state is the true (theta,phi,p_theta,p_phi) trajectory
    # - points_w are the 3D marker trajectories
    # - y_img are the observed 2D measurements
    # Example: generate a multi-view dataset with random time-lag pairs.
    # This writes an .npz file containing (Y0, Y1, traj_id, k0, k1, lag, ...)
    out_file = os.path.join(os.path.dirname(__file__), "spherical_pendulum_pairs_multiview_randomlag.npz")
    generate_multiview_randomlag_dataset_npz(
        out_path=out_file,
        n_traj=50,
        t_span=(0.0, 12.0),
        dt=0.02,
        params=p,
        s_list=(0.33, 0.66, 1.0),
        cameras=default_two_cameras(),
        noise_std=0.1,
        seed=0,
        n_max_lag=50,
        save_full_trajectories=True,
    )
    print(f"Wrote dataset: {out_file}")
