"""
spherical_pendulum_symplectic_data_collection.py

Generate training data for learning a flow-invariant 2-form (via a learned 1-form alpha)
from spherical pendulum measurement data.

This script builds samples of the form

    (x_k, xi_k, eta_k, x_{k+n}, xi_{k+n}, eta_{k+n})

where
    x_k   = (y_k, \dot y_k)                  in R^{2m}   (base point on data-state space)
    xi_k  = (y_k^j - y_k^i, \dot y_k^j - \dot y_k^i)     (tangent proxy)
    eta_k = (y_k^l - y_k^i, \dot y_k^l - \dot y_k^i)     (second tangent proxy)

Here i is a base trajectory and j,l are nearby trajectories generated from small
perturbations of the same initial condition.

The script intentionally reuses utilities from:
    Spherical_pendulum_data_collection.py
"""

import json
import os
from dataclasses import dataclass, asdict
from typing import Optional, Tuple, List

import numpy as np

import Spherical_pendulum_data_collection as sp


# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------

@dataclass
class BaseInitialConditionConfig:
    """
    Broaden phase-space coverage by stratifying base ICs over theta, p_theta, p_phi.
    phi is always sampled uniformly on [0, 2pi).
    """
    theta_min_deg: float = 10.0
    theta_max_deg: float = 170.0
    p_theta_range: Tuple[float, float] = (-3.0, 3.0)
    p_phi_range: Tuple[float, float] = (-3.0, 3.0)

    use_stratified: bool = True
    theta_bins: int = 6
    p_theta_bins: int = 4
    p_phi_bins: int = 4


@dataclass
class NeighborPerturbationConfig:
    """
    How nearby trajectories are generated around each base initial condition.
    """
    n_neighbors: int = 8

    # Fallback single scale
    scale: Tuple[float, float, float, float] = (0.01, 0.02, 0.03, 0.03)

    # Better: multi-scale mixture for richer tangent coverage
    scale_choices: Tuple[Tuple[float, float, float, float], ...] = (
        (0.005, 0.01, 0.015, 0.015),
        (0.010, 0.020, 0.030, 0.030),
        (0.020, 0.040, 0.060, 0.060),
    )
    scale_probs: Tuple[float, ...] = (0.4, 0.4, 0.2)

    # If True, generate +/- delta pairs whenever possible
    centered_pairs: bool = True

    theta_min_deg: float = 10.0
    theta_max_deg: float = 170.0
    max_tries_per_neighbor: int = 300


@dataclass
class TangentPairSamplingConfig:
    """
    How many distinct lag / tangent-pair samples to extract per bundle and time.
    """
    time_subsample_step: int = 2
    max_time_samples_per_bundle: Optional[int] = None

    # For each chosen time index k, draw this many distinct lags (if feasible)
    lag_repeats_per_time: int = 2

    # For each (k, k+n), draw this many distinct tangent pairs (if feasible)
    pairs_per_lag: int = 2

    # Reject nearly collinear tangent pairs
    min_angle_sin: float = 0.15


def _clip_wrap_ic(
    x: np.ndarray,
    theta_min_deg: float,
    theta_max_deg: float,
) -> np.ndarray:
    """Clamp theta away from singularities and wrap phi to [0,2pi)."""
    x = np.asarray(x, dtype=float).copy()
    th_min = np.deg2rad(theta_min_deg)
    th_max = np.deg2rad(theta_max_deg)
    x[0] = float(np.clip(x[0], th_min, th_max))
    x[1] = float(np.mod(x[1], 2.0 * np.pi))
    return x

# ---------------------------------------------------------------------
# Camera configuration
# ---------------------------------------------------------------------

@dataclass
class CameraModelConfig:
    """
    Select the measurement camera model without changing downstream network code.

    model:
        "orthographic" / "ortho"
        "pinhole" / "perspective"

    The default reproduces the old two-orthographic-camera setup.
    """
    model: str = "orthographic"

    # Shared camera geometry
    camera_distance: float = 4.0
    image_center: Tuple[float, float] = (320.0, 240.0)

    # Orthographic parameters
    ortho_scale: float = 300.0

    # Pinhole parameters
    fx: float = 900.0
    fy: float = 900.0
    z_min: float = 1e-6


@dataclass
class PinholeCamera:
    """
    Local fallback pinhole camera.

    This is used only if Spherical_pendulum_data_collection.py does not already
    define sp.PinholeCamera. It matches the same interface: camera.project(X_w).
    """
    R_wc: np.ndarray
    C_w: np.ndarray
    fx: float = 900.0
    fy: float = 900.0
    cx: float = 320.0
    cy: float = 240.0
    z_min: float = 1e-6

    def project(self, X_w):
        X_w = np.asarray(X_w, dtype=float)
        X_c = (self.R_wc @ (X_w - self.C_w).T).T
        z = np.maximum(X_c[..., 2], self.z_min)
        u = self.fx * (X_c[..., 0] / z) + self.cx
        v = self.fy * (X_c[..., 1] / z) + self.cy
        return np.stack([u, v], axis=-1)


def default_two_orthographic_cameras_from_config(cfg: CameraModelConfig):
    """
    Backwards-compatible two-view orthographic setup.
    """
    cx, cy = map(float, cfg.image_center)

    R1 = sp.rotation_matrix_from_euler_xyz(
        rx=np.deg2rad(-20.0),
        ry=np.deg2rad(30.0),
        rz=np.deg2rad(0.0),
    )
    C1 = np.array([0.0, 0.0, -float(cfg.camera_distance)], dtype=float)
    cam1 = sp.OrthoCamera(
        R_wc=R1,
        C_w=C1,
        scale=float(cfg.ortho_scale),
        offset=np.array([cx, cy], dtype=float),
    )

    R2 = sp.rotation_matrix_from_euler_xyz(
        rx=np.deg2rad(-15.0),
        ry=np.deg2rad(-35.0),
        rz=np.deg2rad(0.0),
    )
    C2 = np.array([0.0, 0.0, -float(cfg.camera_distance)], dtype=float)
    cam2 = sp.OrthoCamera(
        R_wc=R2,
        C_w=C2,
        scale=float(cfg.ortho_scale),
        offset=np.array([cx, cy], dtype=float),
    )

    return [cam1, cam2]


def default_two_pinhole_cameras_from_config(cfg: CameraModelConfig):
    """
    Two-view pinhole setup with the same nominal viewing directions as the old
    orthographic cameras.

    The camera center is placed at z=-camera_distance. With the default rotations
    and pendulum lengths used in your experiments, the pendulum remains in front
    of both cameras, so the perspective division is well behaved.
    """
    cx, cy = map(float, cfg.image_center)

    # Use sp.PinholeCamera if it exists; otherwise use the local fallback above.
    PinholeCls = getattr(sp, "PinholeCamera", PinholeCamera)

    R1 = sp.rotation_matrix_from_euler_xyz(
        rx=np.deg2rad(-20.0),
        ry=np.deg2rad(30.0),
        rz=np.deg2rad(0.0),
    )
    C1 = np.array([0.0, 0.0, -float(cfg.camera_distance)], dtype=float)
    cam1 = PinholeCls(
        R_wc=R1,
        C_w=C1,
        fx=float(cfg.fx),
        fy=float(cfg.fy),
        cx=float(cx),
        cy=float(cy),
        z_min=float(cfg.z_min),
    )

    R2 = sp.rotation_matrix_from_euler_xyz(
        rx=np.deg2rad(-15.0),
        ry=np.deg2rad(-35.0),
        rz=np.deg2rad(0.0),
    )
    C2 = np.array([0.0, 0.0, -float(cfg.camera_distance)], dtype=float)
    cam2 = PinholeCls(
        R_wc=R2,
        C_w=C2,
        fx=float(cfg.fx),
        fy=float(cfg.fy),
        cx=float(cx),
        cy=float(cy),
        z_min=float(cfg.z_min),
    )

    return [cam1, cam2]


def make_cameras_from_config(camera_cfg: Optional[CameraModelConfig] = None):
    """
    Factory used by the dataset generator.

    This keeps the old behavior by default:
        CameraModelConfig(model="orthographic")

    To switch to perspective measurements:
        CameraModelConfig(model="pinhole")
    """
    if camera_cfg is None:
        camera_cfg = CameraModelConfig()

    model = str(camera_cfg.model).strip().lower()

    if model in ("orthographic", "ortho"):
        return default_two_orthographic_cameras_from_config(camera_cfg)

    if model in ("pinhole", "perspective"):
        return default_two_pinhole_cameras_from_config(camera_cfg)

    raise ValueError(
        f"Unknown camera model {camera_cfg.model!r}. "
        "Use 'orthographic' or 'pinhole'."
    )


def infer_camera_family(cameras) -> str:
    names = [cam.__class__.__name__ for cam in cameras]
    unique = sorted(set(names))
    if len(unique) == 1:
        if unique[0] == "OrthoCamera":
            return "orthographic"
        if unique[0] == "PinholeCamera":
            return "pinhole"
        return unique[0]
    return "+".join(unique)


def _sample_from_bin(rng: np.random.Generator, lo: float, hi: float, n_bins: int, idx: int) -> float:
    edges = np.linspace(lo, hi, int(n_bins) + 1)
    idx = int(np.clip(idx, 0, n_bins - 1))
    return float(rng.uniform(edges[idx], edges[idx + 1]))


def sample_base_initial_condition(
    rng: np.random.Generator,
    cfg: BaseInitialConditionConfig,
    global_index: Optional[int] = None,
) -> np.ndarray:
    """
    Sample a base initial condition.

    If cfg.use_stratified=True and global_index is provided, this cycles through
    bins in (theta, p_theta, p_phi) to broaden phase-space coverage.
    """
    th_min = np.deg2rad(cfg.theta_min_deg)
    th_max = np.deg2rad(cfg.theta_max_deg)

    if (not cfg.use_stratified) or (global_index is None):
        theta = float(rng.uniform(th_min, th_max))
        phi = float(rng.uniform(0.0, 2.0 * np.pi))
        p_theta = float(rng.uniform(cfg.p_theta_range[0], cfg.p_theta_range[1]))
        p_phi = float(rng.uniform(cfg.p_phi_range[0], cfg.p_phi_range[1]))
        return np.array([theta, phi, p_theta, p_phi], dtype=float)

    n_th = int(cfg.theta_bins)
    n_pt = int(cfg.p_theta_bins)
    n_pp = int(cfg.p_phi_bins)
    n_cells = max(1, n_th * n_pt * n_pp)

    cell = int(global_index % n_cells)

    i_th = cell % n_th
    cell //= n_th
    i_pt = cell % n_pt
    i_pp = cell // n_pt

    theta = _sample_from_bin(rng, th_min, th_max, n_th, i_th)
    phi = float(rng.uniform(0.0, 2.0 * np.pi))
    p_theta = _sample_from_bin(rng, cfg.p_theta_range[0], cfg.p_theta_range[1], n_pt, i_pt)
    p_phi = _sample_from_bin(rng, cfg.p_phi_range[0], cfg.p_phi_range[1], n_pp, i_pp)

    return np.array([theta, phi, p_theta, p_phi], dtype=float)


def _sample_neighbor_scale(
    rng: np.random.Generator,
    cfg: NeighborPerturbationConfig,
) -> np.ndarray:
    if cfg.scale_choices is None or len(cfg.scale_choices) == 0:
        return np.asarray(cfg.scale, dtype=float)

    probs = np.asarray(cfg.scale_probs, dtype=float)
    probs = probs / probs.sum()
    idx = int(rng.choice(len(cfg.scale_choices), p=probs))
    sc = np.asarray(cfg.scale_choices[idx], dtype=float)
    if sc.shape != (4,):
        raise ValueError("Each neighbor scale choice must have shape (4,).")
    return sc


def sample_nearby_initial_conditions(
    x0_base: np.ndarray,
    rng: np.random.Generator,
    cfg: NeighborPerturbationConfig,
) -> np.ndarray:
    """
    Generate n_neighbors perturbed ICs around x0_base.

    Uses multi-scale perturbations. If centered_pairs=True, it tries to add +/- delta
    pairs around the base point to better cover tangent directions.
    """
    x0_base = np.asarray(x0_base, dtype=float)
    out = []
    tries = 0

    while len(out) < cfg.n_neighbors:
        if tries > cfg.max_tries_per_neighbor * max(1, cfg.n_neighbors):
            raise RuntimeError("Failed to sample enough nearby initial conditions.")
        tries += 1

        scale = _sample_neighbor_scale(rng, cfg)
        delta = rng.normal(size=(4,)) * scale
        if np.linalg.norm(delta) < 1e-12:
            continue

        if cfg.centered_pairs and (len(out) + 1 < cfg.n_neighbors):
            candidates = [x0_base + delta, x0_base - delta]
        else:
            candidates = [x0_base + delta]

        for x in candidates:
            x = _clip_wrap_ic(x, cfg.theta_min_deg, cfg.theta_max_deg)

            if np.linalg.norm(x - x0_base) < 1e-10:
                continue
            if any(np.linalg.norm(x - y) < 1e-10 for y in out):
                continue

            out.append(x)
            if len(out) >= cfg.n_neighbors:
                break

    return np.asarray(out, dtype=float)


def _sample_experiment_params(
    rng: np.random.Generator,
    n_experiments: int,
    m_range=(0.5, 2.0),
    l_range=(0.5, 2.0),
    g: float = 9.81,
):
    exps = []
    for _ in range(int(n_experiments)):
        m_i = float(rng.uniform(m_range[0], m_range[1]))
        l_i = float(rng.uniform(l_range[0], l_range[1]))
        exps.append(sp.SphericalPendulumParams(m=m_i, l=l_i, g=float(g)))
    return exps


def _marker_s_list_for_params(
    p_exp: sp.SphericalPendulumParams,
    s_list=(0.33, 0.66, 1.0),
    fixed_marker_radii: Optional[Tuple[float, ...]] = None,
):
    if fixed_marker_radii is None:
        return tuple(float(s) for s in s_list)

    radii = tuple(float(r) for r in fixed_marker_radii)
    if len(radii) == 0:
        raise ValueError("fixed_marker_radii must be non-empty if provided.")
    if any(r < 0.0 for r in radii):
        raise ValueError("fixed_marker_radii must be nonnegative.")
    if max(radii) > float(p_exp.l) + 1e-12:
        raise ValueError(
            f"Marker radius {max(radii):.6g} exceeds rod length l={p_exp.l:.6g}."
        )
    return tuple(float(r / p_exp.l) for r in radii)


def _simulate_augmented_measurement(
    x0: np.ndarray,
    params: sp.SphericalPendulumParams,
    cameras,
    s_list_internal,
    t_span,
    dt: float,
    noise_std: float,
    rng: np.random.Generator,
):
    t, state, y_raw, _y_views = sp.simulate_and_measure_multiview(
        x0=x0,
        params=params,
        cameras=cameras,
        s_list=s_list_internal,
        t_span=t_span,
        dt=dt,
        noise_std=noise_std,
        rng=rng,
    )
    y_aug = sp.add_velocity_features(y_raw[None, ...], dt=dt)[0]
    return t, state, y_raw.astype(np.float32), y_aug.astype(np.float32)


def _is_well_conditioned_pair(v1: np.ndarray, v2: np.ndarray, min_angle_sin: float) -> bool:
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 < 1e-12 or n2 < 1e-12:
        return False
    c = abs(float(np.dot(v1, v2) / (n1 * n2)))
    c = min(1.0, max(-1.0, c))
    s = np.sqrt(max(0.0, 1.0 - c * c))
    return bool(s >= float(min_angle_sin))


def _sample_well_conditioned_neighbor_pairs(
    rng: np.random.Generator,
    valid: np.ndarray,
    Xi_k: np.ndarray,      # (R, d)
    Xi_kp: np.ndarray,     # (R, d)
    n_pairs: int,
    min_angle_sin: float,
    max_tries_multiplier: int = 30,
) -> List[Tuple[int, int]]:
    """
    Sample up to n_pairs distinct neighbor-index pairs whose secants are not nearly
    collinear at either endpoint.
    """
    valid = np.asarray(valid, dtype=int)
    if valid.size < 2:
        return []

    chosen = []
    used = set()
    tries = 0
    max_tries = max_tries_multiplier * max(1, n_pairs)

    while len(chosen) < n_pairs and tries < max_tries:
        tries += 1
        r1 = int(rng.choice(valid))
        valid2 = valid[valid != r1]
        if valid2.size == 0:
            break
        r2 = int(rng.choice(valid2))

        key = (min(r1, r2), max(r1, r2))
        if key in used:
            continue

        if not _is_well_conditioned_pair(Xi_k[r1], Xi_k[r2], min_angle_sin):
            continue
        if not _is_well_conditioned_pair(Xi_kp[r1], Xi_kp[r2], min_angle_sin):
            continue

        used.add(key)
        chosen.append((r1, r2))

    return chosen


# ---------------------------------------------------------------------
# Main dataset generator
# ---------------------------------------------------------------------

def generate_symplectic_tangent_bundle_dataset_npz(
    out_path: str,
    n_base_traj: int = 240,
    t_span=(0.0, 12.0),
    dt: float = 0.02,
    params: sp.SphericalPendulumParams = sp.SphericalPendulumParams(),
    s_list=(0.33, 0.66, 1.0),
    fixed_marker_radii: Optional[Tuple[float, ...]] = None,
    max_tangent_norm: Optional[float] = None,
    cameras=None,
    camera_cfg: Optional[CameraModelConfig] = None,
    noise_std: float = 0.0,
    seed: int = 0,

    # random-lag sampling
    n_max_lag: int = 128,
    lag_choices=(4, 8, 16, 32, 64),

    # short-lag samples
    lag_time: int = 1,

    # broadened phase-space / tangent sampling
    base_ic_cfg: BaseInitialConditionConfig = BaseInitialConditionConfig(),
    neighbor_cfg: NeighborPerturbationConfig = NeighborPerturbationConfig(),
    tangent_pair_cfg: TangentPairSamplingConfig = TangentPairSamplingConfig(),

    # multi-experiment controls
    n_experiments: int = 1,
    m_range=(0.5, 2.0),
    l_range=(0.7, 1.5),
    vary_params_across_experiments: bool = True,

    save_full_bundles: bool = False,
):
    """
    Generate dataset for learning a flow-invariant 2-form using tangent-vector proxies.

    Core output samples are:
        X0, XI0, ETA0, X1, XI1, ETA1
    where each X* has shape (num_samples, d), d = 2*m_raw (position+velocity features),
    and XI*, ETA* are tangent vectors in the same ambient space.

    Also writes short-lag samples:
        X0_time, XI0_time, ETA0_time, X1_time, XI1_time, ETA1_time
    for optional temporal regularization.

    Notes
    -----
    - The base point x_k is always taken from the base trajectory in each local bundle.
    - Tangent vectors are approximated as differences of augmented measurements between
      nearby and base trajectories at equal times.
    - This is designed to support a loss involving:
          s_k = XI_k^T Ω(X_k) ETA_k
      and invariance of s_k along k -> k+n.
    """
    if cameras is None:
        cameras = make_cameras_from_config(camera_cfg)
    else:
        if camera_cfg is None:
            camera_cfg = CameraModelConfig(model="custom")

    lag_choices = tuple(int(x) for x in lag_choices)
    if len(lag_choices) > 0:
        n_max_lag = int(max(int(n_max_lag), max(lag_choices)))

    if neighbor_cfg.n_neighbors < 2:
        raise ValueError("neighbor_cfg.n_neighbors must be >= 2 (need two tangent vectors).")

    n_experiments = int(max(1, n_experiments))
    rng = np.random.default_rng(seed)

    # ------------------------------------------------------------
    # Experiment parameters (dry pass for sizing)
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
        exp_params_list = [sp.SphericalPendulumParams(m=params.m, l=params.l, g=params.g) for _ in range(n_experiments)]

    # validate fixed_marker_radii globally on dry pass
    if fixed_marker_radii is not None:
        fixed_marker_radii = tuple(float(r) for r in fixed_marker_radii)
        l_min_dry = min(float(p_i.l) for p_i in exp_params_list)
        if max(fixed_marker_radii) > l_min_dry + 1e-12:
            raise ValueError(
                f"fixed_marker_radii={fixed_marker_radii} do not fit on all rods. "
                f"Need max(radius) <= min experiment length = {l_min_dry:.6g}."
            )

    bundles_per_exp = np.full(n_experiments, n_base_traj // n_experiments, dtype=int)
    bundles_per_exp[: (n_base_traj % n_experiments)] += 1

    # Dry run to determine dimensions
    dry_params = exp_params_list[0]
    dry_s = _marker_s_list_for_params(dry_params, s_list=s_list, fixed_marker_radii=fixed_marker_radii)
    x0_test = sp.sample_initial_condition(rng)
    t_dry, _st_dry, y_raw_dry, y_aug_dry = _simulate_augmented_measurement(
        x0=x0_test,
        params=dry_params,
        cameras=cameras,
        s_list_internal=dry_s,
        t_span=t_span,
        dt=dt,
        noise_std=noise_std,
        rng=rng,
    )
    T = int(y_raw_dry.shape[0])
    m_raw = int(y_raw_dry.shape[1])
    d = int(y_aug_dry.shape[1])  # ambient dimension for x=(y,\dot y)

    if lag_time <= 0 or lag_time >= T:
        raise ValueError(f"lag_time must satisfy 1 <= lag_time < T; got lag_time={lag_time}, T={T}.")

    # ------------------------------------------------------------
    # Re-seed and re-sample experiments for exact reproducibility
    # ------------------------------------------------------------
    rng = np.random.default_rng(seed)
    if vary_params_across_experiments and n_experiments > 1:
        exp_params_list = _sample_experiment_params(
            rng=rng,
            n_experiments=n_experiments,
            m_range=m_range,
            l_range=l_range,
            g=params.g,
        )
    else:
        exp_params_list = [sp.SphericalPendulumParams(m=params.m, l=params.l, g=params.g) for _ in range(n_experiments)]

    if fixed_marker_radii is not None:
        l_min = min(float(p_i.l) for p_i in exp_params_list)
        if max(fixed_marker_radii) > l_min + 1e-12:
            raise ValueError(
                f"fixed_marker_radii={fixed_marker_radii} do not fit on all rods. "
                f"Need max(radius) <= min experiment length = {l_min:.6g}."
            )

    # ------------------------------------------------------------
    # Allocate bundle storage
    # ------------------------------------------------------------
    R = int(neighbor_cfg.n_neighbors)  # number of nearby trajectories per base
    n_members = 1 + R                  # base + neighbors

    # Full bundle storage (optionally saved)
    # Shapes:
    #   Y_aug_bundles[b, member, t, d]
    # where member=0 is base, member=1..R are neighbors
    Y_aug_bundles = np.zeros((n_base_traj, n_members, T, d), dtype=np.float32) if save_full_bundles else None
    Y_raw_bundles = np.zeros((n_base_traj, n_members, T, m_raw), dtype=np.float32) if save_full_bundles else None
    X0_bundle = np.zeros((n_base_traj, n_members, 4), dtype=np.float64)

    base_bundle_exp_id = np.zeros((n_base_traj,), dtype=np.int64)
    base_bundle_params = np.zeros((n_base_traj, 3), dtype=np.float64)  # (m,l,g)

    # ------------------------------------------------------------
    # Simulate all local bundles
    # ------------------------------------------------------------
    t_ref = None
    bundle_idx = 0
    for exp_id, (p_exp, n_this_exp) in enumerate(zip(exp_params_list, bundles_per_exp)):
        s_internal = _marker_s_list_for_params(
            p_exp, s_list=s_list, fixed_marker_radii=fixed_marker_radii
        )

        for _ in range(int(n_this_exp)):
            # base IC + neighbors
            x0_base = sample_base_initial_condition(
                rng=rng,
                cfg=base_ic_cfg,
                global_index=bundle_idx,
            )
            x0_neighbors = sample_nearby_initial_conditions(x0_base, rng, neighbor_cfg)

            x0_all = np.vstack([x0_base[None, :], x0_neighbors])  # (1+R,4)
            X0_bundle[bundle_idx] = x0_all
            base_bundle_exp_id[bundle_idx] = exp_id
            base_bundle_params[bundle_idx] = np.array([p_exp.m, p_exp.l, p_exp.g], dtype=np.float64)

            # simulate all members
            for member in range(n_members):
                t_i, _state_i, y_raw_i, y_aug_i = _simulate_augmented_measurement(
                    x0=x0_all[member],
                    params=p_exp,
                    cameras=cameras,
                    s_list_internal=s_internal,
                    t_span=t_span,
                    dt=dt,
                    noise_std=noise_std,
                    rng=rng,
                )

                if t_ref is None:
                    t_ref = t_i.astype(np.float64)
                else:
                    if len(t_i) != len(t_ref) or np.max(np.abs(t_i - t_ref)) > 1e-12:
                        raise RuntimeError("Time grid mismatch across simulated trajectories.")

                if save_full_bundles:
                    Y_raw_bundles[bundle_idx, member] = y_raw_i
                    Y_aug_bundles[bundle_idx, member] = y_aug_i

            if not save_full_bundles:
                # If not saving full bundles, we still need the augmented bundle in memory
                # to build samples; simulate-and-store locally then discard.
                # Recompute locally by simulating the same member list in the same order.
                # To avoid changing RNG flow, we instead store a temporary local array above.
                # Practical approach: always build a temporary local bundle array now.
                pass

            bundle_idx += 1

    if bundle_idx != n_base_traj:
        raise RuntimeError(f"Internal error: built {bundle_idx} bundles, expected {n_base_traj}.")

    # If save_full_bundles=False, we still need bundle arrays for sample construction.
    # Easiest robust solution: regenerate deterministically once more into local arrays.
    # This avoids changing the external output and keeps code simple/reproducible.
    if not save_full_bundles:
        rng2 = np.random.default_rng(seed)

        # resample experiments identically
        if vary_params_across_experiments and n_experiments > 1:
            exp_params_list_2 = _sample_experiment_params(
                rng=rng2,
                n_experiments=n_experiments,
                m_range=m_range,
                l_range=l_range,
                g=params.g,
            )
        else:
            exp_params_list_2 = [sp.SphericalPendulumParams(m=params.m, l=params.l, g=params.g) for _ in range(n_experiments)]

        Y_aug_bundles = np.zeros((n_base_traj, n_members, T, d), dtype=np.float32)

        b = 0
        for exp_id, (p_exp, n_this_exp) in enumerate(zip(exp_params_list_2, bundles_per_exp)):
            s_internal = _marker_s_list_for_params(
                p_exp, s_list=s_list, fixed_marker_radii=fixed_marker_radii
            )
            for _ in range(int(n_this_exp)):
                x0_base = sample_base_initial_condition(
                    rng=rng2,
                    cfg=base_ic_cfg,
                    global_index=b,
                )
                x0_neighbors = sample_nearby_initial_conditions(x0_base, rng2, neighbor_cfg)
                x0_all = np.vstack([x0_base[None, :], x0_neighbors])

                for member in range(n_members):
                    _t_i, _state_i, _y_raw_i, y_aug_i = _simulate_augmented_measurement(
                        x0=x0_all[member],
                        params=p_exp,
                        cameras=cameras,
                        s_list_internal=s_internal,
                        t_span=t_span,
                        dt=dt,
                        noise_std=noise_std,
                        rng=rng2,
                    )
                    Y_aug_bundles[b, member] = y_aug_i
                b += 1

        if b != n_base_traj:
            raise RuntimeError("Internal regeneration mismatch while building temporary bundles.")

    # ------------------------------------------------------------
    # Build tangent vectors from bundle differences
    # ------------------------------------------------------------
    # base = member 0, neighbors = members 1..R
    X_base = Y_aug_bundles[:, 0, :, :]               # (B,T,d)
    Xi_all = Y_aug_bundles[:, 1:, :, :] - X_base[:, None, :, :]  # (B,R,T,d)
    Xi_norm = np.linalg.norm(Xi_all, axis=-1)  # (B, R, T)

    B = n_base_traj

        # ------------------------------------------------------------
    # Build random-lag samples for symplectic invariance
    # ------------------------------------------------------------

    X0_list, X1_list = [], []
    XI0_list, XI1_list = [], []
    ETA0_list, ETA1_list = [], []
    bundle_id_list, exp_id_pairs_list = [], []
    k0_list, k1_list, lag_list = [], [], []
    xi_neighbor_idx_list, eta_neighbor_idx_list = [], []

    tau = None if max_tangent_norm is None else float(max_tangent_norm)

    for b in range(B):
        time_indices = np.arange(0, T - 1, int(max(1, tangent_pair_cfg.time_subsample_step)), dtype=int)
        if tangent_pair_cfg.max_time_samples_per_bundle is not None:
            m_keep = int(min(len(time_indices), tangent_pair_cfg.max_time_samples_per_bundle))
            if m_keep < len(time_indices):
                time_indices = np.sort(rng.choice(time_indices, size=m_keep, replace=False))

        for k in time_indices:
            max_lag_here = min(n_max_lag, (T - 1) - k)
            feasible_lags = [n for n in lag_choices if n <= max_lag_here]
            if len(feasible_lags) == 0:
                feasible_lags = [int(max(1, max_lag_here))]

            n_lags = min(int(tangent_pair_cfg.lag_repeats_per_time), len(feasible_lags))
            chosen_lags = rng.choice(feasible_lags, size=n_lags, replace=False)

            for n in np.atleast_1d(chosen_lags):
                n = int(n)
                kp = k + n

                if tau is None:
                    valid = np.arange(R, dtype=int)
                else:
                    valid = np.where((Xi_norm[b, :, k] <= tau) & (Xi_norm[b, :, kp] <= tau))[0]

                if valid.size < 2:
                    continue

                pair_choices = _sample_well_conditioned_neighbor_pairs(
                    rng=rng,
                    valid=valid,
                    Xi_k=Xi_all[b, :, k, :],
                    Xi_kp=Xi_all[b, :, kp, :],
                    n_pairs=int(tangent_pair_cfg.pairs_per_lag),
                    min_angle_sin=float(tangent_pair_cfg.min_angle_sin),
                )

                for r1, r2 in pair_choices:
                    X0_list.append(X_base[b, k])
                    X1_list.append(X_base[b, kp])

                    XI0_list.append(Xi_all[b, r1, k])
                    XI1_list.append(Xi_all[b, r1, kp])

                    ETA0_list.append(Xi_all[b, r2, k])
                    ETA1_list.append(Xi_all[b, r2, kp])

                    bundle_id_list.append(b)
                    exp_id_pairs_list.append(int(base_bundle_exp_id[b]))
                    k0_list.append(k)
                    k1_list.append(kp)
                    lag_list.append(n)
                    xi_neighbor_idx_list.append(r1)
                    eta_neighbor_idx_list.append(r2)

    # Stack into arrays
    if len(X0_list) == 0:
        raise RuntimeError(
            "No valid random-lag samples produced. "
            "Try increasing max_tangent_norm, reducing t_span, or decreasing neighbor perturbation scale."
        )

    X0 = np.asarray(X0_list, dtype=np.float32)
    X1 = np.asarray(X1_list, dtype=np.float32)
    XI0 = np.asarray(XI0_list, dtype=np.float32)
    XI1 = np.asarray(XI1_list, dtype=np.float32)
    ETA0 = np.asarray(ETA0_list, dtype=np.float32)
    ETA1 = np.asarray(ETA1_list, dtype=np.float32)

    bundle_id = np.asarray(bundle_id_list, dtype=np.int64)
    exp_id_pairs = np.asarray(exp_id_pairs_list, dtype=np.int64)
    k0 = np.asarray(k0_list, dtype=np.int64)
    k1 = np.asarray(k1_list, dtype=np.int64)
    lag = np.asarray(lag_list, dtype=np.int64)
    xi_neighbor_idx = np.asarray(xi_neighbor_idx_list, dtype=np.int64)
    eta_neighbor_idx = np.asarray(eta_neighbor_idx_list, dtype=np.int64)

        # ------------------------------------------------------------
    # Build short-lag samples (optional temporal regularization)
    # ------------------------------------------------------------
    X0t_list, X1t_list = [], []
    XI0t_list, XI1t_list = [], []
    ETA0t_list, ETA1t_list = [], []
    bundle_idt_list, exp_idt_list = [], []
    k0t_list, k1t_list = [], []
    xi_idx_t_list, eta_idx_t_list = [], []

    for b in range(B):
        time_indices = np.arange(0, T - lag_time, int(max(1, tangent_pair_cfg.time_subsample_step)), dtype=int)
        if tangent_pair_cfg.max_time_samples_per_bundle is not None:
            m_keep = int(min(len(time_indices), tangent_pair_cfg.max_time_samples_per_bundle))
            if m_keep < len(time_indices):
                time_indices = np.sort(rng.choice(time_indices, size=m_keep, replace=False))

        for k in time_indices:
            kp = k + lag_time

            if tau is None:
                valid = np.arange(R, dtype=int)
            else:
                valid = np.where((Xi_norm[b, :, k] <= tau) & (Xi_norm[b, :, kp] <= tau))[0]

            if valid.size < 2:
                continue

            pair_choices = _sample_well_conditioned_neighbor_pairs(
                rng=rng,
                valid=valid,
                Xi_k=Xi_all[b, :, k, :],
                Xi_kp=Xi_all[b, :, kp, :],
                n_pairs=int(tangent_pair_cfg.pairs_per_lag),
                min_angle_sin=float(tangent_pair_cfg.min_angle_sin),
            )

            for r1, r2 in pair_choices:
                X0t_list.append(X_base[b, k])
                X1t_list.append(X_base[b, kp])

                XI0t_list.append(Xi_all[b, r1, k])
                XI1t_list.append(Xi_all[b, r1, kp])

                ETA0t_list.append(Xi_all[b, r2, k])
                ETA1t_list.append(Xi_all[b, r2, kp])

                bundle_idt_list.append(b)
                exp_idt_list.append(int(base_bundle_exp_id[b]))
                k0t_list.append(k)
                k1t_list.append(kp)
                xi_idx_t_list.append(r1)
                eta_idx_t_list.append(r2)

    if len(X0t_list) == 0:
        raise RuntimeError(
            "No valid short-lag samples produced. "
            "Try increasing max_tangent_norm, reducing t_span, or decreasing neighbor perturbation scale."
        )

    X0_time = np.asarray(X0t_list, dtype=np.float32)
    X1_time = np.asarray(X1t_list, dtype=np.float32)
    XI0_time = np.asarray(XI0t_list, dtype=np.float32)
    XI1_time = np.asarray(XI1t_list, dtype=np.float32)
    ETA0_time = np.asarray(ETA0t_list, dtype=np.float32)
    ETA1_time = np.asarray(ETA1t_list, dtype=np.float32)

    bundle_id_time = np.asarray(bundle_idt_list, dtype=np.int64)
    exp_id_time_pairs = np.asarray(exp_idt_list, dtype=np.int64)
    k0_time = np.asarray(k0t_list, dtype=np.int64)
    k1_time = np.asarray(k1t_list, dtype=np.int64)
    lag_time_arr = np.full((len(X0t_list),), int(lag_time), dtype=np.int64)
    xi_neighbor_idx_time = np.asarray(xi_idx_t_list, dtype=np.int64)
    eta_neighbor_idx_time = np.asarray(eta_idx_t_list, dtype=np.int64)

    # ------------------------------------------------------------
    # Metadata
    # ------------------------------------------------------------
    meta = {
        "dataset_type": "symplectic_tangent_bundle_pairs",
        "description": (
            "Base points x=(y,dy/dt) with two tangent proxies xi,eta from nearby trajectories; "
            "random-lag and short-lag paired samples for learning a flow-invariant 2-form."
        ),
        "n_base_traj": int(n_base_traj),
        "n_neighbors_per_base": int(R),
        "n_members_per_bundle": int(n_members),
        "T": int(T),
        "m_raw": int(m_raw),
        "d": int(d),  # ambient dim of x=(y,dy/dt)
        "pos_dim": int(m_raw),
        "vel_dim": int(m_raw),
        "feature_layout": "pos_then_vel",
        "tangent_layout": "same_as_x_dim",
        "dt": float(dt),
        "t_span": [float(t_span[0]), float(t_span[1])],
        "noise_std": float(noise_std),
        "lag_choices": list(map(int, lag_choices)),
        "n_max_lag": int(n_max_lag),
        "lag_time": int(lag_time),
        "max_tangent_norm": None if max_tangent_norm is None else float(max_tangent_norm),
        "base_initial_condition": {
            "theta_min_deg": float(base_ic_cfg.theta_min_deg),
            "theta_max_deg": float(base_ic_cfg.theta_max_deg),
            "p_theta_range": list(map(float, base_ic_cfg.p_theta_range)),
            "p_phi_range": list(map(float, base_ic_cfg.p_phi_range)),
            "use_stratified": bool(base_ic_cfg.use_stratified),
            "theta_bins": int(base_ic_cfg.theta_bins),
            "p_theta_bins": int(base_ic_cfg.p_theta_bins),
            "p_phi_bins": int(base_ic_cfg.p_phi_bins),
        },
        "seed": int(seed),
        "measurement_layout": "concat_views_then_markers_then_uv",
        "n_cameras": int(len(cameras)),
        "camera_model_family": infer_camera_family(cameras),
        "camera_config": None if camera_cfg is None else asdict(camera_cfg),
        "camera_scales": [float(getattr(c, "scale", 1.0)) for c in cameras],
        "marker_parameterization": "absolute_radii" if fixed_marker_radii is not None else "fractional_s_list",
        "s_list": list(map(float, s_list)),
        "fixed_marker_radii": None if fixed_marker_radii is None else list(map(float, fixed_marker_radii)),
                "neighbor_perturbation": {
            "n_neighbors": int(neighbor_cfg.n_neighbors),
            "scale": list(map(float, neighbor_cfg.scale)),
            "scale_choices": [list(map(float, s)) for s in neighbor_cfg.scale_choices],
            "scale_probs": list(map(float, neighbor_cfg.scale_probs)),
            "centered_pairs": bool(neighbor_cfg.centered_pairs),
            "theta_min_deg": float(neighbor_cfg.theta_min_deg),
            "theta_max_deg": float(neighbor_cfg.theta_max_deg),
        },
        "tangent_pair_sampling": {
            "time_subsample_step": int(tangent_pair_cfg.time_subsample_step),
            "max_time_samples_per_bundle": None if tangent_pair_cfg.max_time_samples_per_bundle is None else int(tangent_pair_cfg.max_time_samples_per_bundle),
            "lag_repeats_per_time": int(tangent_pair_cfg.lag_repeats_per_time),
            "pairs_per_lag": int(tangent_pair_cfg.pairs_per_lag),
            "min_angle_sin": float(tangent_pair_cfg.min_angle_sin),
        },

        # Multi-experiment bookkeeping
        "multi_experiment": bool(n_experiments > 1 and vary_params_across_experiments),
        "n_experiments": int(n_experiments),
        "m_range": [float(m_range[0]), float(m_range[1])],
        "l_range": [float(l_range[0]), float(l_range[1])],
        "g_fixed": float(params.g),
        "experiments": [
            {"exp_id": int(i), "m": float(p_i.m), "l": float(p_i.l), "g": float(p_i.g), "n_base_traj": int(bundles_per_exp[i])}
            for i, p_i in enumerate(exp_params_list)
        ],
    }

    # camera metadata for reproducibility
    meta["cameras"] = []
    for cam in cameras:
        entry = {
            "model": cam.__class__.__name__,
            "R_wc": np.asarray(getattr(cam, "R_wc")).tolist(),
            "C_w": np.asarray(getattr(cam, "C_w")).tolist(),
        }
        if hasattr(cam, "scale"):
            entry["scale"] = float(getattr(cam, "scale"))
        if hasattr(cam, "offset"):
            entry["offset"] = np.asarray(getattr(cam, "offset")).tolist()
        if hasattr(cam, "fx"):
            entry["fx"] = float(getattr(cam, "fx"))
        if hasattr(cam, "fy"):
            entry["fy"] = float(getattr(cam, "fy"))
        if hasattr(cam, "cx"):
            entry["cx"] = float(getattr(cam, "cx"))
        if hasattr(cam, "cy"):
            entry["cy"] = float(getattr(cam, "cy"))
        meta["cameras"].append(entry)

    # ------------------------------------------------------------
    # Save
    # ------------------------------------------------------------
    payload = {
        # Random-lag symplectic samples
        "X0": X0,           # base point x_k
        "XI0": XI0,         # tangent vector xi_k
        "ETA0": ETA0,       # tangent vector eta_k
        "X1": X1,           # base point x_{k+n}
        "XI1": XI1,         # tangent vector xi_{k+n}
        "ETA1": ETA1,       # tangent vector eta_{k+n}

        "bundle_id": bundle_id,
        "exp_id_pairs": exp_id_pairs,
        "k0": k0,
        "k1": k1,
        "lag": lag,
        "xi_neighbor_idx": xi_neighbor_idx,
        "eta_neighbor_idx": eta_neighbor_idx,

        # Short-lag temporal samples
        "X0_time": X0_time,
        "XI0_time": XI0_time,
        "ETA0_time": ETA0_time,
        "X1_time": X1_time,
        "XI1_time": XI1_time,
        "ETA1_time": ETA1_time,

        "bundle_id_time": bundle_id_time,
        "exp_id_time_pairs": exp_id_time_pairs,
        "k0_time": k0_time,
        "k1_time": k1_time,
        "lag_time": lag_time_arr,
        "xi_neighbor_idx_time": xi_neighbor_idx_time,
        "eta_neighbor_idx_time": eta_neighbor_idx_time,

        # Bundle-level provenance
        "x0_bundle": X0_bundle,                    # (B, 1+R, 4)
        "exp_id_by_bundle": base_bundle_exp_id,    # (B,)
        "params_by_bundle": base_bundle_params,    # (B,3) -> [m,l,g]

        # global
        "t": t_ref.astype(np.float64),
        "meta_json": json.dumps(meta),
    }

    if save_full_bundles:
        payload["Y_aug_bundles"] = Y_aug_bundles   # (B,1+R,T,d)
        payload["Y_raw_bundles"] = Y_raw_bundles   # (B,1+R,T,m_raw)

    np.savez_compressed(out_path, **payload)
    return out_path


# ---------------------------------------------------------------------
# Example usage
# ---------------------------------------------------------------------

if __name__ == "__main__":
    out_file = os.path.join(
        os.path.dirname(__file__),
        "spherical_pendulum_symplectic_tangent_pairs_multi_exp_richer.npz"
    )

    out_path = generate_symplectic_tangent_bundle_dataset_npz(
        out_path=out_file,

        # Use more bundles than before; symplectic learning needs more local tangent coverage.
        n_base_traj=800,

        base_ic_cfg=BaseInitialConditionConfig(
            theta_min_deg=15.0,
            theta_max_deg=165.0,
            p_theta_range=(-2.0, 2.0),
            p_phi_range=(-2.0, 2.0),
            use_stratified=True,
            theta_bins=8,
            p_theta_bins=5,
            p_phi_bins=5,
        ),

        neighbor_cfg=NeighborPerturbationConfig(
            n_neighbors=10,
            scale=(0.005, 0.010, 0.015, 0.015),
            scale_choices=(
                (0.0025, 0.0050, 0.0075, 0.0075),
                (0.0050, 0.0100, 0.0150, 0.0150),
                (0.0100, 0.0200, 0.0300, 0.0300),
            ),
            scale_probs=(0.5, 0.35, 0.15),
            centered_pairs=True,
            theta_min_deg=15.0,
            theta_max_deg=165.0,
        ),

        tangent_pair_cfg=TangentPairSamplingConfig(
            time_subsample_step=2,
            max_time_samples_per_bundle=160,
            lag_repeats_per_time=2,
            pairs_per_lag=3,
            min_angle_sin=0.2,
        ),

        # Dynamics
        t_span=(0.0, 10.0),
        dt=0.02,
        params=sp.SphericalPendulumParams(m=1.0, l=1.0, g=9.81),

        # Marker layout
        s_list=(0.33, 0.66, 1.0),       # ignored when fixed_marker_radii is set
        fixed_marker_radii=(0.2, 0.4, 0.6),

        # Pinhole measurements
        camera_cfg=CameraModelConfig(
            model="pinhole",
            camera_distance=5.0,
            fx=900.0,
            fy=900.0,
            image_center=(320.0, 240.0),
            z_min=1e-6,
        ),
        cameras=None,

        # Keep this zero until the clean benchmark works.
        noise_std=0.0,
        seed=0,

        # Locality filter. If too few samples are generated, relax this upward.
        max_tangent_norm=20.0,

        # Shorter lags first. Add longer lags only after this works.
        n_max_lag=32,
        lag_choices=(1, 2, 4, 8, 16, 32),
        lag_time=1,

        # First benchmark: single fixed experiment.
        n_experiments=1,
        m_range=(1.0, 1.0),
        l_range=(1.0, 1.0),
        vary_params_across_experiments=False,

        save_full_bundles=False,
    )

    print(f"Wrote dataset: {out_path}")