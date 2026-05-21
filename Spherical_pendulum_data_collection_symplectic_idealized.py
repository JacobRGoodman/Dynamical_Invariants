"""
Idealized spherical pendulum symplectic data generator.

This version is intentionally simplified for debugging training stability.
It removes most confounders present in the original pipeline:

- single fixed physical system by default
- true simulator state used as features by default
- centered perturbations (+delta / -delta) instead of one-sided neighbors
- short lags only by default
- tangent normalization
- collinearity filtering for tangent pairs
- tighter exclusion of coordinate singularities
- optional saving of full bundles for inspection

The core sample format is unchanged conceptually:

    (x_k, xi_k, eta_k, x_{k+n}, xi_{k+n}, eta_{k+n})

but here x is, by default, the true simulator state rather than measurement-derived
features, and xi, eta are centered secant approximations to tangent directions.
"""

import json
import os
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

import Spherical_pendulum_data_collection as sp


@dataclass
class CenteredPerturbationConfig:
    """Configuration for centered tangent construction using +/- perturbations."""
    scale: Tuple[float, float, float, float] = (1e-3, 1e-3, 1e-3, 1e-3)
    theta_min_deg: float = 30.0
    theta_max_deg: float = 150.0
    max_tries: int = 200
    min_pair_separation: float = 1e-10


@dataclass
class TangentFilterConfig:
    """Filters and normalization for tangent-pair construction."""
    max_tangent_norm: Optional[float] = 0.05
    min_tangent_norm: float = 1e-8
    normalize_tangents: bool = True
    max_abs_cos_angle: float = 0.95


@dataclass
class FeatureConfig:
    """Choose which feature representation is used for x."""
    use_true_state: bool = True
    use_measurements: bool = False
    use_fd_velocity_on_measurements: bool = False

    def validate(self) -> None:
        modes = int(self.use_true_state) + int(self.use_measurements)
        if modes != 1:
            raise ValueError("Exactly one of use_true_state or use_measurements must be True.")
        if self.use_fd_velocity_on_measurements and not self.use_measurements:
            raise ValueError("use_fd_velocity_on_measurements requires use_measurements=True.")


# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------

def _clip_wrap_ic(
    x: np.ndarray,
    theta_min_deg: float,
    theta_max_deg: float,
) -> np.ndarray:
    """Clamp theta away from singularities and wrap phi to [0, 2pi)."""
    x = np.asarray(x, dtype=float).copy()
    th_min = np.deg2rad(theta_min_deg)
    th_max = np.deg2rad(theta_max_deg)
    x[0] = float(np.clip(x[0], th_min, th_max))
    x[1] = float(np.mod(x[1], 2.0 * np.pi))
    return x


def _sample_delta(
    rng: np.random.Generator,
    scale: np.ndarray,
) -> np.ndarray:
    """Sample one perturbation vector."""
    return rng.normal(size=(4,)) * scale


def sample_centered_initial_condition_bundle(
    x0_base: np.ndarray,
    rng: np.random.Generator,
    cfg: CenteredPerturbationConfig,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build a centered local bundle:
        [base, +d1, -d1, +d2, -d2]

    Returns
    -------
    x0_all : (5, 4)
        Initial conditions for base and the four perturbed trajectories.
    deltas : (2, 4)
        The raw perturbations d1, d2 used before clipping/wrapping.
    """
    x0_base = np.asarray(x0_base, dtype=float)
    scale = np.asarray(cfg.scale, dtype=float)
    if scale.shape != (4,):
        raise ValueError("Centered perturbation scale must have shape (4,).")

    for _ in range(cfg.max_tries):
        d1 = _sample_delta(rng, scale)
        d2 = _sample_delta(rng, scale)

        if np.linalg.norm(d1) < cfg.min_pair_separation:
            continue
        if np.linalg.norm(d2) < cfg.min_pair_separation:
            continue
        if np.linalg.norm(d1 - d2) < cfg.min_pair_separation:
            continue
        if np.linalg.norm(d1 + d2) < cfg.min_pair_separation:
            continue

        x_p1 = _clip_wrap_ic(x0_base + d1, cfg.theta_min_deg, cfg.theta_max_deg)
        x_m1 = _clip_wrap_ic(x0_base - d1, cfg.theta_min_deg, cfg.theta_max_deg)
        x_p2 = _clip_wrap_ic(x0_base + d2, cfg.theta_min_deg, cfg.theta_max_deg)
        x_m2 = _clip_wrap_ic(x0_base - d2, cfg.theta_min_deg, cfg.theta_max_deg)

        x0_all = np.stack([x0_base, x_p1, x_m1, x_p2, x_m2], axis=0)

        # Avoid accidental duplicates after clipping/wrapping.
        ok = True
        for i in range(x0_all.shape[0]):
            for j in range(i + 1, x0_all.shape[0]):
                if np.linalg.norm(x0_all[i] - x0_all[j]) < cfg.min_pair_separation:
                    ok = False
                    break
            if not ok:
                break

        if ok:
            return x0_all, np.stack([d1, d2], axis=0)

    raise RuntimeError("Failed to sample a valid centered perturbation bundle.")


def _simulate_features(
    x0: np.ndarray,
    params: sp.SphericalPendulumParams,
    cameras,
    s_list,
    t_span,
    dt: float,
    noise_std: float,
    rng: np.random.Generator,
    feature_cfg: FeatureConfig,
):
    """
    Simulate one trajectory and return:
        t, state, y_raw, feats

    feats is chosen according to feature_cfg.
    """
    t, state, y_raw, _y_views = sp.simulate_and_measure_multiview(
        x0=x0,
        params=params,
        cameras=cameras,
        s_list=s_list,
        t_span=t_span,
        dt=dt,
        noise_std=noise_std,
        rng=rng,
    )

    state = np.asarray(state, dtype=np.float32)
    y_raw = np.asarray(y_raw, dtype=np.float32)

    if feature_cfg.use_true_state:
        feats = state
    elif feature_cfg.use_measurements:
        feats = y_raw
        if feature_cfg.use_fd_velocity_on_measurements:
            feats = sp.add_velocity_features(feats[None, ...], dt=dt)[0].astype(np.float32)
    else:
        raise RuntimeError("Invalid FeatureConfig.")

    return np.asarray(t, dtype=np.float64), state, y_raw, np.asarray(feats, dtype=np.float32)


def _normalize(v: np.ndarray, eps: float = 1e-12) -> Tuple[np.ndarray, float]:
    n = float(np.linalg.norm(v))
    return v / (n + eps), n


def _pair_geometry_ok(
    xi: np.ndarray,
    eta: np.ndarray,
    cfg: TangentFilterConfig,
) -> Tuple[bool, float, float, float]:
    """
    Check tangent norms and angle quality.

    Returns
    -------
    ok, n_xi, n_eta, cosang
    """
    n_xi = float(np.linalg.norm(xi))
    n_eta = float(np.linalg.norm(eta))

    if n_xi < cfg.min_tangent_norm or n_eta < cfg.min_tangent_norm:
        return False, n_xi, n_eta, np.nan

    if cfg.max_tangent_norm is not None:
        if n_xi > cfg.max_tangent_norm or n_eta > cfg.max_tangent_norm:
            return False, n_xi, n_eta, np.nan

    cosang = float(np.dot(xi, eta) / (n_xi * n_eta))
    cosang = float(np.clip(cosang, -1.0, 1.0))
    if abs(cosang) > cfg.max_abs_cos_angle:
        return False, n_xi, n_eta, cosang

    return True, n_xi, n_eta, cosang


# ---------------------------------------------------------------------
# Main dataset generator
# ---------------------------------------------------------------------

def generate_symplectic_tangent_bundle_dataset_npz(
    out_path: str,
    n_base_traj: int = 200,
    t_span=(0.0, 2.0),
    dt: float = 0.02,
    params: sp.SphericalPendulumParams = sp.SphericalPendulumParams(m=1.0, l=1.0, g=9.81),
    s_list=(0.33, 0.66, 1.0),
    cameras=None,
    noise_std: float = 0.0,
    seed: int = 0,
    lag_choices=(1, 2, 4),
    lag_time: int = 1,
    centered_cfg: CenteredPerturbationConfig = CenteredPerturbationConfig(),
    tangent_cfg: TangentFilterConfig = TangentFilterConfig(),
    feature_cfg: FeatureConfig = FeatureConfig(),
    time_subsample_step: int = 5,
    save_full_bundles: bool = True,
):
    """
    Generate an idealized debugging dataset for learning a flow-invariant 2-form.

    Key design choices in this simplified version:
    - single fixed physical system
    - true simulator state used by default for x
    - tangent directions built from centered +/- perturbations
    - short lags only
    - tangent normalization and collinearity filtering
    """
    feature_cfg.validate()

    if cameras is None:
        cameras = sp.default_two_cameras()

    lag_choices = tuple(sorted({int(x) for x in lag_choices if int(x) >= 1}))
    if len(lag_choices) == 0:
        raise ValueError("lag_choices must contain at least one positive lag.")
    if time_subsample_step <= 0:
        raise ValueError("time_subsample_step must be >= 1.")

    rng = np.random.default_rng(seed)

    # Dry run for dimensions.
    x0_test = sp.sample_initial_condition(rng)
    t_dry, state_dry, y_raw_dry, feats_dry = _simulate_features(
        x0=x0_test,
        params=params,
        cameras=cameras,
        s_list=s_list,
        t_span=t_span,
        dt=dt,
        noise_std=noise_std,
        rng=rng,
        feature_cfg=feature_cfg,
    )
    T = int(feats_dry.shape[0])
    d = int(feats_dry.shape[1])
    state_dim = int(state_dry.shape[1])
    meas_dim = int(y_raw_dry.shape[1])

    if lag_time <= 0 or lag_time >= T:
        raise ValueError(f"lag_time must satisfy 1 <= lag_time < T; got lag_time={lag_time}, T={T}.")
    if max(lag_choices) >= T:
        raise ValueError(f"All lag choices must be < T={T}; got max lag {max(lag_choices)}.")

    n_members = 5  # [base, +d1, -d1, +d2, -d2]

    Y_feat_bundles = np.zeros((n_base_traj, n_members, T, d), dtype=np.float32)
    Y_state_bundles = np.zeros((n_base_traj, n_members, T, state_dim), dtype=np.float32) if save_full_bundles else None
    Y_meas_bundles = np.zeros((n_base_traj, n_members, T, meas_dim), dtype=np.float32) if save_full_bundles else None
    X0_bundle = np.zeros((n_base_traj, n_members, 4), dtype=np.float64)
    perturbations_by_bundle = np.zeros((n_base_traj, 2, 4), dtype=np.float64)

    t_ref = None

    # Simulate all bundles.
    for b in range(n_base_traj):
        x0_base = sp.sample_initial_condition(rng)
        x0_base = _clip_wrap_ic(x0_base, centered_cfg.theta_min_deg, centered_cfg.theta_max_deg)
        x0_all, deltas = sample_centered_initial_condition_bundle(x0_base, rng, centered_cfg)

        X0_bundle[b] = x0_all
        perturbations_by_bundle[b] = deltas

        for member in range(n_members):
            t_i, state_i, y_raw_i, feat_i = _simulate_features(
                x0=x0_all[member],
                params=params,
                cameras=cameras,
                s_list=s_list,
                t_span=t_span,
                dt=dt,
                noise_std=noise_std,
                rng=rng,
                feature_cfg=feature_cfg,
            )

            if t_ref is None:
                t_ref = t_i
            else:
                if len(t_i) != len(t_ref) or np.max(np.abs(t_i - t_ref)) > 1e-12:
                    raise RuntimeError("Time grid mismatch across simulated trajectories.")

            Y_feat_bundles[b, member] = feat_i
            if save_full_bundles:
                Y_state_bundles[b, member] = state_i
                Y_meas_bundles[b, member] = y_raw_i

    # Base point and centered secant tangent proxies.
    X_base = Y_feat_bundles[:, 0, :, :]              # (B,T,d)
    X_plus1 = Y_feat_bundles[:, 1, :, :]
    X_minus1 = Y_feat_bundles[:, 2, :, :]
    X_plus2 = Y_feat_bundles[:, 3, :, :]
    X_minus2 = Y_feat_bundles[:, 4, :, :]

    XI_all = 0.5 * (X_plus1 - X_minus1)              # (B,T,d)
    ETA_all = 0.5 * (X_plus2 - X_minus2)             # (B,T,d)

    # Build random-lag samples.
    X0_list, X1_list = [], []
    XI0_list, XI1_list = [], []
    ETA0_list, ETA1_list = [], []
    bundle_id_list = []
    k0_list, k1_list, lag_list = [], [], []
    xi_norm0_list, xi_norm1_list = [], []
    eta_norm0_list, eta_norm1_list = [], []
    cosang0_list, cosang1_list = [], []

    for b in range(n_base_traj):
        for k in range(0, T - 1, time_subsample_step):
            feasible_lags = [n for n in lag_choices if (k + n) < T]
            if not feasible_lags:
                continue
            n = int(rng.choice(feasible_lags))
            kp = k + n

            xi0 = XI_all[b, k].copy()
            xi1 = XI_all[b, kp].copy()
            eta0 = ETA_all[b, k].copy()
            eta1 = ETA_all[b, kp].copy()

            ok0, nxi0, neta0, c0 = _pair_geometry_ok(xi0, eta0, tangent_cfg)
            ok1, nxi1, neta1, c1 = _pair_geometry_ok(xi1, eta1, tangent_cfg)
            if not (ok0 and ok1):
                continue

            if tangent_cfg.normalize_tangents:
                xi0, _ = _normalize(xi0)
                xi1, _ = _normalize(xi1)
                eta0, _ = _normalize(eta0)
                eta1, _ = _normalize(eta1)

            X0_list.append(X_base[b, k])
            X1_list.append(X_base[b, kp])
            XI0_list.append(xi0)
            XI1_list.append(xi1)
            ETA0_list.append(eta0)
            ETA1_list.append(eta1)
            bundle_id_list.append(b)
            k0_list.append(k)
            k1_list.append(kp)
            lag_list.append(n)
            xi_norm0_list.append(nxi0)
            xi_norm1_list.append(nxi1)
            eta_norm0_list.append(neta0)
            eta_norm1_list.append(neta1)
            cosang0_list.append(c0)
            cosang1_list.append(c1)

    if len(X0_list) == 0:
        raise RuntimeError(
            "No valid random-lag samples produced. Try reducing lag, reducing perturbation scale, "
            "or loosening tangent filters slightly."
        )

    # Build short-lag temporal samples.
    X0t_list, X1t_list = [], []
    XI0t_list, XI1t_list = [], []
    ETA0t_list, ETA1t_list = [], []
    bundle_idt_list = []
    k0t_list, k1t_list = [], []
    xi_norm0t_list, xi_norm1t_list = [], []
    eta_norm0t_list, eta_norm1t_list = [], []
    cosang0t_list, cosang1t_list = [], []

    for b in range(n_base_traj):
        for k in range(0, T - lag_time, time_subsample_step):
            kp = k + lag_time

            xi0 = XI_all[b, k].copy()
            xi1 = XI_all[b, kp].copy()
            eta0 = ETA_all[b, k].copy()
            eta1 = ETA_all[b, kp].copy()

            ok0, nxi0, neta0, c0 = _pair_geometry_ok(xi0, eta0, tangent_cfg)
            ok1, nxi1, neta1, c1 = _pair_geometry_ok(xi1, eta1, tangent_cfg)
            if not (ok0 and ok1):
                continue

            if tangent_cfg.normalize_tangents:
                xi0, _ = _normalize(xi0)
                xi1, _ = _normalize(xi1)
                eta0, _ = _normalize(eta0)
                eta1, _ = _normalize(eta1)

            X0t_list.append(X_base[b, k])
            X1t_list.append(X_base[b, kp])
            XI0t_list.append(xi0)
            XI1t_list.append(xi1)
            ETA0t_list.append(eta0)
            ETA1t_list.append(eta1)
            bundle_idt_list.append(b)
            k0t_list.append(k)
            k1t_list.append(kp)
            xi_norm0t_list.append(nxi0)
            xi_norm1t_list.append(nxi1)
            eta_norm0t_list.append(neta0)
            eta_norm1t_list.append(neta1)
            cosang0t_list.append(c0)
            cosang1t_list.append(c1)

    if len(X0t_list) == 0:
        raise RuntimeError(
            "No valid short-lag samples produced. Try reducing perturbation scale or loosening tangent filters slightly."
        )

    X0 = np.asarray(X0_list, dtype=np.float32)
    X1 = np.asarray(X1_list, dtype=np.float32)
    XI0 = np.asarray(XI0_list, dtype=np.float32)
    XI1 = np.asarray(XI1_list, dtype=np.float32)
    ETA0 = np.asarray(ETA0_list, dtype=np.float32)
    ETA1 = np.asarray(ETA1_list, dtype=np.float32)
    bundle_id = np.asarray(bundle_id_list, dtype=np.int64)
    k0 = np.asarray(k0_list, dtype=np.int64)
    k1 = np.asarray(k1_list, dtype=np.int64)
    lag = np.asarray(lag_list, dtype=np.int64)

    X0_time = np.asarray(X0t_list, dtype=np.float32)
    X1_time = np.asarray(X1t_list, dtype=np.float32)
    XI0_time = np.asarray(XI0t_list, dtype=np.float32)
    XI1_time = np.asarray(XI1t_list, dtype=np.float32)
    ETA0_time = np.asarray(ETA0t_list, dtype=np.float32)
    ETA1_time = np.asarray(ETA1t_list, dtype=np.float32)
    bundle_id_time = np.asarray(bundle_idt_list, dtype=np.int64)
    k0_time = np.asarray(k0t_list, dtype=np.int64)
    k1_time = np.asarray(k1t_list, dtype=np.int64)
    lag_time_arr = np.full((len(X0t_list),), int(lag_time), dtype=np.int64)

    meta = {
        "dataset_type": "symplectic_tangent_bundle_pairs_debug_idealized",
        "description": (
            "Idealized debugging dataset: single fixed spherical pendulum, true-state features by default, "
            "centered secant tangent proxies, short-lag pairing, tangent normalization, and collinearity filtering."
        ),
        "n_base_traj": int(n_base_traj),
        "n_members_per_bundle": int(n_members),
        "T": int(T),
        "d": int(d),
        "state_dim": int(state_dim),
        "measurement_dim": int(meas_dim),
        "dt": float(dt),
        "t_span": [float(t_span[0]), float(t_span[1])],
        "noise_std": float(noise_std),
        "lag_choices": list(map(int, lag_choices)),
        "lag_time": int(lag_time),
        "time_subsample_step": int(time_subsample_step),
        "seed": int(seed),
        "params": {"m": float(params.m), "l": float(params.l), "g": float(params.g)},
        "centered_perturbation": {
            "scale": list(map(float, centered_cfg.scale)),
            "theta_min_deg": float(centered_cfg.theta_min_deg),
            "theta_max_deg": float(centered_cfg.theta_max_deg),
        },
        "tangent_filter": {
            "max_tangent_norm": None if tangent_cfg.max_tangent_norm is None else float(tangent_cfg.max_tangent_norm),
            "min_tangent_norm": float(tangent_cfg.min_tangent_norm),
            "normalize_tangents": bool(tangent_cfg.normalize_tangents),
            "max_abs_cos_angle": float(tangent_cfg.max_abs_cos_angle),
        },
        "feature_config": {
            "use_true_state": bool(feature_cfg.use_true_state),
            "use_measurements": bool(feature_cfg.use_measurements),
            "use_fd_velocity_on_measurements": bool(feature_cfg.use_fd_velocity_on_measurements),
        },
        "cameras": [
            {
                "model": cam.__class__.__name__,
                "R_wc": np.asarray(getattr(cam, "R_wc")).tolist(),
                "C_w": np.asarray(getattr(cam, "C_w")).tolist(),
                **({"scale": float(getattr(cam, "scale"))} if hasattr(cam, "scale") else {}),
                **({"offset": np.asarray(getattr(cam, "offset")).tolist()} if hasattr(cam, "offset") else {}),
            }
            for cam in cameras
        ],
    }

    payload = {
        "X0": X0,
        "XI0": XI0,
        "ETA0": ETA0,
        "X1": X1,
        "XI1": XI1,
        "ETA1": ETA1,
        "bundle_id": bundle_id,
        "k0": k0,
        "k1": k1,
        "lag": lag,
        "X0_time": X0_time,
        "XI0_time": XI0_time,
        "ETA0_time": ETA0_time,
        "X1_time": X1_time,
        "XI1_time": XI1_time,
        "ETA1_time": ETA1_time,
        "bundle_id_time": bundle_id_time,
        "k0_time": k0_time,
        "k1_time": k1_time,
        "lag_time": lag_time_arr,
        "xi_norm0": np.asarray(xi_norm0_list, dtype=np.float32),
        "xi_norm1": np.asarray(xi_norm1_list, dtype=np.float32),
        "eta_norm0": np.asarray(eta_norm0_list, dtype=np.float32),
        "eta_norm1": np.asarray(eta_norm1_list, dtype=np.float32),
        "cosang0": np.asarray(cosang0_list, dtype=np.float32),
        "cosang1": np.asarray(cosang1_list, dtype=np.float32),
        "xi_norm0_time": np.asarray(xi_norm0t_list, dtype=np.float32),
        "xi_norm1_time": np.asarray(xi_norm1t_list, dtype=np.float32),
        "eta_norm0_time": np.asarray(eta_norm0t_list, dtype=np.float32),
        "eta_norm1_time": np.asarray(eta_norm1t_list, dtype=np.float32),
        "cosang0_time": np.asarray(cosang0t_list, dtype=np.float32),
        "cosang1_time": np.asarray(cosang1t_list, dtype=np.float32),
        "x0_bundle": X0_bundle,
        "perturbations_by_bundle": perturbations_by_bundle,
        "t": t_ref.astype(np.float64),
        "meta_json": json.dumps(meta),
    }

    if save_full_bundles:
        payload["Y_feat_bundles"] = Y_feat_bundles
        payload["Y_state_bundles"] = Y_state_bundles
        payload["Y_meas_bundles"] = Y_meas_bundles

    np.savez_compressed(out_path, **payload)
    return out_path


if __name__ == "__main__":
    out_file = os.path.join(
        os.path.dirname(__file__),
        "   _tangent_pairs_debug_idealized.npz",
    )

    out_path = generate_symplectic_tangent_bundle_dataset_npz(
        out_path=out_file,
        n_base_traj=200,
        t_span=(0.0, 2.0),
        dt=0.02,
        params=sp.SphericalPendulumParams(m=1.0, l=1.0, g=9.81),
        s_list=(0.33, 0.66, 1.0),
        cameras=sp.default_two_cameras(),
        noise_std=0.0,
        seed=0,
        lag_choices=(1, 2, 4),
        lag_time=1,
        centered_cfg=CenteredPerturbationConfig(
            scale=(1e-3, 1e-3, 1e-3, 1e-3),
            theta_min_deg=30.0,
            theta_max_deg=150.0,
        ),
        tangent_cfg=TangentFilterConfig(
            max_tangent_norm=0.05,
            min_tangent_norm=1e-8,
            normalize_tangents=True,
            max_abs_cos_angle=0.95,
        ),
        feature_cfg=FeatureConfig(
            use_true_state=True,
            use_measurements=False,
            use_fd_velocity_on_measurements=False,
        ),
        time_subsample_step=5,
        save_full_bundles=True,
    )

    print(f"Wrote dataset: {out_path}")
