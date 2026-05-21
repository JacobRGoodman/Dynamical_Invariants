r"""
symplectic_network.py  (DROP-IN REPLACEMENT)

Goal
----
Learn a flow-invariant 2-form Ω on the augmented measurement space x=(y, ydot) by
parameterizing a 1-form α_θ : R^d -> R^d and setting

    Ω_θ(x) = Dα_θ(x) - Dα_θ(x)^T

Given tangent proxies ξ, η ∈ T_x R^d (constructed from nearby trajectories),
define the scalar pairing

    s_θ(x, ξ, η) = ξ^T Ω_θ(x) η.

NPZ format (required keys)
--------------------------
Random-lag pairs:
    X0, XI0, ETA0, X1, XI1, ETA1, bundle_id

Short-lag (temporal) pairs:
    X0_time, XI0_time, ETA0_time, X1_time, XI1_time, ETA1_time, bundle_id_time

Changes vs previous versions (implements recommended fixes)
-----------------------------------------------------------
1) Tangents are normalized consistently with base points:
       x_n = (x - mean)/std   =>   ξ_n = ξ / std,   η_n = η / std

2) Disable AMP by default (safer for higher-order autodiff). You can enable via --use_amp.

3) Use a safer default invariance epsilon (prevents blow-ups when s ~ 0):
       invariance_eps = max(user_eps, (0.1*target_scale)^2, 1e-6)

4) Hamiltonian alignment terms are OFF by default. If enabled, we detach c_fit in the
   residual (prevents the optimizer "gaming" the scale-fit).

5) Validation computes Hamiltonian metrics whenever requested (independent of lambda_time).

6) Checkpointing includes a standard "best_val_inv" key for downstream scripts.

Recommended debug mode
----------------------
Start with defaults (ham terms OFF) and confirm:
  - npz_mse_scale (in your test script) drops substantially.
Then optionally re-enable ham constraints.

Run
---
python symplectic_network.py --data spherical_pendulum_symplectic_tangent_pairs_multi_exp.npz --out symplectic_model.pt
"""

import argparse
import csv
import json
import os
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader


# -----------------------------
# Utilities
# -----------------------------

def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_npz(path: str) -> Dict[str, np.ndarray]:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Data file not found: {path}")
    return dict(np.load(path, allow_pickle=True))


@dataclass
class Normalizer:
    mean: torch.Tensor
    std: torch.Tensor

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / self.std


def compute_feature_normalizer(X: np.ndarray, eps: float = 1e-6) -> Normalizer:
    mean = X.mean(axis=0, keepdims=False).astype(np.float32)
    std = X.std(axis=0, keepdims=False).astype(np.float32)
    std = np.maximum(std, eps)
    return Normalizer(mean=torch.from_numpy(mean), std=torch.from_numpy(std))


def normalize_tangent(t: torch.Tensor, std_row: torch.Tensor) -> torch.Tensor:
    """
    Convert tangent vectors in x-coordinates to tangents in normalized coordinates.
    If x_n = (x - mean) / std, then xi_n = xi / std.
    """
    return t / std_row


def split_by_bundle(
    bundle_id: np.ndarray,
    val_frac: float = 0.2,
    seed: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Split sample indices into train/val by holding out entire bundles."""
    rng = np.random.default_rng(seed)
    bundles = np.unique(bundle_id)
    rng.shuffle(bundles)
    n_val = int(np.ceil(val_frac * len(bundles)))
    val_bundles = set(bundles[:n_val].tolist())
    is_val = np.array([b in val_bundles for b in bundle_id], dtype=bool)
    train_idx = np.where(~is_val)[0]
    val_idx = np.where(is_val)[0]
    return train_idx, val_idx


# -----------------------------
# Dataset
# -----------------------------

class SymplecticPairDataset(Dataset):
    """
    Returns:
      (X0, XI0, ETA0, X1, XI1, ETA1, bundle_id)
    """
    def __init__(
        self,
        X0: np.ndarray,
        XI0: np.ndarray,
        ETA0: np.ndarray,
        X1: np.ndarray,
        XI1: np.ndarray,
        ETA1: np.ndarray,
        bundle_id: np.ndarray,
    ):
        self.X0 = torch.from_numpy(X0.astype(np.float32))
        self.XI0 = torch.from_numpy(XI0.astype(np.float32))
        self.ETA0 = torch.from_numpy(ETA0.astype(np.float32))
        self.X1 = torch.from_numpy(X1.astype(np.float32))
        self.XI1 = torch.from_numpy(XI1.astype(np.float32))
        self.ETA1 = torch.from_numpy(ETA1.astype(np.float32))
        self.bundle_id = torch.from_numpy(bundle_id.astype(np.int64))

        n = self.X0.shape[0]
        assert self.XI0.shape[0] == n and self.ETA0.shape[0] == n
        assert self.X1.shape[0] == n and self.XI1.shape[0] == n and self.ETA1.shape[0] == n
        assert self.bundle_id.shape[0] == n

    def __len__(self) -> int:
        return int(self.X0.shape[0])

    def __getitem__(self, idx: int):
        return (
            self.X0[idx], self.XI0[idx], self.ETA0[idx],
            self.X1[idx], self.XI1[idx], self.ETA1[idx],
            self.bundle_id[idx],
        )


# -----------------------------
# Models
# -----------------------------

class AlphaMLP(nn.Module):
    """α_θ : R^d -> R^d"""
    def __init__(self, d: int, width: int = 256, depth: int = 4, dropout: float = 0.0):
        super().__init__()
        if depth < 2:
            raise ValueError("depth must be >= 2")
        layers = []
        in_dim = d
        for _ in range(depth - 1):
            layers.append(nn.Linear(in_dim, width))
            layers.append(nn.SiLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            in_dim = width
        layers.append(nn.Linear(in_dim, d))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class InvariantMLP(nn.Module):
    """
    Scalar network used for the learned Hamiltonian H.
    Must match the architecture used in your scalar-invariant training.
    """
    def __init__(self, m: int, width: int = 256, depth: int = 4, dropout: float = 0.0):
        super().__init__()
        if depth < 2:
            raise ValueError("depth must be >= 2")
        layers = []
        in_dim = m
        for _ in range(depth - 1):
            layers.append(nn.Linear(in_dim, width))
            layers.append(nn.SiLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            in_dim = width
        layers.append(nn.Linear(in_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def load_frozen_hamiltonian_model(
    ckpt_path: str,
    device: torch.device,
) -> Tuple[nn.Module, torch.Tensor, torch.Tensor, int, Dict[str, Any]]:
    """
    Load a pretrained Hamiltonian/invariant model and freeze it.

    Returns:
        ham_model, ham_mean, ham_std, ham_dim, ham_ckpt
    """
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Hamiltonian checkpoint not found: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location="cpu")
    if "model_state_dict" not in ckpt:
        raise ValueError(f"Checkpoint {ckpt_path} is missing model_state_dict")

    ham_dim = int(ckpt["m"])
    width = int(ckpt.get("width", 256))
    depth = int(ckpt.get("depth", 4))
    dropout = float(ckpt.get("dropout", 0.0))

    ham_model = InvariantMLP(m=ham_dim, width=width, depth=depth, dropout=dropout).to(device)
    ham_model.load_state_dict(ckpt["model_state_dict"])
    ham_model.eval()
    for p in ham_model.parameters():
        p.requires_grad_(False)

    ham_mean = torch.as_tensor(ckpt["normalizer_mean"], dtype=torch.float32, device=device).view(1, -1)
    ham_std = torch.as_tensor(ckpt["normalizer_std"], dtype=torch.float32, device=device).view(1, -1)

    return ham_model, ham_mean, ham_std, ham_dim, ckpt


# -----------------------------
# Core geometry helpers
# -----------------------------

def omega_apply(alpha: nn.Module, x: torch.Tensor, xi: torch.Tensor, eta: torch.Tensor, create_graph: bool) -> torch.Tensor:
    """
    Compute s(x,xi,eta) = xi^T (D alpha(x) - D alpha(x)^T) eta for a batch.

    x must have requires_grad True if you want gradients through the Jacobian.
    """
    B, d = x.shape
    a = alpha(x)  # (B, d)

    cols_eta = []
    cols_xi = []
    for i in range(d):
        gi = torch.autograd.grad(
            outputs=a[:, i].sum(),
            inputs=x,
            create_graph=create_graph,
            retain_graph=True,
            allow_unused=False,
        )[0]  # (B, d)
        cols_eta.append(torch.sum(gi * eta, dim=1))  # (B,)
        cols_xi.append(torch.sum(gi * xi, dim=1))    # (B,)

    J_eta = torch.stack(cols_eta, dim=1)  # (B, d)
    J_xi = torch.stack(cols_xi, dim=1)    # (B, d)

    return torch.sum(xi * J_eta, dim=1) - torch.sum(eta * J_xi, dim=1)


def omega_contract_covector(alpha: nn.Module, x: torch.Tensor, vec: torch.Tensor, create_graph: bool) -> torch.Tensor:
    """
    Compute (i_vec Ω)(x), where Ω = Dα - Dα^T, returning a covector (B,d).
    """
    B, d = x.shape
    a = alpha(x)  # (B, d)

    rows = []
    for i in range(d):
        gi = torch.autograd.grad(
            outputs=a[:, i].sum(),
            inputs=x,
            create_graph=create_graph,
            retain_graph=True,
            allow_unused=False,
        )[0]  # (B, d)
        rows.append(gi.unsqueeze(1))

    J = torch.cat(rows, dim=1)  # (B, d, d)
    Jv = torch.matmul(J, vec.unsqueeze(-1)).squeeze(-1)                # (B, d)
    JTv = torch.matmul(J.transpose(1, 2), vec.unsqueeze(-1)).squeeze(-1)

    return Jv - JTv


def omega_roughness_penalty(
    alpha: nn.Module,
    x: torch.Tensor,
    n_probe_pairs: int = 2,
    create_graph: bool = True,
    eps: float = 1e-12,
) -> torch.Tensor:
    """
    Penalize spatial variation of Ω via Monte Carlo probe pair gradients.

    For random probe pairs (xi, eta), define s(x)=xi^T Ω(x) eta and penalize ||∇_x s||^2.
    """
    B, d = x.shape
    pen = torch.zeros((), device=x.device)

    for _ in range(int(n_probe_pairs)):
        xi = torch.randn(B, d, device=x.device)
        xi = xi / (torch.norm(xi, dim=1, keepdim=True) + eps)

        eta = torch.randn(B, d, device=x.device)
        eta = eta - torch.sum(eta * xi, dim=1, keepdim=True) * xi
        eta = eta / (torch.norm(eta, dim=1, keepdim=True) + eps)

        s = omega_apply(alpha, x, xi, eta, create_graph=True)  # (B,)
        gs = torch.autograd.grad(
            outputs=s.sum(),
            inputs=x,
            create_graph=create_graph,
            retain_graph=True,
            allow_unused=False,
        )[0]  # (B, d)

        pen = pen + torch.mean(torch.sum(gs * gs, dim=1))

    return pen / max(1, int(n_probe_pairs))


def scale_only_invariance_loss(s0: torch.Tensor, s1: torch.Tensor, eps: float) -> torch.Tensor:
    """
    Relative/scale-only invariance loss:
        E[(s0 - s1)^2 / (s0^2 + s1^2 + eps)]
    """
    denom = (s0 * s0) + (s1 * s1) + eps
    return torch.mean((s0 - s1) ** 2 / denom)


def pairing_rms(s0: torch.Tensor, s1: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    sc = torch.cat([s0, s1], dim=0)
    return torch.sqrt(torch.mean(sc * sc) + eps)


def first_index_per_bundle(bundle_id: torch.Tensor) -> torch.Tensor:
    seen = set()
    idxs = []
    for j, b in enumerate(bundle_id.detach().cpu().tolist()):
        if b not in seen:
            seen.add(b)
            idxs.append(j)
    if not idxs:
        return torch.zeros((0,), device=bundle_id.device, dtype=torch.long)
    return torch.tensor(idxs, device=bundle_id.device, dtype=torch.long)


def batch_gauge_fix(z: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    mu = torch.mean(z)
    var = torch.var(z, unbiased=False)
    return (z - mu) / torch.sqrt(var + eps)


def weak_separability_on_pairing(s_raw: torch.Tensor, bundle_id: torch.Tensor, margin: float, eps: float = 1e-6) -> torch.Tensor:
    """
    Weak separability on scalar pairings (representative per bundle).
    """
    rep = first_index_per_bundle(bundle_id)
    if rep.numel() < 2:
        return torch.zeros((), device=s_raw.device)

    reps = s_raw[rep]
    reps_hat = batch_gauge_fix(reps, eps=eps)
    reps_neg = torch.roll(reps_hat, shifts=1)
    diff = torch.abs(reps_hat - reps_neg)
    return torch.mean(torch.relu(margin - diff))


def representative_pairing_scale_loss(s_raw: torch.Tensor, bundle_id: torch.Tensor, target_scale: float = 1.0) -> torch.Tensor:
    """
    Simple scale gauge: enforce std(representative pairings) ~= target_scale.
    """
    rep = first_index_per_bundle(bundle_id)
    if rep.numel() < 2:
        return torch.zeros((), device=s_raw.device)
    reps = s_raw[rep]
    reps_std = torch.std(reps, unbiased=False)
    return (reps_std - float(target_scale)) ** 2


def hamiltonian_consistency_losses(
    alpha: nn.Module,
    x_symp_n: torch.Tensor,
    xdot_symp_n: torch.Tensor,
    ham_model: nn.Module,
    ham_mean: torch.Tensor,
    ham_std: torch.Tensor,
    symp_mean: torch.Tensor,
    symp_std: torch.Tensor,
    target_ratio: float = 1.0,
    eps: float = 1e-8,
    create_graph: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Enforce i_X Ω ≈ c dH in a scale-aware way.

    IMPORTANT CHANGE:
      - c_fit is DETACHED in the residual, so the optimizer cannot "game" the
        alignment loss through the fitted scalar.

    Returns:
        align_loss : scale-free residual loss for i_X Ω - c dH
        scale_loss : fixes gauge by forcing ||i_X Ω|| / ||dH|| ≈ target_ratio
        c_fit_det  : fitted scalar c (detached)
        lhs_rms    : RMS norm of i_X Ω (detached)
        rhs_rms    : RMS norm of dH    (detached)
    """
    lhs = omega_contract_covector(
        alpha=alpha,
        x=x_symp_n,
        vec=xdot_symp_n,
        create_graph=create_graph,
    )  # (B, d)

    # Map symplectic-normalized coords -> original coords -> H-normalized coords
    x_orig = x_symp_n * symp_std.view(1, -1) + symp_mean.view(1, -1)
    x_ham_n = (x_orig - ham_mean) / ham_std

    H_raw = ham_model(x_ham_n)  # (B,)
    rhs = torch.autograd.grad(
        outputs=H_raw.sum(),
        inputs=x_symp_n,
        create_graph=False,    # rhs itself doesn't need higher-order graphs
        retain_graph=True,
        allow_unused=False,
    )[0]  # (B, d)

    num = torch.sum(lhs * rhs)
    den = torch.sum(rhs * rhs) + eps

    # KEY CHANGE: detach c_fit in residual
    c_fit = (num / den).detach()

    resid = lhs - c_fit * rhs
    rhs_norm2 = torch.sum(rhs * rhs, dim=1) + eps
    align_loss = torch.mean(torch.sum(resid * resid, dim=1) / rhs_norm2)

    lhs_rms = torch.sqrt(torch.mean(torch.sum(lhs * lhs, dim=1)) + eps)
    rhs_rms = torch.sqrt(torch.mean(torch.sum(rhs * rhs, dim=1)) + eps)

    scale_ratio = lhs_rms / (rhs_rms + eps)
    scale_loss = (scale_ratio - float(target_ratio)) ** 2

    return align_loss, scale_loss, c_fit, lhs_rms.detach(), rhs_rms.detach()


def save_checkpoint(
    path: str,
    model: nn.Module,
    norm: Normalizer,
    meta: Dict[str, Any],
    data_path: str,
    seed: int,
    d: int,
    width: int,
    depth: int,
    dropout: float,
    epoch: int,
    checkpoint_type: str,
    extra_metrics: Dict[str, Any],
) -> None:
    payload = {
        "model_state_dict": model.state_dict(),
        "d": d,
        "width": width,
        "depth": depth,
        "dropout": dropout,
        "normalizer_mean": norm.mean.detach().cpu(),
        "normalizer_std": norm.std.detach().cpu(),
        "meta": meta,
        "data_path": data_path,
        "seed": seed,
        "epoch": int(epoch),
        "checkpoint_type": checkpoint_type,
    }
    payload.update(extra_metrics)

    # Provide a standard key for older test scripts
    if "best_val_inv" not in payload:
        if "val_inv" in payload:
            payload["best_val_inv"] = payload["val_inv"]
        elif "best_val_post_sep" in payload:
            payload["best_val_inv"] = payload["best_val_post_sep"]

    torch.save(payload, path)


# -----------------------------
# Training
# -----------------------------

def train(
    data_path: str,
    out_path: str,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    val_frac: float,
    seed: int,
    width: int,
    depth: int,
    dropout: float,

    # loss weights
    lambda_time: float,
    lambda_smooth: float,
    n_smooth_probe_pairs: int,
    lambda_sep_pair: float,
    lambda_scale: float,

    # optional Hamiltonian terms (OFF by default)
    lambda_ham: float,
    lambda_ham_scale: float,
    ham_ckpt: str,

    # margins / targets
    margin_pair: float,
    target_scale: float,
    ham_target_ratio: float,

    # schedule / numerics
    sep_start_epoch: int,
    invariance_eps_user: float,
    time_loss_use_relative: bool,
    use_amp: bool,
    num_workers: int,
) -> None:
    set_seed(seed)

    blob = load_npz(data_path)

    # Required keys
    for k in ("X0", "XI0", "ETA0", "X1", "XI1", "ETA1", "bundle_id"):
        if k not in blob:
            raise ValueError(f"NPZ missing required key: {k}")
    for k in ("X0_time", "XI0_time", "ETA0_time", "X1_time", "XI1_time", "ETA1_time", "bundle_id_time"):
        if k not in blob:
            raise ValueError(f"NPZ missing required key: {k}")

    X0 = blob["X0"]
    XI0 = blob["XI0"]
    ETA0 = blob["ETA0"]
    X1 = blob["X1"]
    XI1 = blob["XI1"]
    ETA1 = blob["ETA1"]
    bundle_id = blob["bundle_id"]

    X0_time = blob["X0_time"]
    XI0_time = blob["XI0_time"]
    ETA0_time = blob["ETA0_time"]
    X1_time = blob["X1_time"]
    XI1_time = blob["XI1_time"]
    ETA1_time = blob["ETA1_time"]
    bundle_id_time = blob["bundle_id_time"]

    meta: Dict[str, Any] = {}
    if "meta_json" in blob:
        try:
            meta = json.loads(str(blob["meta_json"]))
        except Exception:
            meta = {"meta_json_raw": str(blob["meta_json"])}

    d = int(X0.shape[1])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dt_data = float(meta.get("dt", 1.0))
    lag_time_steps = int(meta.get("lag_time", 1))
    delta_t_time = float(dt_data * lag_time_steps)

    train_idx, val_idx = split_by_bundle(bundle_id, val_frac=val_frac, seed=seed)
    train_idx_time, val_idx_time = split_by_bundle(bundle_id_time, val_frac=val_frac, seed=seed)

    norm = compute_feature_normalizer(X0[train_idx])
    norm.mean = norm.mean.to(device)
    norm.std = norm.std.to(device)
    std_row = norm.std.view(1, -1)

    # Safer invariance epsilon:
    #   - at least 1e-6
    #   - at least (0.1*target_scale)^2
    #   - at least user-provided value
    eps_from_scale = float((0.1 * float(target_scale)) ** 2)
    invariance_eps = float(max(1e-6, eps_from_scale, float(invariance_eps_user)))
    print(f"[train] invariance_eps set to {invariance_eps:.6g} (user={invariance_eps_user}, scale_based={eps_from_scale:.6g})")

    # Optional Hamiltonian model
    need_ham_model = (float(lambda_ham) > 0.0) or (float(lambda_ham_scale) > 0.0)
    if need_ham_model:
        if ham_ckpt is None or len(str(ham_ckpt).strip()) == 0:
            raise ValueError("ham_ckpt is required if lambda_ham or lambda_ham_scale is > 0")
        ham_model, ham_mean, ham_std, ham_dim, _ham_blob = load_frozen_hamiltonian_model(ham_ckpt, device=device)
        if ham_dim != d:
            raise ValueError(f"Hamiltonian checkpoint input dim {ham_dim} != symplectic input dim {d}")
    else:
        ham_model = None
        ham_mean = None
        ham_std = None

    # DataLoaders
    train_ds = SymplecticPairDataset(
        X0[train_idx], XI0[train_idx], ETA0[train_idx],
        X1[train_idx], XI1[train_idx], ETA1[train_idx],
        bundle_id[train_idx],
    )
    val_ds = SymplecticPairDataset(
        X0[val_idx], XI0[val_idx], ETA0[val_idx],
        X1[val_idx], XI1[val_idx], ETA1[val_idx],
        bundle_id[val_idx],
    )

    train_time_ds = SymplecticPairDataset(
        X0_time[train_idx_time], XI0_time[train_idx_time], ETA0_time[train_idx_time],
        X1_time[train_idx_time], XI1_time[train_idx_time], ETA1_time[train_idx_time],
        bundle_id_time[train_idx_time],
    )
    val_time_ds = SymplecticPairDataset(
        X0_time[val_idx_time], XI0_time[val_idx_time], ETA0_time[val_idx_time],
        X1_time[val_idx_time], XI1_time[val_idx_time], ETA1_time[val_idx_time],
        bundle_id_time[val_idx_time],
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
    )

    train_time_loader = DataLoader(
        train_time_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
    )
    val_time_loader = DataLoader(
        val_time_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
    )

    model = AlphaMLP(d=d, width=width, depth=depth, dropout=dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    # AMP (disabled by default; not recommended until stable)
    if use_amp and device.type == "cuda":
        from torch.cuda.amp import autocast, GradScaler  # noqa
        scaler = GradScaler(enabled=True)
        autocast_ctx = lambda: autocast(enabled=True)
        print("[train] AMP enabled (use_amp=True).")
    else:
        scaler = None
        class _NullCtx:
            def __enter__(self): return None
            def __exit__(self, exc_type, exc, tb): return False
        autocast_ctx = lambda: _NullCtx()
        if use_amp:
            print("[train] use_amp=True but CUDA not available; AMP disabled.")
        else:
            print("[train] AMP disabled (recommended for higher-order autodiff).")

    # Paths
    out_base, out_ext = os.path.splitext(out_path)
    if out_ext == "":
        out_ext = ".pt"
        out_path = out_base + out_ext

    out_best_post_sep = out_base + "_best_post_sep" + out_ext
    out_final = out_base + "_final" + out_ext
    log_path = out_base + "_training_log.csv"

    with open(log_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "epoch",
            "sep_weight_pair",
            "train_total",
            "train_inv",
            "train_time",
            "train_smooth",
            "train_sep_pair",
            "train_scale",
            "train_ham_align",
            "train_ham_scale",
            "train_rms_s",
            "val_inv",
            "val_time",
            "val_ham_align",
            "val_ham_scale",
            "val_rms_s",
            "best_val_post_sep",
            "num_train_pairs",
            "num_val_pairs",
        ])

    best_val_post_sep = float("inf")
    best_post_sep_epoch = -1
    time_iter = iter(train_time_loader)

    for epoch in range(1, epochs + 1):
        sep_w_pair = 0.0 if epoch < sep_start_epoch else float(lambda_sep_pair)

        # ---- train ----
        model.train()
        sum_total = 0.0
        sum_inv = 0.0
        sum_time = 0.0
        sum_smooth = 0.0
        sum_sep_pair = 0.0
        sum_scale = 0.0
        sum_ham_align = 0.0
        sum_ham_scale = 0.0
        sum_rms_s = 0.0
        n_batches = 0

        for X0b, XI0b, ETA0b, X1b, XI1b, ETA1b, bid in train_loader:
            # time batch
            try:
                Xt0, XIt0, ETAt0, Xt1, XIt1, ETAt1, _bid_t = next(time_iter)
            except StopIteration:
                time_iter = iter(train_time_loader)
                Xt0, XIt0, ETAt0, Xt1, XIt1, ETAt1, _bid_t = next(time_iter)

            # move to device
            X0b = X0b.to(device, non_blocking=True)
            X1b = X1b.to(device, non_blocking=True)
            XI0b = XI0b.to(device, non_blocking=True)
            ETA0b = ETA0b.to(device, non_blocking=True)
            XI1b = XI1b.to(device, non_blocking=True)
            ETA1b = ETA1b.to(device, non_blocking=True)
            bid = bid.to(device, non_blocking=True)

            Xt0 = Xt0.to(device, non_blocking=True)
            Xt1 = Xt1.to(device, non_blocking=True)
            XIt0 = XIt0.to(device, non_blocking=True)
            ETAt0 = ETAt0.to(device, non_blocking=True)
            XIt1 = XIt1.to(device, non_blocking=True)
            ETAt1 = ETAt1.to(device, non_blocking=True)

            # normalized base points (require grad for Jacobians)
            X0n = norm(X0b).detach().requires_grad_(True)
            X1n = norm(X1b).detach().requires_grad_(True)
            Xt0n_base = norm(Xt0)
            Xt1n_base = norm(Xt1)

            Xt0n = Xt0n_base.detach().requires_grad_(True)
            Xt1n = Xt1n_base.detach().requires_grad_(True)

            # consistent tangent normalization
            XI0n = normalize_tangent(XI0b, std_row)
            ETA0n = normalize_tangent(ETA0b, std_row)
            XI1n = normalize_tangent(XI1b, std_row)
            ETA1n = normalize_tangent(ETA1b, std_row)

            XIt0n = normalize_tangent(XIt0, std_row)
            ETAt0n = normalize_tangent(ETAt0, std_row)
            XIt1n = normalize_tangent(XIt1, std_row)
            ETAt1n = normalize_tangent(ETAt1, std_row)

            opt.zero_grad(set_to_none=True)

            with autocast_ctx():
                # Random-lag invariance
                s0_raw = omega_apply(model, X0n, XI0n, ETA0n, create_graph=True)
                s1_raw = omega_apply(model, X1n, XI1n, ETA1n, create_graph=True)
                inv = scale_only_invariance_loss(s0_raw, s1_raw, eps=invariance_eps)
                rms_s = pairing_rms(s0_raw, s1_raw)

                # Temporal loss (optional)
                if float(lambda_time) > 0.0:
                    st0_raw = omega_apply(model, Xt0n, XIt0n, ETAt0n, create_graph=True)
                    st1_raw = omega_apply(model, Xt1n, XIt1n, ETAt1n, create_graph=True)
                    if time_loss_use_relative:
                        time_loss = scale_only_invariance_loss(st0_raw, st1_raw, eps=invariance_eps)
                    else:
                        time_loss = torch.mean((st0_raw - st1_raw) ** 2)
                else:
                    time_loss = torch.zeros((), device=device)

                # Spatial smoothness on Ω (optional)
                if float(lambda_smooth) > 0.0:
                    smooth = omega_roughness_penalty(
                        alpha=model,
                        x=X0n,
                        n_probe_pairs=int(n_smooth_probe_pairs),
                        create_graph=True,
                    )
                else:
                    smooth = torch.zeros((), device=device)

                # Weak separability (optional)
                if sep_w_pair > 0.0:
                    sep_pair = weak_separability_on_pairing(s0_raw, bid, margin=float(margin_pair))
                else:
                    sep_pair = torch.zeros((), device=device)

                # Scale gauge (optional)
                if float(lambda_scale) > 0.0:
                    scale_loss = representative_pairing_scale_loss(s_raw=s0_raw, bundle_id=bid, target_scale=float(target_scale))
                else:
                    scale_loss = torch.zeros((), device=device)

                # Hamiltonian alignment (optional; OFF by default)
                if need_ham_model:
                    # estimate flow in normalized coordinates from short-lag base points
                    Xflow_n = ((Xt1n_base - Xt0n_base) / delta_t_time).detach()
                    ham_align_loss, ham_scale_loss, _c_fit, _lhs_rms, _rhs_rms = hamiltonian_consistency_losses(
                        alpha=model,
                        x_symp_n=Xt0n,
                        xdot_symp_n=Xflow_n,
                        ham_model=ham_model,
                        ham_mean=ham_mean,
                        ham_std=ham_std,
                        symp_mean=norm.mean,
                        symp_std=norm.std,
                        target_ratio=float(ham_target_ratio),
                        eps=1e-8,
                        create_graph=True,
                    )
                else:
                    ham_align_loss = torch.zeros((), device=device)
                    ham_scale_loss = torch.zeros((), device=device)

                total = (
                    inv
                    + float(lambda_time) * time_loss
                    + float(lambda_smooth) * smooth
                    + sep_w_pair * sep_pair
                    + float(lambda_scale) * scale_loss
                    + float(lambda_ham) * ham_align_loss
                    + float(lambda_ham_scale) * ham_scale_loss
                )

            if scaler is None:
                total.backward()
                opt.step()
            else:
                scaler.scale(total).backward()
                scaler.step(opt)
                scaler.update()

            sum_total += float(total.detach().cpu())
            sum_inv += float(inv.detach().cpu())
            sum_time += float(time_loss.detach().cpu())
            sum_smooth += float(smooth.detach().cpu())
            sum_sep_pair += float(sep_pair.detach().cpu())
            sum_scale += float(scale_loss.detach().cpu())
            sum_ham_align += float(ham_align_loss.detach().cpu())
            sum_ham_scale += float(ham_scale_loss.detach().cpu())
            sum_rms_s += float(rms_s.detach().cpu())
            n_batches += 1

        train_total = sum_total / max(1, n_batches)
        train_inv = sum_inv / max(1, n_batches)
        train_time = sum_time / max(1, n_batches)
        train_smooth = sum_smooth / max(1, n_batches)
        train_sep_pair = sum_sep_pair / max(1, n_batches)
        train_scale = sum_scale / max(1, n_batches)
        train_ham_align = sum_ham_align / max(1, n_batches)
        train_ham_scale = sum_ham_scale / max(1, n_batches)
        train_rms_s = sum_rms_s / max(1, n_batches)

        # ---- validation ----
        model.eval()
        val_inv_sum = 0.0
        val_time_sum = 0.0
        val_rms_sum = 0.0
        val_batches = 0
        val_time_batches = 0

        # Hamiltonian validation accumulators (computed on val_time batches when enabled)
        val_ham_sum = 0.0
        val_ham_scale_sum = 0.0
        val_ham_batches = 0

        # Random-lag validation
        for X0b, XI0b, ETA0b, X1b, XI1b, ETA1b, _bid in val_loader:
            X0b = X0b.to(device, non_blocking=True)
            X1b = X1b.to(device, non_blocking=True)
            XI0b = XI0b.to(device, non_blocking=True)
            ETA0b = ETA0b.to(device, non_blocking=True)
            XI1b = XI1b.to(device, non_blocking=True)
            ETA1b = ETA1b.to(device, non_blocking=True)

            X0n = norm(X0b).detach().requires_grad_(True)
            X1n = norm(X1b).detach().requires_grad_(True)

            XI0n = normalize_tangent(XI0b, std_row)
            ETA0n = normalize_tangent(ETA0b, std_row)
            XI1n = normalize_tangent(XI1b, std_row)
            ETA1n = normalize_tangent(ETA1b, std_row)

            with torch.enable_grad():
                with autocast_ctx():
                    s0 = omega_apply(model, X0n, XI0n, ETA0n, create_graph=False)
                    s1 = omega_apply(model, X1n, XI1n, ETA1n, create_graph=False)

            val_inv_sum += float(scale_only_invariance_loss(s0, s1, eps=invariance_eps).detach().cpu())
            val_rms_sum += float(pairing_rms(s0, s1).detach().cpu())
            val_batches += 1

        # Time/ham validation (compute whenever lambda_time>0 OR ham enabled)
        need_time_loop = (float(lambda_time) > 0.0) or need_ham_model
        if need_time_loop:
            for Xt0, XIt0, ETAt0, Xt1, XIt1, ETAt1, _bidt in val_time_loader:
                Xt0 = Xt0.to(device, non_blocking=True)
                Xt1 = Xt1.to(device, non_blocking=True)
                XIt0 = XIt0.to(device, non_blocking=True)
                ETAt0 = ETAt0.to(device, non_blocking=True)
                XIt1 = XIt1.to(device, non_blocking=True)
                ETAt1 = ETAt1.to(device, non_blocking=True)

                Xt0n_base = norm(Xt0)
                Xt1n_base = norm(Xt1)

                Xt0n = Xt0n_base.detach().requires_grad_(True)
                Xt1n = Xt1n_base.detach().requires_grad_(True)

                XIt0n = normalize_tangent(XIt0, std_row)
                ETAt0n = normalize_tangent(ETAt0, std_row)
                XIt1n = normalize_tangent(XIt1, std_row)
                ETAt1n = normalize_tangent(ETAt1, std_row)

                with torch.enable_grad():
                    with autocast_ctx():
                        st0 = omega_apply(model, Xt0n, XIt0n, ETAt0n, create_graph=False)
                        st1 = omega_apply(model, Xt1n, XIt1n, ETAt1n, create_graph=False)

                if float(lambda_time) > 0.0:
                    if time_loss_use_relative:
                        val_time_sum += float(scale_only_invariance_loss(st0, st1, eps=invariance_eps).detach().cpu())
                    else:
                        val_time_sum += float(torch.mean((st0.detach() - st1.detach()) ** 2).cpu())
                    val_time_batches += 1

                if need_ham_model:
                    Xflow_n = ((Xt1n_base - Xt0n_base) / delta_t_time).detach()
                    Xt0n_ham = Xt0n_base.detach().requires_grad_(True)
                    with torch.enable_grad():
                        with autocast_ctx():
                            ham_val_align, ham_val_scale, _cfit, _lhs_rms, _rhs_rms = hamiltonian_consistency_losses(
                                alpha=model,
                                x_symp_n=Xt0n_ham,
                                xdot_symp_n=Xflow_n,
                                ham_model=ham_model,
                                ham_mean=ham_mean,
                                ham_std=ham_std,
                                symp_mean=norm.mean,
                                symp_std=norm.std,
                                target_ratio=float(ham_target_ratio),
                                eps=1e-8,
                                create_graph=False,
                            )
                    val_ham_sum += float(ham_val_align.detach().cpu())
                    val_ham_scale_sum += float(ham_val_scale.detach().cpu())
                    val_ham_batches += 1

        val_inv = val_inv_sum / max(1, val_batches)
        val_rms_s = val_rms_sum / max(1, val_batches)
        val_time = (val_time_sum / max(1, val_time_batches)) if float(lambda_time) > 0.0 else None
        val_ham = (val_ham_sum / max(1, val_ham_batches)) if need_ham_model else None
        val_ham_scale = (val_ham_scale_sum / max(1, val_ham_batches)) if need_ham_model else None

        # checkpointing: best post-sep invariance
        if epoch >= sep_start_epoch and val_inv < best_val_post_sep:
            best_val_post_sep = val_inv
            best_post_sep_epoch = epoch
            save_checkpoint(
                path=out_best_post_sep,
                model=model,
                norm=norm,
                meta=meta,
                data_path=data_path,
                seed=seed,
                d=d,
                width=width,
                depth=depth,
                dropout=dropout,
                epoch=epoch,
                checkpoint_type="best_post_sep_invariance",
                extra_metrics={
                    "best_val_post_sep": best_val_post_sep,
                    "best_post_sep_epoch": best_post_sep_epoch,
                    "val_inv": val_inv,
                    "val_rms_s": val_rms_s,
                    "val_time": val_time,
                    "val_ham": val_ham,
                    "val_ham_scale": val_ham_scale,
                    "best_val_inv": best_val_post_sep,  # compatibility
                    "lambda_time": float(lambda_time),
                    "lambda_smooth": float(lambda_smooth),
                    "lambda_sep_pair": float(lambda_sep_pair),
                    "lambda_scale": float(lambda_scale),
                    "lambda_ham": float(lambda_ham),
                    "lambda_ham_scale": float(lambda_ham_scale),
                    "margin_pair": float(margin_pair),
                    "target_scale": float(target_scale),
                    "ham_target_ratio": float(ham_target_ratio),
                    "sep_start_epoch": int(sep_start_epoch),
                    "invariance_eps": float(invariance_eps),
                    "time_loss_use_relative": bool(time_loss_use_relative),
                    "use_amp": bool(use_amp),
                    "ham_ckpt": str(ham_ckpt) if need_ham_model else "",
                },
            )

        # also keep a "best current" convenience checkpoint (out_path)
        if epoch >= sep_start_epoch:
            save_checkpoint(
                path=out_path,
                model=model,
                norm=norm,
                meta=meta,
                data_path=data_path,
                seed=seed,
                d=d,
                width=width,
                depth=depth,
                dropout=dropout,
                epoch=epoch,
                checkpoint_type="latest_post_sep",
                extra_metrics={
                    "val_inv": val_inv,
                    "val_rms_s": val_rms_s,
                    "val_time": val_time,
                    "val_ham": val_ham,
                    "val_ham_scale": val_ham_scale,
                    "best_val_post_sep": best_val_post_sep,
                    "best_val_inv": best_val_post_sep,
                    "lambda_time": float(lambda_time),
                    "lambda_smooth": float(lambda_smooth),
                    "lambda_sep_pair": float(lambda_sep_pair),
                    "lambda_scale": float(lambda_scale),
                    "lambda_ham": float(lambda_ham),
                    "lambda_ham_scale": float(lambda_ham_scale),
                    "margin_pair": float(margin_pair),
                    "target_scale": float(target_scale),
                    "ham_target_ratio": float(ham_target_ratio),
                    "sep_start_epoch": int(sep_start_epoch),
                    "invariance_eps": float(invariance_eps),
                    "time_loss_use_relative": bool(time_loss_use_relative),
                    "use_amp": bool(use_amp),
                    "ham_ckpt": str(ham_ckpt) if need_ham_model else "",
                },
            )

        with open(log_path, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                epoch,
                sep_w_pair,
                train_total,
                train_inv,
                train_time,
                train_smooth,
                train_sep_pair,
                train_scale,
                train_ham_align,
                train_ham_scale,
                train_rms_s,
                val_inv,
                val_time,
                val_ham,
                val_ham_scale,
                val_rms_s,
                best_val_post_sep,
                int(len(train_idx)),
                int(len(val_idx)),
            ])

        if epoch == 1 or epoch % 10 == 0:
            time_txt = "" if val_time is None else f" | val time {val_time:.6g}"
            ham_txt = "" if val_ham is None else f" | val ham {val_ham:.6g}"
            ham_sc_txt = "" if val_ham_scale is None else f" | val ham_sc {val_ham_scale:.6g}"
            print(
                f"Epoch {epoch:4d} | sep_s {sep_w_pair:.3g} "
                f"| train inv {train_inv:.6g} time {train_time:.6g} smooth {train_smooth:.6g} "
                f"sep {train_sep_pair:.6g} scale {train_scale:.6g} ham {train_ham_align:.6g} ham_sc {train_ham_scale:.6g} "
                f"rms_s {train_rms_s:.6g} "
                f"| val inv {val_inv:.6g}{time_txt}{ham_txt}{ham_sc_txt} | val rms_s {val_rms_s:.6g} "
                f"| best_post_sep {best_val_post_sep:.6g}"
            )

    # Final checkpoint
    save_checkpoint(
        path=out_final,
        model=model,
        norm=norm,
        meta=meta,
        data_path=data_path,
        seed=seed,
        d=d,
        width=width,
        depth=depth,
        dropout=dropout,
        epoch=epochs,
        checkpoint_type="final",
        extra_metrics={
            "best_val_post_sep": best_val_post_sep,
            "best_post_sep_epoch": best_post_sep_epoch,
            "best_val_inv": best_val_post_sep,
            "lambda_time": float(lambda_time),
            "lambda_smooth": float(lambda_smooth),
            "lambda_sep_pair": float(lambda_sep_pair),
            "lambda_scale": float(lambda_scale),
            "lambda_ham": float(lambda_ham),
            "lambda_ham_scale": float(lambda_ham_scale),
            "margin_pair": float(margin_pair),
            "target_scale": float(target_scale),
            "ham_target_ratio": float(ham_target_ratio),
            "sep_start_epoch": int(sep_start_epoch),
            "invariance_eps": float(invariance_eps),
            "time_loss_use_relative": bool(time_loss_use_relative),
            "use_amp": bool(use_amp),
            "ham_ckpt": str(ham_ckpt) if need_ham_model else "",
        },
    )

    print("Done.")
    print(f"  Latest post-sep checkpoint (overwritten): {out_path}")
    print(f"  Best post-sep invariance checkpoint:      {out_best_post_sep}")
    print(f"  Final checkpoint:                        {out_final}")
    print(f"  Training log:                            {log_path}")


# -----------------------------
# CLI
# -----------------------------

def main():
    p = argparse.ArgumentParser()

    script_dir = os.path.dirname(os.path.abspath(__file__))
    default_data = os.path.join(script_dir, "spherical_pendulum_symplectic_tangent_pairs_multi_exp_richer.npz")

    p.add_argument("--data", type=str, default=default_data)
    p.add_argument("--out", type=str, default="symplectic_model.pt")

    p.add_argument("--epochs", type=int, default=150)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--val_frac", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--width", type=int, default=256)
    p.add_argument("--depth", type=int, default=4)
    p.add_argument("--dropout", type=float, default=0.0)

    # Loss weights (defaults tuned for "Phase 1" debugging: no ham, no extra scale tricks)
    p.add_argument("--lambda_time", type=float, default=1e-2, help="Short-lag temporal regularization weight")
    p.add_argument("--lambda_smooth", type=float, default=0.0, help="Ω roughness penalty weight (start at 0)")
    p.add_argument("--n_smooth_probe_pairs", type=int, default=2, help="Probe pairs for Ω roughness penalty")
    p.add_argument("--lambda_sep_pair", type=float, default=0.05, help="Weak separability weight on pairing s")
    p.add_argument("--lambda_scale", type=float, default=0.0, help="Representative pairing-scale gauge (start at 0)")

    # Hamiltonian terms (OFF by default)
    p.add_argument("--lambda_ham", type=float, default=0.0, help="Hamiltonian alignment weight (start at 0)")
    p.add_argument("--lambda_ham_scale", type=float, default=0.0, help="Hamiltonian scale-gauge weight (start at 0)")
    p.add_argument("--ham_ckpt", type=str, default="", help="Path to pretrained Hamiltonian/invariant checkpoint")

    # Targets / margins
    p.add_argument("--margin_pair", type=float, default=0.2, help="Separability margin for pairing proxy")
    p.add_argument("--target_scale", type=float, default=0.25, help="Target std scale for representative pairings (if lambda_scale>0)")
    p.add_argument("--ham_target_ratio", type=float, default=1.0, help="Target ||i_X Ω|| / ||dH|| if ham terms enabled")

    # Schedule / numerics
    p.add_argument("--sep_start_epoch", type=int, default=20, help="Epoch to start separability")
    p.add_argument("--invariance_eps", type=float, default=1e-6, help="Base epsilon for scale-only invariance; will be clamped upward")
    p.add_argument("--time_loss_use_relative", action="store_true", help="Use relative invariance for time loss too")
    p.add_argument("--use_amp", action="store_true", help="Enable AMP (NOT recommended until stable)")
    p.add_argument("--num_workers", type=int, default=0)

    args = p.parse_args()

    if not os.path.isfile(args.data):
        raise FileNotFoundError(f"Could not find data file: {args.data}")

    train(
        data_path=args.data,
        out_path=args.out,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        val_frac=args.val_frac,
        seed=args.seed,
        width=args.width,
        depth=args.depth,
        dropout=args.dropout,
        lambda_time=args.lambda_time,
        lambda_smooth=args.lambda_smooth,
        n_smooth_probe_pairs=args.n_smooth_probe_pairs,
        lambda_sep_pair=args.lambda_sep_pair,
        lambda_scale=args.lambda_scale,
        lambda_ham=args.lambda_ham,
        lambda_ham_scale=args.lambda_ham_scale,
        ham_ckpt=args.ham_ckpt,
        margin_pair=args.margin_pair,
        target_scale=args.target_scale,
        ham_target_ratio=args.ham_target_ratio,
        sep_start_epoch=args.sep_start_epoch,
        invariance_eps_user=args.invariance_eps,
        time_loss_use_relative=bool(args.time_loss_use_relative),
        use_amp=bool(args.use_amp),
        num_workers=args.num_workers,
    )


if __name__ == "__main__":
    main()