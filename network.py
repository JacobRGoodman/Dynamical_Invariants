"""network.py

Trains a neural network I_theta: R^m -> R from measurement-pair data.

Dataset format (.npz):
  Required:
    - Y0: (num_pairs, m) float
    - Y1: (num_pairs, m) float
    - traj_id: (num_pairs,) int

Loss design:
  - Invariance loss enforces constancy along a trajectory pair:
        L_inv = E[(I_hat(Y0) - I_hat(Y1))^2]

    where I_hat is a gauge-fixed version of I computed per mini-batch:
        I_hat = (I - mean(I)) / (std(I) + eps)

  - Differentiability / smoothness penalty discourages noise-like invariants:
        L_grad = E[|| dI_hat/dy ||^2]

  - Weak separability encourages non-collapse across different trajectories
    without prescribing a specific global variance:
        L_sep = E[ relu(margin - |I_hat(y) - I_hat(y_neg)|) ]

    where y_neg is drawn from the same mini-batch but with a different traj_id.

Run:
  python network.py --data spherical_pendulum_pairs_multiview_randomlag.npz

Outputs:
  - invariant_model.pt : best checkpoint by validation invariance loss
  - invariant_model_training_log.csv
"""

import argparse
import csv
import json
import os
from dataclasses import dataclass
from typing import Dict, Tuple, Optional

import numpy as np
import torch
import torch.nn as nn

# AMP API compatibility
try:
    from torch.amp.grad_scaler import GradScaler
    from torch.amp.autocast_mode import autocast
except Exception:  # pragma: no cover
    from torch.cuda.amp import GradScaler, autocast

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


def compute_feature_normalizer(Y: np.ndarray, eps: float = 1e-6) -> Normalizer:
    mean = Y.mean(axis=0, keepdims=False).astype(np.float32)
    std = Y.std(axis=0, keepdims=False).astype(np.float32)
    std = np.maximum(std, eps)
    return Normalizer(mean=torch.from_numpy(mean), std=torch.from_numpy(std))


def split_by_trajectory(
    traj_id: np.ndarray,
    val_frac: float = 0.2,
    seed: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Split sample indices into train/val by holding out entire trajectories."""
    rng = np.random.default_rng(seed)
    trajs = np.unique(traj_id)
    rng.shuffle(trajs)
    n_val = int(np.ceil(val_frac * len(trajs)))
    val_trajs = set(trajs[:n_val].tolist())
    is_val = np.array([t in val_trajs for t in traj_id], dtype=bool)
    train_idx = np.where(~is_val)[0]
    val_idx = np.where(is_val)[0]
    return train_idx, val_idx


# -----------------------------
# Dataset
# -----------------------------

class PairDataset(Dataset):
    """Returns (y0, y1, traj_id, aux)."""

    def __init__(
        self,
        Y0: np.ndarray,
        Y1: np.ndarray,
        traj_id: np.ndarray,
        aux: Optional[np.ndarray] = None,
    ):
        self.Y0 = torch.from_numpy(Y0.astype(np.float32))
        self.Y1 = torch.from_numpy(Y1.astype(np.float32))
        self.traj_id = torch.from_numpy(traj_id.astype(np.int64))
        if aux is None:
            aux = np.zeros((len(traj_id),), dtype=np.int64)
        self.aux = torch.from_numpy(aux.astype(np.int64))

    def __len__(self) -> int:
        return self.Y0.shape[0]

    def __getitem__(self, idx: int):
        return self.Y0[idx], self.Y1[idx], self.traj_id[idx], self.aux[idx]


def infer_aux_key(blob: Dict[str, np.ndarray], prefix: str = "") -> Optional[np.ndarray]:
    """Pick a bookkeeping vector if present (k_id, lag, or k0). Supports optional prefix."""
    for k in (f"{prefix}k_id", f"{prefix}lag", f"{prefix}k0"):
        if k in blob:
            return blob[k]
    return None


# -----------------------------
# Model
# -----------------------------

class InvariantMLP(nn.Module):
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


# -----------------------------
# Loss components
# -----------------------------

def gauge_fix(I: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Per-batch affine gauge fixing: mean 0, variance 1."""
    mu = torch.mean(I)
    var = torch.var(I, unbiased=False)
    return (I - mu) / torch.sqrt(var + eps)


def invariance_loss(I0_hat: torch.Tensor, I1_hat: torch.Tensor) -> torch.Tensor:
    return torch.mean((I0_hat - I1_hat) ** 2)


def temporal_smoothness_loss(I0_hat: torch.Tensor, I1_hat: torch.Tensor) -> torch.Tensor:
    """Penalize temporal increments: E[(I(t+dt)-I(t))^2]."""
    return torch.mean((I0_hat - I1_hat) ** 2)


def grad_penalty_split(I_raw: torch.Tensor, y: torch.Tensor, pos_dim: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute separate gradient penalties for position and velocity blocks.

    Returns:
        (pen_pos, pen_vel)
    """
    grad = torch.autograd.grad(I_raw.sum(), y, create_graph=True)[0]  # (B, m)
    g2 = grad * grad
    pen_pos = torch.mean(torch.sum(g2[:, :pos_dim], dim=1))
    pen_vel = torch.mean(torch.sum(g2[:, pos_dim:], dim=1)) if pos_dim < y.shape[1] else torch.zeros((), device=y.device)
    return pen_pos, pen_vel


def first_index_per_trajectory(traj_id: torch.Tensor) -> torch.Tensor:
    seen = set()
    idxs = []
    for j, t in enumerate(traj_id.detach().cpu().tolist()):
        if t not in seen:
            seen.add(t)
            idxs.append(j)
    if not idxs:
        return torch.zeros((0,), device=traj_id.device, dtype=torch.long)
    return torch.tensor(idxs, device=traj_id.device, dtype=torch.long)


def separability_loss_representatives(I_raw: torch.Tensor, traj_id: torch.Tensor, margin: float, eps: float = 1e-6) -> torch.Tensor:
    rep_idx = first_index_per_trajectory(traj_id)
    if rep_idx.numel() < 2:
        return torch.zeros((), device=I_raw.device)

    reps = I_raw[rep_idx]
    reps_hat = gauge_fix(reps, eps=eps)
    reps_neg = torch.roll(reps_hat, shifts=1)
    diff = torch.abs(reps_hat - reps_neg)
    return torch.mean(torch.relu(margin - diff))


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
    lambda_grad_pos: float,
    lambda_grad_vel: float,
    lambda_time: float,
    lambda_sep: float,
    margin: float,
    sep_start_epoch: int,
    num_workers: int,
) -> None:
    set_seed(seed)

    blob = load_npz(data_path)
    Y0 = blob["Y0"]
    Y1 = blob["Y1"]
    traj_id = blob.get("traj_id", None)
    if traj_id is None:
        raise ValueError("NPZ must contain traj_id.")

    # Temporal smoothness pairs (Option A)
    if "Y0_time" not in blob or "Y1_time" not in blob:
        raise ValueError(
            "NPZ must contain Y0_time and Y1_time for temporal smoothness (Option A). "
            "Regenerate dataset with temporal pairs."
        )
    Y0_time = blob["Y0_time"]
    Y1_time = blob["Y1_time"]
    traj_id_time = blob.get("traj_id_time", None)
    if traj_id_time is None:
        # Fallback: reuse traj_id if time dataset omitted (not recommended)
        traj_id_time = blob.get("traj_id", None)
        if traj_id_time is None:
            raise ValueError("NPZ must contain traj_id_time (preferred) or traj_id.")

    aux = infer_aux_key(blob, prefix="")

    meta = {}
    if "meta_json" in blob:
        try:
            meta = json.loads(str(blob["meta_json"]))
        except Exception:
            meta = {"meta_json_raw": str(blob["meta_json"])}

    m = int(Y0.shape[1])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = (device.type == "cuda")

    # Determine pos_dim for split penalties (from meta if available)
    pos_dim = meta.get("pos_dim", None)
    if pos_dim is None:
        # If features are [pos, vel], split in half
        pos_dim = m // 2
    pos_dim = int(pos_dim)
    if not (0 < pos_dim <= m):
        raise ValueError(f"Invalid pos_dim={pos_dim} for m={m}.")

    # Split by trajectory for main invariance pairs
    train_idx, val_idx = split_by_trajectory(traj_id, val_frac=val_frac, seed=seed)

    # For temporal pairs, we also split by trajectory to avoid leakage
    train_idx_time, val_idx_time = split_by_trajectory(traj_id_time, val_frac=val_frac, seed=seed)

    # Normalize inputs using training distribution only (use main Y0)
    norm = compute_feature_normalizer(Y0[train_idx])
    norm.mean = norm.mean.to(device)
    norm.std = norm.std.to(device)

    train_ds = PairDataset(Y0[train_idx], Y1[train_idx], traj_id[train_idx], aux=None if aux is None else aux[train_idx])
    val_ds = PairDataset(Y0[val_idx], Y1[val_idx], traj_id[val_idx], aux=None if aux is None else aux[val_idx])

    # Temporal pair datasets (aux not used)
    train_time_ds = PairDataset(Y0_time[train_idx_time], Y1_time[train_idx_time], traj_id_time[train_idx_time], aux=None)
    val_time_ds = PairDataset(Y0_time[val_idx_time], Y1_time[val_idx_time], traj_id_time[val_idx_time], aux=None)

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
    )

    # Temporal loader: we will draw batches in parallel with the main loader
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
    )

    model = InvariantMLP(m=m, width=width, depth=depth, dropout=dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    # AMP scaler (no-op if use_amp=False)
    try:
        scaler = GradScaler(device_type=device.type, enabled=use_amp)
    except TypeError:
        scaler = GradScaler(enabled=use_amp)

    log_path = os.path.splitext(out_path)[0] + "_training_log.csv"
    with open(log_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "epoch",
            "sep_weight",
            "train_total",
            "train_inv",
            "train_time",
            "train_grad_pos",
            "train_grad_vel",
            "train_sep",
            "val_inv",
            "val_time",
            "val_drift_ratio",
            "best_val_inv",
        ])

    best_val = float("inf")

    def autocast_ctx():
        try:
            return autocast(device_type=device.type, enabled=use_amp)
        except TypeError:
            return autocast(enabled=use_amp)

    # Helper iterator for temporal batches
    time_iter = iter(train_time_loader)

    for epoch in range(1, epochs + 1):
        # Two-stage schedule: separability turns on after sep_start_epoch
        sep_weight = 0.0 if epoch < sep_start_epoch else float(lambda_sep)

        # ---- train ----
        model.train()
        sum_total = 0.0
        sum_inv = 0.0
        sum_time = 0.0
        sum_gpos = 0.0
        sum_gvel = 0.0
        sum_sep = 0.0
        n_batches = 0

        for y0, y1, tid, _aux in train_loader:
            # Grab a temporal batch (cycle iterator)
            try:
                yt0, yt1, _tidt, _auxt = next(time_iter)
            except StopIteration:
                time_iter = iter(train_time_loader)
                yt0, yt1, _tidt, _auxt = next(time_iter)

            y0 = y0.to(device, non_blocking=True)
            y1 = y1.to(device, non_blocking=True)
            tid = tid.to(device, non_blocking=True)

            yt0 = yt0.to(device, non_blocking=True)
            yt1 = yt1.to(device, non_blocking=True)

            y0n = norm(y0)
            y1n = norm(y1)
            yt0n = norm(yt0)
            yt1n = norm(yt1)

            # Gradient penalty needs input grads (apply to y0 only)
            need_grad = (lambda_grad_pos > 0) or (lambda_grad_vel > 0)
            if need_grad:
                y0n = y0n.detach().requires_grad_(True)

            opt.zero_grad(set_to_none=True)

            with autocast_ctx():
                I0_raw = model(y0n)
                I1_raw = model(y1n)

                # Gauge-fix only for invariance term
                I_all = torch.cat([I0_raw, I1_raw], dim=0)
                I_all_hat = gauge_fix(I_all)
                I0_hat = I_all_hat[: I0_raw.shape[0]]
                I1_hat = I_all_hat[I0_raw.shape[0] :]

                inv = invariance_loss(I0_hat, I1_hat)

                # Temporal smoothness: gauge-fix within temporal batch
                if lambda_time > 0:
                    It0_raw = model(yt0n)
                    It1_raw = model(yt1n)
                    It_all = torch.cat([It0_raw, It1_raw], dim=0)
                    It_all_hat = gauge_fix(It_all)
                    It0_hat = It_all_hat[: It0_raw.shape[0]]
                    It1_hat = It_all_hat[It0_raw.shape[0] :]
                    time_loss = temporal_smoothness_loss(It0_hat, It1_hat)
                else:
                    time_loss = torch.zeros((), device=device)

                # Separability (stage 2 only)
                if sep_weight > 0:
                    sep = separability_loss_representatives(I0_raw, tid, margin=margin)
                else:
                    sep = torch.zeros((), device=device)

                # Split gradient penalties on raw output
                if need_grad:
                    gpos, gvel = grad_penalty_split(I0_raw, y0n, pos_dim=pos_dim)
                else:
                    gpos = torch.zeros((), device=device)
                    gvel = torch.zeros((), device=device)

                total = (
                    inv
                    + float(lambda_time) * time_loss
                    + float(lambda_grad_pos) * gpos
                    + float(lambda_grad_vel) * gvel
                    + sep_weight * sep
                )

            scaler.scale(total).backward()
            scaler.step(opt)
            scaler.update()

            sum_total += float(total.detach().cpu())
            sum_inv += float(inv.detach().cpu())
            sum_time += float(time_loss.detach().cpu())
            sum_sep += float(sep.detach().cpu())
            sum_gpos += float(gpos.detach().cpu())
            sum_gvel += float(gvel.detach().cpu())
            n_batches += 1

        train_total = sum_total / max(1, n_batches)
        train_inv = sum_inv / max(1, n_batches)
        train_time = sum_time / max(1, n_batches)
        train_sep = sum_sep / max(1, n_batches)
        train_gpos = sum_gpos / max(1, n_batches)
        train_gvel = sum_gvel / max(1, n_batches)

        # ---- validation ----
        model.eval()
        val_inv_sum = 0.0
        val_time_sum = 0.0
        val_batches = 0
        val_time_batches = 0

        with torch.no_grad():
            for y0, y1, _tid, _aux in val_loader:
                y0 = y0.to(device, non_blocking=True)
                y1 = y1.to(device, non_blocking=True)
                y0n = norm(y0)
                y1n = norm(y1)
                with autocast_ctx():
                    I0_raw = model(y0n)
                    I1_raw = model(y1n)
                inv_raw = torch.mean((I0_raw - I1_raw) ** 2)
                val_inv_sum += float(inv_raw.detach().cpu())
                val_batches += 1

            if lambda_time > 0:
                for yt0, yt1, _tidt, _auxt in val_time_loader:
                    yt0 = yt0.to(device, non_blocking=True)
                    yt1 = yt1.to(device, non_blocking=True)
                    yt0n = norm(yt0)
                    yt1n = norm(yt1)
                    with autocast_ctx():
                        It0 = model(yt0n)
                        It1 = model(yt1n)
                    # raw temporal increment MSE as validation (more meaningful than gauge-fixed)
                    t_raw = torch.mean((It0 - It1) ** 2)
                    val_time_sum += float(t_raw.detach().cpu())
                    val_time_batches += 1

        val_inv = val_inv_sum / max(1, val_batches)
        val_time = val_time_sum / max(1, max(1, val_time_batches)) if lambda_time > 0 else None

        # Drift diagnostic: (max-min)/std along trajectory on held-out trajectories
        drift_stat = None
        if "Y_aug" in blob:
            Y_aug = blob["Y_aug"]
            val_trajs = np.unique(traj_id[val_idx])
            val_trajs = val_trajs[: min(len(val_trajs), 20)]
            drifts = []
            for ti in val_trajs:
                y_traj = torch.from_numpy(Y_aug[ti].astype(np.float32)).to(device)
                y_traj_n = norm(y_traj)
                with autocast_ctx():
                    I_traj = model(y_traj_n)
                I_traj = I_traj.detach().cpu().numpy()
                s = float(np.std(I_traj) + 1e-12)
                d = float(np.max(I_traj) - np.min(I_traj))
                drifts.append(d / s)
            if drifts:
                drift_stat = float(np.mean(drifts))

        # Save best by validation invariance
        if val_inv < best_val:
            best_val = val_inv
            payload = {
                "model_state_dict": model.state_dict(),
                "m": m,
                "width": width,
                "depth": depth,
                "dropout": dropout,
                "normalizer_mean": norm.mean.detach().cpu(),
                "normalizer_std": norm.std.detach().cpu(),
                "meta": meta,
                "data_path": data_path,
                "seed": seed,
                "best_val_inv": best_val,
                "lambda_grad_pos": float(lambda_grad_pos),
                "lambda_grad_vel": float(lambda_grad_vel),
                "lambda_time": float(lambda_time),
                "lambda_sep": float(lambda_sep),
                "margin": float(margin),
                "sep_start_epoch": int(sep_start_epoch),
                "pos_dim": int(pos_dim),
            }
            torch.save(payload, out_path)

        with open(log_path, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                epoch,
                sep_weight,
                train_total,
                train_inv,
                train_time,
                train_gpos,
                train_gvel,
                train_sep,
                val_inv,
                val_time,
                drift_stat,
                best_val,
            ])

        if epoch == 1 or epoch % 10 == 0:
            drift_txt = "" if drift_stat is None else f" | val drift (mean (max-min)/std) {drift_stat:.6g}"
            time_txt = "" if val_time is None else f" | val time {val_time:.6g}"
            print(
                f"Epoch {epoch:4d} | sep_w {sep_weight:.3g} | train total {train_total:.6g} "
                f"(inv {train_inv:.6g}, time {train_time:.6g}, gpos {train_gpos:.6g}, gvel {train_gvel:.6g}, sep {train_sep:.6g}) "
                f"| val inv {val_inv:.6g}{time_txt}{drift_txt} | best {best_val:.6g}"
            )

    print(f"Done. Best model saved to: {out_path}")
    print(f"Training log saved to: {log_path}")


# -----------------------------
# CLI
# -----------------------------

def main():
    p = argparse.ArgumentParser()

    script_dir = os.path.dirname(os.path.abspath(__file__))
    default_data = os.path.join(script_dir, "spherical_pendulum_pairs_multiview_randomlag_multi_exp.npz")

    p.add_argument("--data", type=str, default=default_data)
    p.add_argument("--out", type=str, default="invariant_model_noether.pt")
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--batch_size", type=int, default=2048)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--val_frac", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--width", type=int, default=256)
    p.add_argument("--depth", type=int, default=4)
    p.add_argument("--dropout", type=float, default=0.0)

    # Loss weights
    p.add_argument("--lambda_grad_pos", type=float, default=1e-3, help="Weight on gradient penalty for position block")
    p.add_argument("--lambda_grad_vel", type=float, default=1e-3, help="Weight on gradient penalty for velocity block")
    p.add_argument("--lambda_time", type=float, default=1e-2, help="Weight on temporal smoothness penalty")
    p.add_argument("--lambda_sep", type=float, default=0.05, help="Weight on weak separability term (stage 2)")
    p.add_argument("--margin", type=float, default=0.2, help="Separability margin (gauge-fixed units)")

    # Two-stage schedule
    p.add_argument("--sep_start_epoch", type=int, default=50, help="Epoch to start applying separability loss")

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
        lambda_grad_pos=args.lambda_grad_pos,
        lambda_grad_vel=args.lambda_grad_vel,
        lambda_time=args.lambda_time,
        lambda_sep=args.lambda_sep,
        margin=args.margin,
        sep_start_epoch=args.sep_start_epoch,
        num_workers=args.num_workers,
    )


if __name__ == "__main__":
    main()
