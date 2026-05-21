"""
network.py

Train a neural network F_theta that learns a time-h integrator in measurement space:
    F_theta(y_k, ydot_k) ≈ y_{k+1}.

Dataset format (.npz) expected (minimal):
  Required arrays:
    - Y:      (N, m_raw)     float32   measurements at time k  (positions/features)
    - Ydot:   (N, m_raw)     float32   finite-difference velocity proxy at time k
    - Ynext:  (N, m_raw)     float32   measurements at time k+1
    - traj_id:(N,)           int64     trajectory index i
    - k:      (N,)           int64     time index k (optional but useful for diagnostics)

  Optional:
    - meta_json: JSON string with camera + physical parameters, dt, etc.

Training:
  - Prediction loss: Huber (Smooth L1) or MSE between F_theta(y,ydot) and y_next.
  - Optional gradient penalties (input sensitivity) split across y and ydot:
        gpos = E[|| d(sum F)/dy ||^2], gvel = E[|| d(sum F)/dydot ||^2]
    (You can later swap this for a Hutchinson/Jacobian Frobenius proxy.)

Run:
  python network.py --data spherical_pendulum_triplets.npz

Outputs:
  - integrator_model.pt : best checkpoint by validation prediction loss
  - integrator_model_training_log.csv
"""

import argparse
import csv
import json
import os
from dataclasses import dataclass
from typing import Dict, Tuple, Optional, List

import numpy as np
import torch
import torch.nn as nn

# AMP API compatibility
from torch.amp.grad_scaler import GradScaler
from torch.amp.autocast_mode import autocast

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

class TripletDataset(Dataset):
    """Returns (y, ydot, y_next, traj_id, k)."""

    def __init__(
        self,
        Y: np.ndarray,
        Ydot: np.ndarray,
        Ynext: np.ndarray,
        traj_id: np.ndarray,
        k: Optional[np.ndarray] = None,
    ):
        self.Y = torch.from_numpy(Y.astype(np.float32))
        self.Ydot = torch.from_numpy(Ydot.astype(np.float32))
        self.Ynext = torch.from_numpy(Ynext.astype(np.float32))
        self.traj_id = torch.from_numpy(traj_id.astype(np.int64))
        if k is None:
            k = np.zeros((len(traj_id),), dtype=np.int64)
        self.k = torch.from_numpy(k.astype(np.int64))

    def __len__(self) -> int:
        return self.Y.shape[0]

    def __getitem__(self, idx: int):
        return self.Y[idx], self.Ydot[idx], self.Ynext[idx], self.traj_id[idx], self.k[idx]


# -----------------------------
# Model
# -----------------------------

class IntegratorMLP(nn.Module):
    """
    Predict y_next in R^m from (y, ydot) in R^m x R^m.

    Input:  concat([y, ydot]) in R^{2m}
    Output: y_next in R^m
    """

    def __init__(self, m: int, hidden_channels: List[int], dropout: float = 0.0):
        super().__init__()
        if len(hidden_channels) < 1:
            raise ValueError("hidden_channels must have at least one entry")

        layers: List[nn.Module] = []
        in_dim = 2 * m
        for h in hidden_channels:
            layers.append(nn.Linear(in_dim, h))
            layers.append(nn.SiLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            in_dim = h
        layers.append(nn.Linear(in_dim, m))
        self.net = nn.Sequential(*layers)

    def forward(self, y: torch.Tensor, ydot: torch.Tensor) -> torch.Tensor:
        x = torch.cat([y, ydot], dim=1)  # (B, 2m)
        return self.net(x)               # (B, m)


# -----------------------------
# Loss components
# -----------------------------

def grad_penalty_split(
    F: torch.Tensor,
    Y: torch.Tensor,
    Ydot: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Returns scalars:
      gpos = E[ || d(sum_{b,j} F_{b,j})/dY ||^2_row ]
      gvel = E[ || d(sum_{b,j} F_{b,j})/dYdot ||^2_row ]

    where ||.||^2_row means sum over feature dim for each sample, then mean over batch.
    """
    gradY = torch.autograd.grad(F.sum(), Y, create_graph=True)[0]       # (B,m)
    gradYdot = torch.autograd.grad(F.sum(), Ydot, create_graph=True)[0] # (B,m)
    gpos = torch.mean(torch.sum(gradY * gradY, dim=1))
    gvel = torch.mean(torch.sum(gradYdot * gradYdot, dim=1))
    return gpos, gvel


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
    hidden: List[int],
    dropout: float,
    lambda_gpos: float,
    lambda_gvel: float,
    huber_delta: float,
    num_workers: int,
) -> None:
    set_seed(seed)

    blob = load_npz(data_path)

    # Required
    for key in ("y", "ydot", "y_next", "traj_id"):
        if key not in blob:
            raise ValueError(f"NPZ must contain '{key}'")

    y = blob["y"]
    ydot = blob["ydot"]
    y_next = blob["y_next"]
    traj_id = blob["traj_id"]
    k = blob["k"]


    # Optional meta
    meta = {}
    if "meta_json" in blob:
        try:
            meta = json.loads(str(blob["meta_json"]))
        except Exception:
            meta = {"meta_json_raw": str(blob["meta_json"])}

    if y.ndim != 2:
        raise ValueError(f"Expected Y shape (N,m); got {y.shape}")
    if ydot.shape != y.shape or y_next.shape != y.shape:
        raise ValueError(f"Expected Ydot and Ynext to match Y shape; got {ydot.shape}, {y_next.shape}")

    N, m = y.shape

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = (device.type == "cuda")

    # Split by trajectory (hold out whole trajectories)
    train_idx, val_idx = split_by_trajectory(traj_id, val_frac=val_frac, seed=seed)

    # Normalizers: compute on TRAIN only
    # (We normalize Y and Ydot separately. Ynext uses the Y normalizer.)
    norm_y = compute_feature_normalizer(y[train_idx])
    norm_ydot = compute_feature_normalizer(ydot[train_idx])

    norm_y.mean = norm_y.mean.to(device)
    norm_y.std = norm_y.std.to(device)
    norm_ydot.mean = norm_ydot.mean.to(device)
    norm_ydot.std = norm_ydot.std.to(device)

    # Datasets / loaders
    train_ds = TripletDataset(y[train_idx], ydot[train_idx], y_next[train_idx], traj_id[train_idx], None if k is None else k[train_idx])
    val_ds = TripletDataset(y[val_idx], ydot[val_idx], y_next[val_idx], traj_id[val_idx], None if k is None else k[val_idx])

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

    # Model / optimizer / loss
    model = IntegratorMLP(m=m, hidden_channels=hidden, dropout=dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    # Prediction loss: Huber (SmoothL1)
    crit = nn.HuberLoss(delta=huber_delta, reduction="mean")

    # AMP scaler
    try:
        scaler = GradScaler(device_type=device.type, enabled=use_amp)
    except TypeError:
        scaler = GradScaler(enabled=use_amp)

    def autocast_ctx():
        try:
            return autocast(device_type=device.type, enabled=use_amp)
        except TypeError:
            return autocast(enabled=use_amp)

    # Logging
    log_path = os.path.splitext(out_path)[0] + "_training_log.csv"
    with open(log_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "epoch",
            "train_total",
            "train_pred",
            "train_gpos",
            "train_gvel",
            "val_pred",
            "best_val_pred",
        ])

    best_val = float("inf")

    for epoch in range(1, epochs + 1):
        # ---- train ----
        model.train()
        sum_total = 0.0
        sum_pred = 0.0
        sum_gpos = 0.0
        sum_gvel = 0.0
        n_batches = 0

        for Y, Ydot, Y_next, _tid, _k in train_loader:
            Y = Y.to(device, non_blocking=True)
            Ydot = Ydot.to(device, non_blocking=True)
            Y_next = Y_next.to(device, non_blocking=True)

            # Normalize
            Y_n = norm_y(Y)
            Ydot_n = norm_ydot(Ydot)
            Y_next_n = norm_y(Y_next)

            # For gradient penalties, we need gradients wrt inputs
            if (lambda_gpos > 0) or (lambda_gvel > 0):
                Y_n = Y_n.detach().requires_grad_(lambda_gpos > 0)
                Ydot_n = Ydot_n.detach().requires_grad_(lambda_gvel > 0)

            opt.zero_grad(set_to_none=True)

            with autocast_ctx():
                F = model(Y_n, Ydot_n)  # predicts normalized y_next
                pred = crit(F, Y_next_n)

                if (lambda_gpos > 0) or (lambda_gvel > 0):
                    gpos, gvel = grad_penalty_split(F, Y_n, Ydot_n)
                else:
                    gpos = torch.zeros((), device=device)
                    gvel = torch.zeros((), device=device)

                total = pred + lambda_gpos * gpos + lambda_gvel * gvel

            scaler.scale(total).backward()
            scaler.step(opt)
            scaler.update()

            sum_total += float(total.detach().cpu())
            sum_pred += float(pred.detach().cpu())
            sum_gpos += float(gpos.detach().cpu())
            sum_gvel += float(gvel.detach().cpu())
            n_batches += 1

        train_total = sum_total / max(1, n_batches)
        train_pred = sum_pred / max(1, n_batches)
        train_gpos = sum_gpos / max(1, n_batches)
        train_gvel = sum_gvel / max(1, n_batches)

        # ---- validation ----
        model.eval()
        val_pred_sum = 0.0
        val_batches = 0

        with torch.no_grad():
            for Y, Ydot, Y_next, _tid, _k in val_loader:
                Y = Y.to(device, non_blocking=True)
                Ydot = Ydot.to(device, non_blocking=True)
                Y_next = Y_next.to(device, non_blocking=True)

                Y_n = norm_y(Y)
                Ydot_n = norm_ydot(Ydot)
                Y_next_n = norm_y(Y_next)

                with autocast_ctx():
                    F = model(Y_n, Ydot_n)
                    pred = crit(F, Y_next_n)

                val_pred_sum += float(pred.detach().cpu())
                val_batches += 1

        val_pred = val_pred_sum / max(1, val_batches)

        # Save best
        if val_pred < best_val:
            best_val = val_pred
            payload = {
                "model_state_dict": model.state_dict(),
                "m": int(m),
                "hidden": list(map(int, hidden)),
                "dropout": float(dropout),
                "normalizer_y_mean": norm_y.mean.detach().cpu(),
                "normalizer_y_std": norm_y.std.detach().cpu(),
                "normalizer_ydot_mean": norm_ydot.mean.detach().cpu(),
                "normalizer_ydot_std": norm_ydot.std.detach().cpu(),
                "meta": meta,
                "data_path": data_path,
                "seed": int(seed),
                "best_val_pred": float(best_val),
                "lambda_gpos": float(lambda_gpos),
                "lambda_gvel": float(lambda_gvel),
                "huber_delta": float(huber_delta),
            }
            torch.save(payload, out_path)

        # Log
        with open(log_path, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                epoch,
                train_total,
                train_pred,
                train_gpos,
                train_gvel,
                val_pred,
                best_val,
            ])

        if epoch == 1 or epoch % 10 == 0:
            print(
                f"Epoch {epoch:4d} | train total {train_total:.6g} "
                f"(pred {train_pred:.6g}, gpos {train_gpos:.6g}, gvel {train_gvel:.6g}) "
                f"| val pred {val_pred:.6g} | best {best_val:.6g}"
            )

    print(f"Done. Best model saved to: {out_path}")
    print(f"Training log saved to: {log_path}")


# -----------------------------
# CLI
# -----------------------------

def main():
    p = argparse.ArgumentParser()

    script_dir = os.path.dirname(os.path.abspath(__file__))
    default_data = os.path.join(script_dir, "spherical_pendulum_nextstep_supervised.npz")

    p.add_argument("--data", type=str, default=default_data, help="Path to training data (.npz)")
    p.add_argument("--out", type=str, default="integrator_model.pt", help="Output model checkpoint")
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--batch_size", type=int, default=2048)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--val_frac", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=0)

    # Architecture
    p.add_argument("--hidden", type=str, default="256,256,256", help="Comma-separated hidden layer widths")
    p.add_argument("--dropout", type=float, default=0.0)

    # Regularization
    p.add_argument("--lambda_gpos", type=float, default=0.0, help="Weight on position-input gradient penalty")
    p.add_argument("--lambda_gvel", type=float, default=0.0, help="Weight on velocity-input gradient penalty")
    p.add_argument("--huber_delta", type=float, default=1.0, help="Huber delta (SmoothL1 transition)")

    p.add_argument("--num_workers", type=int, default=0)

    args = p.parse_args()

    if not os.path.isfile(args.data):
        raise FileNotFoundError(f"Could not find data file: {args.data}")

    hidden = [int(x.strip()) for x in args.hidden.split(",") if x.strip()]

    train(
        data_path=args.data,
        out_path=args.out,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        val_frac=args.val_frac,
        seed=args.seed,
        hidden=hidden,
        dropout=args.dropout,
        lambda_gpos=args.lambda_gpos,
        lambda_gvel=args.lambda_gvel,
        huber_delta=args.huber_delta,
        num_workers=args.num_workers,
    )


if __name__ == "__main__":
    main()
