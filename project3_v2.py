#!/usr/bin/env python3
"""
Project: Effect of latent-space compression on CIFAR-10 classification performance

Pipeline
1) Train convolutional autoencoder (AE) on CIFAR-10 train images (unsupervised).
2) Freeze encoder; extract latent vectors for train/test.
3) Train a "hyper-parameter-light" classifier: Logistic Regression (multinomial) on latent vectors.
4) Repeat for multiple latent dimensions and multiple random seeds.
5) Save ALL results to CSV; generate plots to compare latent dimensions.

Notes (methodology aligned with your professor’s feedback)
- Critical hyperparameter studied: latent_dim
- Non-critical hyperparameters are fixed (AE architecture, optimizer, LR, epochs, batch size, etc.)
- Statistical correctness: multiple seeds; report mean/std; plots with error bars.

Requirements
- python >=3.9
- torch, torchvision, numpy, pandas, matplotlib, scikit-learn

Example usage
  python cifar10_latent_compression.py \
    --out_dir ./outputs \
    --latent_dims 16 32 64 128 256 \
    --seeds 0 1 2 \
    --ae_epochs 30 \
    --max_train_features 50000 \
    --max_test_features 10000

"""

import argparse
import logging
import os
import random
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score

import matplotlib.pyplot as plt


# -----------------------------
# Logging
# -----------------------------
def setup_logging(out_dir: Path, level: str = "INFO") -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    log_file = out_dir / "run.log"

    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(log_file, mode="w"),
        ],
    )

    logging.info("Logging initialized.")
    logging.info("Log file: %s", str(log_file))


# -----------------------------
# Reproducibility
# -----------------------------
def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    logging.info("Seed set to %d", seed)


# -----------------------------
# Data
# -----------------------------
def get_cifar10_loaders(
    data_dir: Path,
    batch_size: int,
    num_workers: int,
    seed: int,
) -> Tuple[DataLoader, DataLoader]:
    """
    Returns train/test dataloaders for CIFAR-10 with fixed transforms.
    We train AE on normalized images; for reconstruction, we keep normalization and compare in that space.
    """
    # Normalize CIFAR-10 to a standard range for stable AE training.
    # Mean/std are common CIFAR-10 statistics.
    mean = (0.4914, 0.4822, 0.4465)
    std = (0.2470, 0.2435, 0.2616)

    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )

    train_ds = datasets.CIFAR10(root=str(data_dir), train=True, download=True, transform=transform)
    test_ds = datasets.CIFAR10(root=str(data_dir), train=False, download=True, transform=transform)

    # To make DataLoader shuffling reproducible
    g = torch.Generator()
    g.manual_seed(seed)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        generator=g,
        drop_last=False,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
    )

    logging.info("Loaded CIFAR-10: train=%d, test=%d", len(train_ds), len(test_ds))
    return train_loader, test_loader


# -----------------------------
# Model: Convolutional Autoencoder
# -----------------------------
class ConvAutoencoder(nn.Module):
    """
    Simple convolutional autoencoder for CIFAR-10 (3x32x32).
    Latent is a vector of size latent_dim.
    """

    def __init__(self, latent_dim: int):
        super().__init__()
        self.latent_dim = latent_dim

        # Encoder: 3x32x32 -> 128x4x4 -> latent_dim
        self.enc = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1),   # 32x32 -> 16x16
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),  # 16x16 -> 8x8
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 3, stride=2, padding=1), # 8x8 -> 4x4
            nn.ReLU(inplace=True),
        )
        self.enc_fc = nn.Linear(128 * 4 * 4, latent_dim)

        # Decoder: latent_dim -> 128x4x4 -> 3x32x32
        self.dec_fc = nn.Linear(latent_dim, 128 * 4 * 4)
        self.dec = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1),  # 4x4 -> 8x8
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1),   # 8x8 -> 16x16
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(32, 3, 4, stride=2, padding=1),    # 16x16 -> 32x32
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        h = self.enc(x)
        h = h.flatten(1)
        z = self.enc_fc(h)
        return z

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        h = self.dec_fc(z)
        h = h.view(-1, 128, 4, 4)
        x_hat = self.dec(h)
        return x_hat

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z = self.encode(x)
        x_hat = self.decode(z)
        return x_hat, z


# -----------------------------
# Training / Evaluation
# -----------------------------
@dataclass
class AEConfig:
    latent_dim: int
    epochs: int = 30
    lr: float = 1e-3
    weight_decay: float = 0.0
    optimizer: str = "adam"
    recon_loss: str = "mse"  # fixed


def train_autoencoder(
    model: ConvAutoencoder,
    train_loader: DataLoader,
    device: torch.device,
    cfg: AEConfig,
    log_interval: int = 200,
) -> Dict[str, float]:
    model.train()

    if cfg.optimizer.lower() == "adam":
        opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    else:
        raise ValueError(f"Unsupported optimizer: {cfg.optimizer}")

    start = time.time()
    history = []

    logging.info("Training AE | latent_dim=%d | epochs=%d | lr=%g", cfg.latent_dim, cfg.epochs, cfg.lr)

    for epoch in range(1, cfg.epochs + 1):
        epoch_loss = 0.0
        n = 0

        for step, (x, _) in enumerate(train_loader, start=1):
            x = x.to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            x_hat, _ = model(x)
            loss = F.mse_loss(x_hat, x)
            loss.backward()
            opt.step()

            bs = x.size(0)
            epoch_loss += loss.item() * bs
            n += bs

            if step % log_interval == 0:
                logging.info("AE epoch %d/%d | step %d | batch_mse=%.6f", epoch, cfg.epochs, step, loss.item())

        epoch_mse = epoch_loss / max(n, 1)
        history.append(epoch_mse)
        logging.info("AE epoch %d/%d completed | epoch_mse=%.6f", epoch, cfg.epochs, epoch_mse)

    elapsed = time.time() - start
    logging.info("AE training finished | latent_dim=%d | time=%.1fs | final_mse=%.6f",
                 cfg.latent_dim, elapsed, history[-1])

    return {
        "ae_final_train_mse": float(history[-1]),
        "ae_train_time_sec": float(elapsed),
    }


@torch.no_grad()
def evaluate_reconstruction_mse(
    model: ConvAutoencoder,
    loader: DataLoader,
    device: torch.device,
    max_batches: int = 0,
) -> float:
    model.eval()
    total = 0.0
    n = 0
    for i, (x, _) in enumerate(loader, start=1):
        x = x.to(device, non_blocking=True)
        x_hat, _ = model(x)
        mse = F.mse_loss(x_hat, x, reduction="sum").item()
        total += mse
        n += x.numel()  # sum over all elements
        if max_batches and i >= max_batches:
            break

    # mean squared error per element
    return float(total / max(n, 1))


@torch.no_grad()
def extract_latents(
    model: ConvAutoencoder,
    loader: DataLoader,
    device: torch.device,
    max_items: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Returns: (Z, y) as numpy arrays.
    If max_items > 0, truncate to that number of samples.
    """
    model.eval()
    zs = []
    ys = []

    collected = 0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        z = model.encode(x).detach().cpu().numpy()
        zs.append(z)
        ys.append(y.numpy())

        collected += z.shape[0]
        if max_items and collected >= max_items:
            break

    Z = np.concatenate(zs, axis=0)
    y = np.concatenate(ys, axis=0)

    if max_items and Z.shape[0] > max_items:
        Z = Z[:max_items]
        y = y[:max_items]

    logging.info("Extracted latents: Z.shape=%s, y.shape=%s", str(Z.shape), str(y.shape))
    return Z, y


def train_and_eval_logreg(
    Z_train: np.ndarray,
    y_train: np.ndarray,
    Z_test: np.ndarray,
    y_test: np.ndarray,
    max_iter: int = 2000,
) -> Dict[str, float]:
    """
    Logistic Regression classifier with minimal tuning.
    We still must choose C; keep it fixed to reduce variance source.
    """
    clf = Pipeline(
        steps=[
            ("scaler", StandardScaler(with_mean=True, with_std=True)),
            ("logreg", LogisticRegression(
                penalty="l2",
                C=1.0,                     # fixed "reasonable" value
                solver="lbfgs",
                multi_class="multinomial",
                max_iter=max_iter,
                n_jobs=-1,
                verbose=0,
            )),
        ]
    )

    start = time.time()
    clf.fit(Z_train, y_train)
    train_time = time.time() - start

    y_pred = clf.predict(Z_test)
    acc = accuracy_score(y_test, y_pred)

    return {
        "logreg_test_accuracy": float(acc),
        "logreg_train_time_sec": float(train_time),
    }


# -----------------------------
# Plots / Artifacts
# -----------------------------
def plot_metric_vs_latent_dim(
    df: pd.DataFrame,
    metric: str,
    out_path: Path,
    title: str,
    ylabel: str,
) -> None:
    """
    Plot mean ± std of a metric across seeds for each latent_dim.
    """
    agg = df.groupby("latent_dim")[metric].agg(["mean", "std"]).reset_index()

    plt.figure()
    plt.errorbar(agg["latent_dim"], agg["mean"], yerr=agg["std"], fmt="-o", capsize=4)
    plt.xscale("log", base=2) if (agg["latent_dim"].nunique() >= 4 and (agg["latent_dim"].min() >= 2)) else None
    plt.title(title)
    plt.xlabel("Latent dimension")
    plt.ylabel(ylabel)
    plt.grid(True, linestyle="--", linewidth=0.5, alpha=0.6)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()

    logging.info("Saved plot: %s", str(out_path))


@torch.no_grad()
def save_reconstruction_grid(
    model: ConvAutoencoder,
    loader: DataLoader,
    device: torch.device,
    out_path: Path,
    n_images: int = 8,
) -> None:
    """
    Save a simple grid: first row originals, second row reconstructions.
    Images are in normalized space; for visualization we unnormalize.
    """
    model.eval()

    # CIFAR-10 normalization used in data pipeline:
    mean = np.array([0.4914, 0.4822, 0.4465], dtype=np.float32)
    std = np.array([0.2470, 0.2435, 0.2616], dtype=np.float32)

    x, _ = next(iter(loader))
    x = x[:n_images].to(device, non_blocking=True)
    x_hat, _ = model(x)

    x = x.detach().cpu().numpy()
    x_hat = x_hat.detach().cpu().numpy()

    def unnorm(img):
        # img: (3, H, W)
        return np.clip((img * std[:, None, None] + mean[:, None, None]), 0.0, 1.0)

    fig, axes = plt.subplots(2, n_images, figsize=(2 * n_images, 4))
    for i in range(n_images):
        axes[0, i].imshow(np.transpose(unnorm(x[i]), (1, 2, 0)))
        axes[0, i].axis("off")
        axes[0, i].set_title("orig" if i == 0 else "")

        axes[1, i].imshow(np.transpose(unnorm(x_hat[i]), (1, 2, 0)))
        axes[1, i].axis("off")
        axes[1, i].set_title("recon" if i == 0 else "")

    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()

    logging.info("Saved recon grid: %s", str(out_path))


# -----------------------------
# Main experiment loop
# -----------------------------
def run_one_setting(
    latent_dim: int,
    seed: int,
    args: argparse.Namespace,
    device: torch.device,
    train_loader: DataLoader,
    test_loader: DataLoader,
    out_dir: Path,
) -> Dict[str, float]:
    """
    Runs: AE training -> recon eval -> latent extraction -> LogReg training/eval
    Returns one row of results.
    """
    logging.info("=== RUN START | latent_dim=%d | seed=%d ===", latent_dim, seed)
    seed_everything(seed)

    # Model
    model = ConvAutoencoder(latent_dim=latent_dim).to(device)
    cfg = AEConfig(
        latent_dim=latent_dim,
        epochs=args.ae_epochs,
        lr=args.ae_lr,
        weight_decay=args.ae_weight_decay,
        optimizer=args.ae_optimizer,
    )

    # Train AE
    train_stats = train_autoencoder(model, train_loader, device, cfg, log_interval=args.log_interval)

    # Recon MSE on train/test (per-element)
    train_recon_mse = evaluate_reconstruction_mse(model, train_loader, device, max_batches=args.recon_eval_max_batches)
    test_recon_mse = evaluate_reconstruction_mse(model, test_loader, device, max_batches=args.recon_eval_max_batches)
    logging.info("Recon MSE | train=%.6e | test=%.6e", train_recon_mse, test_recon_mse)

    # Save recon examples (illustrative / anecdotal)
    recon_path = out_dir / f"recon_latent{latent_dim}_seed{seed}.png"
    save_reconstruction_grid(model, test_loader, device, recon_path, n_images=args.recon_grid_n)

    # Extract latents
    Z_train, y_train = extract_latents(model, train_loader, device, max_items=args.max_train_features)
    Z_test, y_test = extract_latents(model, test_loader, device, max_items=args.max_test_features)

    # LogReg
    clf_stats = train_and_eval_logreg(Z_train, y_train, Z_test, y_test, max_iter=args.logreg_max_iter)
    logging.info("LogReg test accuracy=%.4f", clf_stats["logreg_test_accuracy"])

    row = {
        "latent_dim": latent_dim,
        "seed": seed,
        "device": str(device),
        "ae_epochs": args.ae_epochs,
        "ae_lr": args.ae_lr,
        "ae_weight_decay": args.ae_weight_decay,
        "batch_size": args.batch_size,
        "logreg_C_fixed": 1.0,
        "max_train_features": args.max_train_features,
        "max_test_features": args.max_test_features,
        "recon_train_mse_per_elem": train_recon_mse,
        "recon_test_mse_per_elem": test_recon_mse,
        **train_stats,
        **clf_stats,
    }

    logging.info("=== RUN END | latent_dim=%d | seed=%d ===", latent_dim, seed)
    return row


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--out_dir", type=str, required=True, help="Output directory for logs, csv, plots, recon images.")
    p.add_argument("--data_dir", type=str, default="./data", help="Where CIFAR-10 will be downloaded/cached.")

    p.add_argument("--latent_dims", type=int, nargs="+", default=[16, 32, 64, 128, 256])
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])

    # AE fixed hyperparameters (non-critical)
    p.add_argument("--ae_epochs", type=int, default=30)
    p.add_argument("--ae_lr", type=float, default=1e-3)
    p.add_argument("--ae_weight_decay", type=float, default=0.0)
    p.add_argument("--ae_optimizer", type=str, default="adam")

    # DataLoader
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--num_workers", type=int, default=2)

    # Feature extraction limits (for speed / memory; set 0 to use full set)
    p.add_argument("--max_train_features", type=int, default=0)
    p.add_argument("--max_test_features", type=int, default=0)

    # Logistic regression
    p.add_argument("--logreg_max_iter", type=int, default=2000)

    # Recon evaluation speed control
    p.add_argument("--recon_eval_max_batches", type=int, default=0, help="0 means evaluate full loader.")
    p.add_argument("--recon_grid_n", type=int, default=8)

    # Logging
    p.add_argument("--log_level", type=str, default="INFO")
    p.add_argument("--log_interval", type=int, default=200)

    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    data_dir = Path(args.data_dir)
    setup_logging(out_dir, args.log_level)

    logging.info("Arguments: %s", args)

    device = torch.device("mps" if torch.mps.is_available() else "cpu")
    logging.info("Using device: %s", device)

    # Build loaders once (shuffle seed set later for run-level determinism)
    # We still pass a seed here for DataLoader generator.
    base_seed = args.seeds[0] if len(args.seeds) > 0 else 0
    train_loader, test_loader = get_cifar10_loaders(
        data_dir=data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=base_seed,
    )

    results: List[Dict[str, float]] = []
    t0 = time.time()

    # Run grid
    for latent_dim in args.latent_dims:
        for seed in args.seeds:
            row = run_one_setting(
                latent_dim=latent_dim,
                seed=seed,
                args=args,
                device=device,
                train_loader=train_loader,
                test_loader=test_loader,
                out_dir=out_dir,
            )
            results.append(row)

            # Incremental save to reduce risk of losing progress
            df_tmp = pd.DataFrame(results)
            df_tmp.to_csv(out_dir / "results.csv", index=False)
            logging.info("Updated results CSV with %d rows.", len(df_tmp))

    elapsed = time.time() - t0
    logging.info("All experiments completed in %.1fs", elapsed)

    # Final results
    df = pd.DataFrame(results)
    results_csv = out_dir / "results.csv"
    df.to_csv(results_csv, index=False)
    logging.info("Saved final results to: %s", str(results_csv))

    # Plots
    plot_metric_vs_latent_dim(
        df,
        metric="logreg_test_accuracy",
        out_path=out_dir / "plot_accuracy_vs_latent.png",
        title="CIFAR-10: Logistic Regression Accuracy vs Latent Dimension",
        ylabel="Test accuracy",
    )
    plot_metric_vs_latent_dim(
        df,
        metric="recon_test_mse_per_elem",
        out_path=out_dir / "plot_recon_mse_vs_latent.png",
        title="CIFAR-10: Reconstruction MSE vs Latent Dimension",
        ylabel="Test reconstruction MSE (per element)",
    )

    # Optional: trade-off plot (mean recon vs mean acc)
    agg = df.groupby("latent_dim").agg(
        acc_mean=("logreg_test_accuracy", "mean"),
        acc_std=("logreg_test_accuracy", "std"),
        recon_mean=("recon_test_mse_per_elem", "mean"),
        recon_std=("recon_test_mse_per_elem", "std"),
    ).reset_index()

    plt.figure()
    plt.errorbar(
        agg["recon_mean"],
        agg["acc_mean"],
        xerr=agg["recon_std"],
        yerr=agg["acc_std"],
        fmt="o",
        capsize=4,
    )
    for _, r in agg.iterrows():
        plt.annotate(f"{int(r['latent_dim'])}", (r["recon_mean"], r["acc_mean"]))
    plt.title("CIFAR-10: Accuracy vs Reconstruction Error (labels=latent_dim)")
    plt.xlabel("Test reconstruction MSE (per element)")
    plt.ylabel("Test accuracy (LogReg on latents)")
    plt.grid(True, linestyle="--", linewidth=0.5, alpha=0.6)
    plt.tight_layout()
    tradeoff_path = out_dir / "plot_tradeoff_acc_vs_recon.png"
    plt.savefig(tradeoff_path, dpi=200)
    plt.close()
    logging.info("Saved plot: %s", str(tradeoff_path))

    # Save aggregated table
    agg_csv = out_dir / "results_aggregated.csv"
    agg.to_csv(agg_csv, index=False)
    logging.info("Saved aggregated results to: %s", str(agg_csv))

    logging.info("Done.")


if __name__ == "__main__":
    main()
