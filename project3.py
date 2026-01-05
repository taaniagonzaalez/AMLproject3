"""
Project: Effect of latent space compression on image classification performance
Dataset: Fashion-MNIST
Models: Convolutional Autoencoder + Latent-space Classifier
Framework: PyTorch

Run:
  python project_autoencoder_classifier.py

Notes:
- Trains one autoencoder per latent_dim, then trains a classifier on frozen latents.
- Produces:
  - A results table (printed)
  - accuracy_vs_latent.png
  - recon_loss_vs_latent.png
  - recon_grid_latent_{latent_dim}.png (optional grids)

If you're on Apple Silicon (MPS), it will use it automatically.
"""

import os
import math
import random
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.utils import make_grid, save_image

import matplotlib.pyplot as plt


# -----------------------------
# Config
# -----------------------------
@dataclass
class Config:
    data_dir: str = "./data"
    out_dir: str = "./outputs"
    batch_size: int = 256
    num_workers: int = 2

    # Autoencoder training
    ae_epochs: int = 12
    ae_lr: float = 1e-3
    ae_weight_decay: float = 1e-5

    # Classifier training (on frozen latents)
    clf_epochs: int = 12
    clf_lr: float = 3e-4
    clf_weight_decay: float = 1e-4

    # Experiment: list of latent dimensions to sweep
    latent_dims: Tuple[int, ...] = (4, 8, 16, 32, 64, 128)

    # Reproducibility
    seed: int = 42

    # Save reconstruction grids
    save_recon_grids: bool = True
    recon_grid_n: int = 32  # number of images in recon grid


# -----------------------------
# Reproducibility / Device
# -----------------------------
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # Determinism can slow down; enable if you want strict reproducibility
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    # Apple Silicon
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# -----------------------------
# Data
# -----------------------------
def get_dataloaders(cfg: Config) -> Tuple[DataLoader, DataLoader]:
    """
    Fashion-MNIST images are 28x28 grayscale.
    Preprocessing:
      - ToTensor() => float in [0,1]
      - (Optional) Normalize: for AE reconstruction MSE, staying in [0,1] is convenient.
    It builds training and test datasets and wraps them in DataLoaders
    """
    transform = transforms.Compose([
        transforms.ToTensor(),  # [0,1], shape [1,28,28]
    ])

    train_ds = datasets.FashionMNIST(cfg.data_dir, train=True, download=True, transform=transform)
    test_ds = datasets.FashionMNIST(cfg.data_dir, train=False, download=True, transform=transform)

    train_dl = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )
    test_dl = DataLoader(
        test_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )
    return train_dl, test_dl


# -----------------------------
# Models
# -----------------------------
class ConvAutoencoder(nn.Module):
    """
    Encoder: 1x28x28 -> feature map -> flatten -> latent vector (dim = latent_dim)
    Decoder: latent -> feature map -> transpose conv -> 1x28x28

    This is intentionally compact and stable for Fashion-MNIST.
    """
    def __init__(self, latent_dim: int):
        super().__init__()
        self.latent_dim = latent_dim

        # Encoder: 28 -> 14 -> 7
        self.enc = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1),  # 28 -> 14
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1), # 14 -> 7
            nn.ReLU(inplace=True),
        )
        self.enc_out_dim = 64 * 7 * 7
        self.enc_fc = nn.Linear(self.enc_out_dim, latent_dim)

        # Decoder
        self.dec_fc = nn.Linear(latent_dim, self.enc_out_dim)
        self.dec = nn.Sequential(
            nn.ConvTranspose2d(64, 32, kernel_size=3, stride=2, padding=1, output_padding=1),  # 7 -> 14
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(32, 1, kernel_size=3, stride=2, padding=1, output_padding=1),   # 14 -> 28
            nn.Sigmoid(),  # keep output in [0,1] for MSE against ToTensor()
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        h = self.enc(x)
        h = h.view(x.size(0), -1)
        z = self.enc_fc(h)
        return z

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        h = self.dec_fc(z)
        h = h.view(z.size(0), 64, 7, 7)
        x_hat = self.dec(h)
        return x_hat

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z = self.encode(x)
        x_hat = self.decode(z)
        return x_hat, z


class LatentClassifier(nn.Module):
    """
    Lightweight classifier operating on latent vectors.
    Two-layer MLP (still "lightweight") tends to be more robust than linear for small latents.
    """
    def __init__(self, latent_dim: int, num_classes: int = 10, hidden: int = 128, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


# -----------------------------
# Training / Evaluation Utils
# -----------------------------
@torch.no_grad()
def evaluate_recon_loss(ae: ConvAutoencoder, dl: DataLoader, device: torch.device) -> float:
    ae.eval()
    total_loss = 0.0
    total_n = 0
    for x, _ in dl:
        x = x.to(device)
        x_hat, _ = ae(x)
        loss = F.mse_loss(x_hat, x, reduction="sum")
        total_loss += loss.item()
        total_n += x.size(0)
    return total_loss / total_n


def train_autoencoder(ae: ConvAutoencoder, train_dl: DataLoader, test_dl: DataLoader, cfg: Config, device: torch.device) -> Dict[str, float]:
    ae.to(device)
    opt = torch.optim.AdamW(ae.parameters(), lr=cfg.ae_lr, weight_decay=cfg.ae_weight_decay)

    best_test = float("inf")
    for epoch in range(1, cfg.ae_epochs + 1):
        ae.train()
        running = 0.0
        n = 0
        for x, _ in train_dl:
            x = x.to(device)
            x_hat, _ = ae(x)
            loss = F.mse_loss(x_hat, x)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

            running += loss.item() * x.size(0)
            n += x.size(0)

        train_mse = running / n
        test_mse = evaluate_recon_loss(ae, test_dl, device)

        if test_mse < best_test:
            best_test = test_mse

        print(f"[AE] epoch {epoch:02d}/{cfg.ae_epochs} | train_mse={train_mse:.6f} | test_mse={test_mse:.6f}")

    return {"ae_test_mse": best_test}


@torch.no_grad()
def extract_latents(ae: ConvAutoencoder, dl: DataLoader, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Returns:
      Z: [N, latent_dim]
      y: [N]
    """
    ae.eval()
    zs = []
    ys = []
    for x, y in dl:
        x = x.to(device)
        z = ae.encode(x)
        zs.append(z.cpu())
        ys.append(y.cpu())
    return torch.cat(zs, dim=0), torch.cat(ys, dim=0)


def train_classifier_on_latents(
    ae: ConvAutoencoder,
    train_dl: DataLoader,
    test_dl: DataLoader,
    cfg: Config,
    device: torch.device,
) -> Dict[str, float]:
    """
    Freeze encoder, compute latents, train classifier on Z.
    """
    ae.to(device)
    for p in ae.parameters():
        p.requires_grad = False

    Z_train, y_train = extract_latents(ae, train_dl, device)
    Z_test, y_test = extract_latents(ae, test_dl, device)

    clf = LatentClassifier(latent_dim=Z_train.size(1)).to(device)
    opt = torch.optim.AdamW(clf.parameters(), lr=cfg.clf_lr, weight_decay=cfg.clf_weight_decay)

    # Create latent loaders (in-memory tensors)
    train_latent_ds = torch.utils.data.TensorDataset(Z_train, y_train)
    test_latent_ds = torch.utils.data.TensorDataset(Z_test, y_test)

    train_latent_dl = DataLoader(train_latent_ds, batch_size=cfg.batch_size, shuffle=True, drop_last=False)
    test_latent_dl = DataLoader(test_latent_ds, batch_size=cfg.batch_size, shuffle=False, drop_last=False)

    best_acc = 0.0
    for epoch in range(1, cfg.clf_epochs + 1):
        clf.train()
        for z, y in train_latent_dl:
            z = z.to(device)
            y = y.to(device)
            logits = clf(z)
            loss = F.cross_entropy(logits, y)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

        acc = evaluate_classifier(clf, test_latent_dl, device)
        best_acc = max(best_acc, acc)
        print(f"[CLF] epoch {epoch:02d}/{cfg.clf_epochs} | test_acc={acc:.4f}")

    return {"clf_best_test_acc": best_acc}


@torch.no_grad()
def evaluate_classifier(clf: nn.Module, dl: DataLoader, device: torch.device) -> float:
    clf.eval()
    correct = 0
    total = 0
    for z, y in dl:
        z = z.to(device)
        y = y.to(device)
        logits = clf(z)
        pred = logits.argmax(dim=1)
        correct += (pred == y).sum().item()
        total += y.size(0)
    return correct / total


@torch.no_grad()
def save_reconstruction_grid(ae: ConvAutoencoder, dl: DataLoader, device: torch.device, out_path: str, n: int = 32) -> None:
    """
    Saves a grid: first row originals, second row reconstructions.
    """
    ae.eval()
    x, _ = next(iter(dl))
    x = x[:n].to(device)
    x_hat, _ = ae(x)

    # stack originals and recons
    grid = torch.cat([x.cpu(), x_hat.cpu()], dim=0)  # [2n,1,28,28]
    grid = make_grid(grid, nrow=n, padding=2)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    save_image(grid, out_path)


def plot_metric(xs: List[int], ys: List[float], title: str, xlabel: str, ylabel: str, out_path: str) -> None:
    plt.figure()
    plt.plot(xs, ys, marker="o")
    plt.xscale("log", base=2)  # latent dims are powers of 2 typically; visually helpful
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.grid(True, which="both", linestyle="--", linewidth=0.5)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close()


# -----------------------------
# Main experiment
# -----------------------------
def main():
    cfg = Config()
    set_seed(cfg.seed)
    device = get_device()

    os.makedirs(cfg.out_dir, exist_ok=True)
    print(f"Device: {device}")
    print(f"Outputs: {cfg.out_dir}")

    train_dl, test_dl = get_dataloaders(cfg)

    results = []  # list of dicts

    for latent_dim in cfg.latent_dims:
        print("\n" + "=" * 70)
        print(f"Latent dim = {latent_dim}")
        print("=" * 70)

        ae = ConvAutoencoder(latent_dim=latent_dim)

        # Train AE
        ae_metrics = train_autoencoder(ae, train_dl, test_dl, cfg, device)

        # Optional: save reconstruction grids
        if cfg.save_recon_grids:
            recon_path = os.path.join(cfg.out_dir, f"recon_grid_latent_{latent_dim}.png")
            save_reconstruction_grid(ae, test_dl, device, recon_path, n=cfg.recon_grid_n)
            print(f"Saved recon grid: {recon_path}")

        # Train classifier on frozen latents
        clf_metrics = train_classifier_on_latents(ae, train_dl, test_dl, cfg, device)

        row = {
            "latent_dim": latent_dim,
            "ae_test_mse": ae_metrics["ae_test_mse"],
            "clf_best_test_acc": clf_metrics["clf_best_test_acc"],
        }
        results.append(row)

    # Print results table
    print("\n" + "#" * 70)
    print("Final Results")
    print("#" * 70)
    print(f"{'latent_dim':>10} | {'ae_test_mse':>12} | {'clf_best_test_acc':>16}")
    print("-" * 46)
    for r in results:
        print(f"{r['latent_dim']:>10d} | {r['ae_test_mse']:>12.6f} | {r['clf_best_test_acc']:>16.4f}")

    # Plots
    xs = [r["latent_dim"] for r in results]
    recon = [r["ae_test_mse"] for r in results]
    acc = [r["clf_best_test_acc"] for r in results]

    plot_metric(
        xs, acc,
        title="Classification accuracy vs latent dimension (Fashion-MNIST)",
        xlabel="Latent dimension (log2 scale)",
        ylabel="Test accuracy",
        out_path=os.path.join(cfg.out_dir, "accuracy_vs_latent.png"),
    )
    plot_metric(
        xs, recon,
        title="Reconstruction MSE vs latent dimension (Fashion-MNIST)",
        xlabel="Latent dimension (log2 scale)",
        ylabel="Test reconstruction MSE",
        out_path=os.path.join(cfg.out_dir, "recon_loss_vs_latent.png"),
    )

    print(f"\nSaved plots:")
    print(f"  - {os.path.join(cfg.out_dir, 'accuracy_vs_latent.png')}")
    print(f"  - {os.path.join(cfg.out_dir, 'recon_loss_vs_latent.png')}")


if __name__ == "__main__":
    main()
