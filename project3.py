"""
Project: Effect of latent space compression on image classification performance
Dataset: Fashion-MNIST
Models:
  - Convolutional Autoencoder + Latent-space Classifier
  - Baseline CNN Classifier
Framework: PyTorch

Outputs:
- experiment.log
- results.csv
- accuracy_vs_latent.png
- recon_loss_vs_latent.png
- recon_grid_latent_{latent_dim}.png
"""

import os
import time
import csv
import random
import logging
from logging.handlers import RotatingFileHandler
from dataclasses import dataclass
from typing import Tuple, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets, transforms
from torchvision.utils import make_grid, save_image
import matplotlib.pyplot as plt


# =====================================================
# Config
# =====================================================
@dataclass
class Config:
    data_dir: str = "./data"
    out_dir: str = "./outputs"
    batch_size: int = 256
    num_workers: int = 2

    ae_epochs: int = 12
    ae_lr: float = 1e-3
    ae_weight_decay: float = 1e-5

    clf_epochs: int = 12
    clf_lr: float = 3e-4
    clf_weight_decay: float = 1e-4

    latent_dims: Tuple[int, ...] = (4, 8, 16, 32, 64, 128, 256, 512)

    seed: int = 42
    save_recon_grids: bool = True
    recon_grid_n: int = 32


# =====================================================
# Utilities
# =====================================================
def configure_logging(out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    log_file = os.path.join(out_dir, "experiment.log")

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(message)s",
        "%Y-%m-%d %H:%M:%S",
    )

    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.handlers.clear()

    console = logging.StreamHandler()
    console.setFormatter(formatter)

    file = RotatingFileHandler(log_file, maxBytes=5_000_000, backupCount=3)
    file.setFormatter(formatter)

    root.addHandler(console)
    root.addHandler(file)

    logging.info("Logging initialized")


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class Timer:
    def __enter__(self):
        self.start = time.perf_counter()
        return self

    def __exit__(self, *args):
        self.elapsed = time.perf_counter() - self.start


def estimate_energy(seconds: float, device: torch.device) -> float:
    power = 150.0 if device.type == "cuda" else 30.0
    return power * seconds


# =====================================================
# Data
# =====================================================
def get_dataloaders(cfg: Config):
    transform = transforms.ToTensor()

    train_ds = datasets.FashionMNIST(cfg.data_dir, train=True, download=True, transform=transform)
    test_ds = datasets.FashionMNIST(cfg.data_dir, train=False, download=True, transform=transform)

    train_dl = DataLoader(train_ds, cfg.batch_size, shuffle=True, num_workers=cfg.num_workers)
    test_dl = DataLoader(test_ds, cfg.batch_size, shuffle=False, num_workers=cfg.num_workers)
    return train_dl, test_dl


# =====================================================
# Models
# =====================================================
class ConvAutoencoder(nn.Module):
    def __init__(self, latent_dim):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv2d(1, 32, 3, 2, 1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, 2, 1), nn.ReLU()
        )
        self.enc_fc = nn.Linear(64 * 7 * 7, latent_dim)

        self.dec_fc = nn.Linear(latent_dim, 64 * 7 * 7)
        self.dec = nn.Sequential(
            nn.ConvTranspose2d(64, 32, 3, 2, 1, 1), nn.ReLU(),
            nn.ConvTranspose2d(32, 1, 3, 2, 1, 1), nn.Sigmoid()
        )

    def encode(self, x):
        h = self.enc(x).view(x.size(0), -1)
        return self.enc_fc(h)

    def forward(self, x):
        z = self.encode(x)
        h = self.dec_fc(z).view(x.size(0), 64, 7, 7)
        return self.dec(h), z


class LatentClassifier(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d, 128), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(128, 10)
        )

    def forward(self, z):
        return self.net(z)


class CNNClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, 3, 2, 1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, 2, 1), nn.ReLU(),
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        return self.net(x)

class MLPClassifier(nn.Module):
    """
    Baseline MLP classifier without convolution.
    Operates on flattened 28x28 images.
    """
    def __init__(self, hidden_dim: int = 512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28 * 28, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim // 2, 10),
        )

    def forward(self, x):
        return self.net(x)


# =====================================================
# Training / Evaluation
# =====================================================
@torch.no_grad()
def evaluate_classifier(model, dl, device):
    model.eval()
    correct = 0
    total = 0
    for x, y in dl:
        x, y = x.to(device), y.to(device)
        pred = model(x).argmax(1)
        correct += (pred == y).sum().item()
        total += y.size(0)
    return correct / total


@torch.no_grad()
def evaluate_recon_loss(ae, dl, device):
    ae.eval()
    loss, n = 0.0, 0
    for x, _ in dl:
        x = x.to(device)
        loss += F.mse_loss(ae(x)[0], x, reduction="sum").item()
        n += x.size(0)
    return loss / n


def train_autoencoder(ae, train_dl, cfg, device):
    opt = torch.optim.AdamW(ae.parameters(), cfg.ae_lr, weight_decay=cfg.ae_weight_decay)
    ae.to(device)

    for epoch in range(1, cfg.ae_epochs + 1):
        ae.train()
        running = 0.0
        for x, _ in train_dl:
            x = x.to(device)
            loss = F.mse_loss(ae(x)[0], x)
            opt.zero_grad()
            loss.backward()
            opt.step()
            running += loss.item()

        logging.info("[AE][%02d/%02d] train_mse=%.6f",
                     epoch, cfg.ae_epochs, running / len(train_dl))


def train_latent_classifier(ae, train_dl, test_dl, cfg, device):
    for p in ae.parameters():
        p.requires_grad = False

    Ztr, Ytr = [], []
    Zte, Yte = [], []

    ae.eval()
    for x, y in train_dl:
        Ztr.append(ae.encode(x.to(device)).cpu())
        Ytr.append(y)
    for x, y in test_dl:
        Zte.append(ae.encode(x.to(device)).cpu())
        Yte.append(y)

    Ztr, Ytr = torch.cat(Ztr), torch.cat(Ytr)
    Zte, Yte = torch.cat(Zte), torch.cat(Yte)

    clf = LatentClassifier(Ztr.size(1)).to(device)
    opt = torch.optim.AdamW(clf.parameters(), cfg.clf_lr, weight_decay=cfg.clf_weight_decay)

    tr_dl = DataLoader(TensorDataset(Ztr, Ytr), cfg.batch_size, shuffle=True)
    te_dl = DataLoader(TensorDataset(Zte, Yte), cfg.batch_size)

    best = 0.0
    for epoch in range(1, cfg.clf_epochs + 1):
        clf.train()
        for z, y in tr_dl:
            z, y = z.to(device), y.to(device)
            loss = F.cross_entropy(clf(z), y)
            opt.zero_grad()
            loss.backward()
            opt.step()

        acc = evaluate_classifier(clf, te_dl, device)
        best = max(best, acc)
        logging.info("[LATENT-CLF][%02d/%02d] test_acc=%.4f", epoch, cfg.clf_epochs, acc)

    return best

def train_image_classifier(model, train_dl, test_dl, cfg, device):
    model.to(device)
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.clf_lr,
        weight_decay=cfg.clf_weight_decay,
    )

    logging.info(
        "[BASELINE] Training started | epochs=%d | lr=%.1e",
        cfg.clf_epochs,
        cfg.clf_lr,
    )

    best_acc = 0.0
    for epoch in range(1, cfg.clf_epochs + 1):
        model.train()
        epoch_loss = 0.0

        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = F.cross_entropy(logits, y)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

            epoch_loss += loss.item()

        acc = evaluate_classifier(model, test_dl, device)
        best_acc = max(best_acc, acc)

        logging.info(
            "[BASELINE][epoch %02d/%02d] loss=%.4f | test_acc=%.4f",
            epoch,
            cfg.clf_epochs,
            epoch_loss / len(train_dl),
            acc,
        )

    logging.info(
        "[BASELINE] Training finished | best_test_acc=%.4f",
        best_acc,
    )

    return best_acc

def save_recon_grid(ae, dl, device, path, n):
    x, _ = next(iter(dl))
    x = x[:n].to(device)
    grid = torch.cat([x.cpu(), ae(x)[0].cpu()], 0)
    save_image(make_grid(grid, nrow=n), path)


def plot_metric(xs, ys, title, ylabel, path):
    plt.figure()
    plt.plot(xs, ys, marker="o")
    plt.xscale("log", base=2)
    plt.title(title)
    plt.xlabel("Latent dimension")
    plt.ylabel(ylabel)
    plt.grid(True)
    plt.savefig(path)
    plt.close()


# =====================================================
# Main
# =====================================================
def main():
    cfg = Config()
    configure_logging(cfg.out_dir)
    set_seed(cfg.seed)
    device = get_device()

    logging.info("Device: %s", device)
    train_dl, test_dl = get_dataloaders(cfg)

    results = []

    # Baseline 1: convolutional neural network
    baseline = CNNClassifier().to(device)
    logging.info("Training baseline CNN classifier")

    baseline = CNNClassifier().to(device)

    with Timer() as t:
        baseline_acc = train_image_classifier(
            baseline,
            train_dl,
            test_dl,
            cfg,
            device,
        )

    baseline_energy = estimate_energy(t.elapsed, device)

    results.append({
        "model": "baseline",
        "latent_dim": None,
        "accuracy": baseline_acc,
        "recon_loss": None,
        "time_sec": t.elapsed,
        "energy_joules": baseline_energy,
    })


    # Baseline 2: MLP 
    logging.info("Training baseline MLP classifier")

    mlp = MLPClassifier().to(device)

    with Timer() as t:
        mlp_acc = train_image_classifier(
            mlp,
            train_dl,
            test_dl,
            cfg,
            device,
        )

    mlp_energy = estimate_energy(t.elapsed, device)

    logging.info(
        "MLP baseline completed | accuracy=%.4f | time=%.2fs | energy=%.2fJ",
        mlp_acc,
        t.elapsed,
        mlp_energy,
    )

    results.append({
        "model": "mlp_baseline",
        "latent_dim": None,
        "accuracy": mlp_acc,
        "recon_loss": None,
        "time_sec": t.elapsed,
        "energy_joules": mlp_energy,
    })



    # Autoencoder experiments
    for d in cfg.latent_dims:
        logging.info("Latent dim = %d", d)
        ae = ConvAutoencoder(d)

        with Timer() as t_ae:
            train_autoencoder(ae, train_dl, cfg, device)

        recon_loss = evaluate_recon_loss(ae, test_dl, device)

        if cfg.save_recon_grids:
            save_recon_grid(
                ae, test_dl, device,
                os.path.join(cfg.out_dir, f"recon_grid_latent_{d}.png"),
                cfg.recon_grid_n,
            )

        with Timer() as t_clf:
            acc = train_latent_classifier(ae, train_dl, test_dl, cfg, device)

        total_time = t_ae.elapsed + t_clf.elapsed

        results.append({
            "model": "autoencoder",
            "latent_dim": d,
            "accuracy": acc,
            "recon_loss": recon_loss,
            "time_sec": total_time,
            "energy_joules": estimate_energy(total_time, device),
        })

    # Save CSV
    csv_path = os.path.join(cfg.out_dir, "results.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, results[0].keys())
        writer.writeheader()
        writer.writerows(results)

    # Plots
    dims = [r["latent_dim"] for r in results if r["model"] == "autoencoder"]
    accs = [r["accuracy"] for r in results if r["model"] == "autoencoder"]
    recons = [r["recon_loss"] for r in results if r["model"] == "autoencoder"]

    plot_metric(dims, accs,
                "Accuracy vs Latent Dimension",
                "Test accuracy",
                os.path.join(cfg.out_dir, "accuracy_vs_latent.png"))

    plot_metric(dims, recons,
                "Reconstruction loss vs Latent Dimension",
                "Test MSE",
                os.path.join(cfg.out_dir, "recon_loss_vs_latent.png"))

    logging.info("Experiment completed successfully")


if __name__ == "__main__":
    main()
