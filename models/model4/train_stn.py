"""
Pretrain the campus geolocator's STN to correct camera roll.

Place this file in models/model4/ and run:
    python models/model4/train_stn.py
"""

from pathlib import Path
import json
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

import pandas as pd
from PIL import Image, ImageOps
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# Paths and hyperparameters
ROOT = Path(__file__).resolve().parents[2]
TRAIN_DIR = ROOT / "dataset/train"
OUTPUT_DIR = ROOT / "results/stn_pretraining"

IMAGE_SIZE = 224
SOURCE_SIZE = 320
BATCH_SIZE = 32
EPOCHS = 200
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
MAX_ROTATION = 45.0
ROTATION_STD = 15.0
ROTATION_DISTRIBUTION = "normal"  # "uniform" or "normal"
EXTRA_ZOOM = 0.15              # random zoom beyond the minimum required
VAL_FRACTION = 0.2
SEED = 42

# Keep corrected images free of black corners, at the cost of a little FOV.
CORRECT_WITH_ZOOM = True

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# Dataset: only RGB is needed for STN pretraining.
class CampusDataset(Dataset):
    def __init__(self, df):
        self.images = []

        transform = transforms.Compose([
            transforms.Resize((SOURCE_SIZE, SOURCE_SIZE)),
            transforms.ToTensor()
        ])

        for name in df["image_name"]:
            with Image.open(TRAIN_DIR / name) as image:
                image = ImageOps.exif_transpose(image).convert("RGB")
                self.images.append(transform(image))

        print(f"Cached {len(self.images)} images in RAM.")

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        return self.images[idx]


# Same STN architecture and parameter names as the geolocator.
class SpatialTransformer(nn.Module):
    def __init__(self):
        super().__init__()

        self.localization = nn.Sequential(
            nn.Conv2d(3, 8, kernel_size=5, stride=2, padding=2),
            nn.ReLU(),
            nn.Conv2d(8, 16, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten()
        )

        self.fc = nn.Sequential(
            nn.Linear(32 * 4 * 4, 64),
            nn.ReLU(),
            nn.Linear(64, 6)
        )

        nn.init.zeros_(self.fc[-1].weight)
        with torch.no_grad():
            self.fc[-1].bias.copy_(torch.tensor([1., 0., 0., 0., 1., 0.]))

    def predict_theta(self, images):
        features = self.localization(images)
        return self.fc(features).reshape(-1, 2, 3)

    def forward(self, images, masks):
        theta = self.predict_theta(images)

        grid = F.affine_grid(theta, images.shape, align_corners=False)
        images = F.grid_sample(images, grid, align_corners=False)
        masks = F.grid_sample(masks, grid, align_corners=False)

        return images, masks, theta


# Apply an affine transformation to a batch of images.
def warp(images, theta):
    shape = (images.size(0), images.size(1), IMAGE_SIZE, IMAGE_SIZE)
    grid = F.affine_grid(theta, shape, align_corners=False)
    return F.grid_sample(images, grid, align_corners=False)


# Generate rotated images and their known correction matrices.
def augment(images, generator):
    batch = images.size(0)

    # Generate random angles/zoom on CPU so validation can be reproducible.
    if ROTATION_DISTRIBUTION == "normal":
        angles = torch.randn(batch, generator=generator) * ROTATION_STD
        angles = angles.clamp(-MAX_ROTATION, MAX_ROTATION)
    else:
        angles = (2 * torch.rand(batch, generator=generator) - 1) * MAX_ROTATION

    angles = torch.deg2rad(angles).to(images.device)
    c, s = angles.cos(), angles.sin()
    extra = torch.rand(batch, generator=generator).to(images.device)
    extra = extra * EXTRA_ZOOM

    # For a square image, this is the minimum zoom that avoids black corners.
    min_zoom = c.abs() + s.abs()
    zoom = min_zoom + extra
    zeros = torch.zeros_like(c)

    # affine_grid maps output coordinates back to input coordinates.
    theta_aug = torch.stack([
        c / zoom, -s / zoom, zeros,
        s / zoom,  c / zoom, zeros
    ], dim=1).reshape(-1, 2, 3)

    rotated = warp(images, theta_aug)

    # The inverse rotation straightens the image.
    # We cannot recover the information removed by the original crop.
    correction_zoom = min_zoom if CORRECT_WITH_ZOOM else torch.ones_like(c)
    target_theta = torch.stack([
         c / correction_zoom, s / correction_zoom, zeros,
        -s / correction_zoom, c / correction_zoom, zeros
    ], dim=1).reshape(-1, 2, 3)

    return rotated, target_theta


def rotation_error(predicted, target):
    # Extract the approximate rotation angle from each affine matrix.
    pred_angle = torch.atan2(predicted[:, 1, 0], predicted[:, 0, 0])
    true_angle = torch.atan2(target[:, 1, 0], target[:, 0, 0])
    diff = pred_angle - true_angle
    diff = torch.atan2(diff.sin(), diff.cos())
    return torch.rad2deg(diff).abs().mean()


def run_epoch(stn, loader, generator, optimizer=None):
    training = optimizer is not None
    stn.train(training)

    total_loss = 0.0
    total_error = 0.0
    count = 0

    with torch.set_grad_enabled(training):
        for images in loader:
            images = images.to(DEVICE)
            rotated, target_theta = augment(images, generator)

            predicted_theta = stn.predict_theta(rotated)
            loss = F.mse_loss(predicted_theta, target_theta)

            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

            batch = images.size(0)
            total_loss += loss.item() * batch
            total_error += rotation_error(predicted_theta.detach(), target_theta).item() * batch
            count += batch

    return total_loss / count, total_error / count


@torch.no_grad()
def save_preview(stn, images, epoch):
    stn.eval()
    generator = torch.Generator().manual_seed(SEED + 2)

    rotated, target_theta = augment(images, generator)
    predicted_theta = stn.predict_theta(rotated)

    original = F.interpolate(images, size=(IMAGE_SIZE, IMAGE_SIZE),
                             mode="bilinear", align_corners=False)
    ideal = warp(rotated, target_theta)
    corrected = warp(rotated, predicted_theta)

    columns = [original, rotated, ideal, corrected]
    titles = ["Original", "Random rotation + crop",
              "Ideal correction", "STN correction"]

    fig, axes = plt.subplots(images.size(0), 4, squeeze=False,
                             figsize=(12, 3 * images.size(0)))
    for row in range(images.size(0)):
        for col in range(4):
            axes[row, col].imshow(columns[col][row].cpu().permute(1, 2, 0))
            axes[row, col].axis("off")
            if row == 0:
                axes[row, col].set_title(titles[col])

    fig.suptitle(f"Epoch {epoch}")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "previews" / f"epoch_{epoch:03d}.png", dpi=120)
    plt.close(fig)


def main():
    torch.manual_seed(SEED)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "previews").mkdir(exist_ok=True)

    # Match the geolocator's existing split. Never use dataset/test.
    train_df = pd.read_csv(TRAIN_DIR / "coordinates.csv")
    train_df.columns = train_df.columns.str.lower()
    train_df = train_df.reset_index(drop=True)

    val_df = train_df.sample(frac=VAL_FRACTION, random_state=SEED).copy()
    train_df = train_df.drop(val_df.index).reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)

    if len(train_df) == 0 or len(val_df) == 0:
        raise ValueError("The training and validation splits must both contain images.")

    train_dataset = CampusDataset(train_df)
    val_dataset = CampusDataset(val_df)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=torch.Generator().manual_seed(SEED)
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    print(f"Device: {DEVICE}")
    print(f"Training images: {len(train_dataset)}")
    print(f"Validation images: {len(val_dataset)}")

    stn = SpatialTransformer().to(DEVICE)
    optimizer = torch.optim.AdamW(stn.parameters(), lr=LEARNING_RATE,
                                  weight_decay=WEIGHT_DECAY)

    train_generator = torch.Generator().manual_seed(SEED + 1)
    # Use the same four validation images and angles for every preview.
    preview_indices = val_df.sample(n=min(4, len(val_df)), random_state=SEED).index
    preview_images = torch.stack([val_dataset[i] for i in preview_indices]).to(DEVICE)

    best_loss = float("inf")
    best_epoch = 0
    history = []

    # Record what the initial identity STN can do before training.
    val_loss, val_error = run_epoch(
        stn, val_loader, torch.Generator().manual_seed(SEED + 3)
    )
    print(f"Identity baseline | Val Loss: {val_loss:.6f} | Val Angle MAE: {val_error:.2f} deg")
    save_preview(stn, preview_images, 0)

    for epoch in range(1, EPOCHS + 1):
        train_loss, train_error = run_epoch(stn, train_loader, train_generator, optimizer)

        # Reset the validation RNG so each epoch uses the same rotations.
        val_generator = torch.Generator().manual_seed(SEED + 3)
        val_loss, val_error = run_epoch(stn, val_loader, val_generator)

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "train_angle_mae": train_error,
            "val_angle_mae": val_error
        })

        if val_loss < best_loss:
            best_loss = val_loss
            best_epoch = epoch
            torch.save(stn.state_dict(), OUTPUT_DIR / "pretrained_stn.pt")

        print(f"Epoch {epoch}/{EPOCHS} | "
              f"Train Loss: {train_loss:.6f} | Val Loss: {val_loss:.6f} | "
              f"Train Angle MAE: {train_error:.2f} deg | Val Angle MAE: {val_error:.2f} deg",
              flush=True)

        save_preview(stn, preview_images, epoch)
        pd.DataFrame(history).to_csv(OUTPUT_DIR / "history.csv", index=False)

    history = pd.DataFrame(history)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, train_col, val_col, title in [
        (axes[0], "train_loss", "val_loss", "Affine matrix MSE"),
        (axes[1], "train_angle_mae", "val_angle_mae", "Rotation MAE (degrees)")
    ]:
        ax.plot(history["epoch"], history[train_col], label="Train")
        ax.plot(history["epoch"], history[val_col], label="Validation")
        ax.axvline(best_epoch, color="gray", linestyle="--", label="Best epoch")
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "training_curves.png", dpi=150)
    plt.close(fig)

    summary = {
        "best_epoch": best_epoch,
        "best_val_loss": best_loss,
        "best_val_angle_mae": float(history.loc[history["epoch"] == best_epoch,
                                               "val_angle_mae"].iloc[0]),
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "batch_size": BATCH_SIZE,
        "rotation_distribution": ROTATION_DISTRIBUTION,
        "rotation_std": ROTATION_STD,
        "max_rotation_degrees": MAX_ROTATION,
        "epochs": EPOCHS,
        "extra_zoom": EXTRA_ZOOM,
        "correct_with_zoom": CORRECT_WITH_ZOOM,
        "seed": SEED,
        "val_fraction": VAL_FRACTION
    }
    (OUTPUT_DIR / "summary.json").write_text(json.dumps(summary, indent=4))
    print(f"Best epoch: {best_epoch}")
    print(f"Weights saved to: {OUTPUT_DIR / 'pretrained_stn.pt'}")


if __name__ == "__main__":
    main()
