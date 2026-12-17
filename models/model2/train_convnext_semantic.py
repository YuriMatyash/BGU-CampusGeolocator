import csv
import hashlib
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Save plots on headless Linux systems.
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.models import convnext_tiny, ConvNeXt_Tiny_Weights
from PIL import Image, ImageOps

try:
    from pillow_heif import register_heif_opener
    register_heif_opener()
except ImportError:
    pass

# Configuration
MODEL_DIR = Path(__file__).resolve().parent
ROOT = MODEL_DIR.parent.parent
DATASET = ROOT / "dataset"
RESULTS = MODEL_DIR

SEED = 42
TRAIN_RATIO = 0.8
IMAGE_SIZE = 224
BATCH_SIZE = 16
SEG_BATCH_SIZE = 4
EPOCHS = 20
LAST_STAGE_LR = 1e-4
HEAD_LR = 1e-3
DROPOUT = 0.2
WEIGHT_DECAY = 1e-4
TARGET_SCALE = 100.0  # 1 model output unit = 100 meters
NUM_WORKERS = 2

SEGMENTATION_MODEL = "nvidia/segformer-b2-finetuned-ade-512-512"
MASK_CLASSES = [
    "wall", "building", "tree", "grass", "sidewalk",
    "road", "sky", "windowpane", "fence", "other",
]
MASK_COLORS = [
    (155, 120, 105), (180, 165, 150), (30, 100, 50),
    (115, 190, 55), (190, 185, 180), (75, 75, 85),
    (115, 185, 240), (35, 80, 120), (175, 120, 50),
    (35, 35, 35),
]

# A different cache is used if the model, mask classes or resolution changes.
cache_key = hashlib.sha256(
    repr((SEGMENTATION_MODEL, MASK_CLASSES, IMAGE_SIZE)).encode()
).hexdigest()[:8]
MASK_DIR = MODEL_DIR / "masks" / cache_key


def load_image(name):
    with Image.open(DATASET / name) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def mask_path(name):
    # Keep the image extension so photo.jpg and photo.png cannot collide.
    return MASK_DIR / f"{name}.png"


@torch.inference_mode()
def generate_masks(names, device):
    """Segment each missing/updated image once and save a color-indexed PNG."""
    MASK_DIR.mkdir(parents=True, exist_ok=True)
    pending = [
        name for name in names
        if not mask_path(name).is_file()
        or mask_path(name).stat().st_mtime < (DATASET / name).stat().st_mtime
    ]

    print(f"Semantic masks: {len(names) - len(pending)} cached, {len(pending)} to generate")
    if not pending:
        return

    # Import and load SegFormer only if there are images to segment.
    from transformers import AutoImageProcessor, SegformerForSemanticSegmentation

    processor = AutoImageProcessor.from_pretrained(SEGMENTATION_MODEL, use_fast=False)
    segmenter = SegformerForSemanticSegmentation.from_pretrained(SEGMENTATION_MODEL)
    segmenter.to(device).eval().requires_grad_(False)

    # Map ADE20K's classes to our selected classes; everything else becomes "other".
    label_to_id = {label.strip(): int(idx) for idx, label in segmenter.config.id2label.items()}
    lookup = torch.full((segmenter.config.num_labels,), len(MASK_CLASSES) - 1,
                        dtype=torch.long, device=device)
    for channel, label in enumerate(MASK_CLASSES[:-1]):
        lookup[label_to_id[label]] = channel

    palette = [value for color in MASK_COLORS for value in color]
    palette += [0] * (768 - len(palette))

    for start in range(0, len(pending), SEG_BATCH_SIZE):
        batch = pending[start:start + SEG_BATCH_SIZE]
        images = [load_image(name) for name in batch]
        inputs = processor(images=images, return_tensors="pt")
        logits = segmenter(pixel_values=inputs["pixel_values"].to(device)).logits

        # Align the mask to the RGB input resolution before choosing the class.
        logits = F.interpolate(logits, size=(IMAGE_SIZE, IMAGE_SIZE),
                               mode="bilinear", align_corners=False)
        masks = lookup[logits.argmax(dim=1)].to(torch.uint8).cpu()

        for name, mask in zip(batch, masks):
            image = Image.fromarray(mask.numpy())
            image.putpalette(palette)
            destination = mask_path(name)
            temporary = destination.with_suffix(".tmp")
            image.save(temporary, format="PNG")
            temporary.replace(destination)

        print(f"  Masks: {min(start + len(batch), len(pending))}/{len(pending)}", flush=True)


class GPSDataset(Dataset):
    def __init__(self, names, targets, transform):
        self.names = names
        self.targets = targets
        self.transform = transform
        self.mask_to_tensor = transforms.PILToTensor()

    def __len__(self):
        return len(self.names)

    def __getitem__(self, idx):
        name = self.names[idx]
        image = self.transform(load_image(name))

        # Recover per-pixel class indices, not the PNG's display colors.
        with Image.open(mask_path(name)) as mask:
            labels = self.mask_to_tensor(mask).squeeze(0).long()

        # (H, W) -> (number of classes, H, W), one binary mask per class.
        masks = F.one_hot(labels, num_classes=len(MASK_CLASSES))
        masks = masks.permute(2, 0, 1).contiguous().float()
        return image, masks, self.targets[idx]


class SemanticGPSModel(nn.Module):
    def __init__(self, weights=ConvNeXt_Tiny_Weights.DEFAULT):
        super().__init__()

        # RGB branch: same partially fine-tuned ConvNeXt as Model 1.
        self.rgb = convnext_tiny(weights=weights)
        rgb_dim = self.rgb.classifier[-1].in_features
        self.rgb.classifier[-1] = nn.Identity()
        self.rgb.requires_grad_(False)
        self.rgb.features[-1].requires_grad_(True)

        # Semantic branch: learn 128 features from all binary masks together.
        self.semantic = nn.Sequential(
            nn.Conv2d(len(MASK_CLASSES), 32, 3, stride=2, padding=1),
            nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.BatchNorm2d(128), nn.ReLU(),
            nn.AdaptiveAvgPool2d((2, 2)),  # Preserve coarse spatial layout.
            nn.Flatten(),
            nn.Linear(128 * 2 * 2, 128), nn.ReLU(),
        )

        # Fusion: concatenate the 768 RGB and 128 semantic features.
        self.head = nn.Sequential(
            nn.Linear(rgb_dim + 128, 256),
            nn.ReLU(),
            nn.Dropout(DROPOUT),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 2),
        )

    def forward(self, images, masks):
        rgb_features = self.rgb(images)
        semantic_features = self.semantic(masks)
        return self.head(torch.cat([rgb_features, semantic_features], dim=1))


@torch.inference_mode()
def evaluate(model, loader, criterion, device):
    """Compute mean test loss and predictions without updating weights."""
    model.eval()
    total_loss = 0.0
    predictions = []

    for images, masks, labels in loader:
        images, masks, labels = images.to(device), masks.to(device), labels.to(device)
        outputs = model(images, masks)
        total_loss += criterion(outputs, labels).item() * images.size(0)
        predictions.append(outputs.cpu())

    return total_loss / len(loader.dataset), torch.cat(predictions)


def save_history(history, best_epoch):
    """Update the CSV and loss graph after every epoch."""
    with (RESULTS / "history.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_loss", "test_loss"])
        writer.writerows(history)

    epochs, train_losses, test_losses = zip(*history)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(epochs, train_losses, label="Training loss", color="tab:blue", marker="o", markersize=3)
    ax.plot(epochs, test_losses, label="Test loss", color="tab:orange", marker="o", markersize=3)
    if best_epoch is not None:
        ax.scatter(best_epoch, test_losses[best_epoch - 1], color="tab:green",
                   zorder=5, label=f"Best epoch ({best_epoch})")
    ax.set(xlabel="Epoch", ylabel="Smooth L1 loss", title="Training and test loss")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "loss_curve.png", dpi=150)
    plt.close(fig)


def save_checkpoint(model, metadata, epoch, train_loss, test_loss, filename):
    """Save a complete checkpoint; replace the previous file only after success."""
    path = RESULTS / filename
    temporary = path.with_suffix(".tmp")
    torch.save({
        **metadata,
        "model_state_dict": model.state_dict(),
        "epoch": epoch,
        "train_loss": train_loss,
        "test_loss": test_loss,
    }, temporary)
    temporary.replace(path)


def main():
    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    RESULTS.mkdir(parents=True, exist_ok=True)

    # Same data and split procedure as Model 1.
    with (DATASET / "coordinates.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    if len(rows) < 2:
        raise ValueError("At least two labeled images are required.")

    names = [r["image_name"] for r in rows]
    if any(Path(name).name != name for name in names):
        raise ValueError("Expected image filenames in the flat dataset folder.")
    if len(names) != len(set(names)):
        raise ValueError("Duplicate image filenames in coordinates.csv.")

    coords = torch.tensor([[float(r["X"]), float(r["Y"])] for r in rows],
                          dtype=torch.float64)

    indices = torch.randperm(len(rows), generator=torch.Generator().manual_seed(SEED))
    n_train = int(TRAIN_RATIO * len(rows))
    train_idx, test_idx = indices[:n_train], indices[n_train:]
    print(f"Train: {len(train_idx)} | Test: {len(test_idx)}")

    # Convert GPS coordinates to scaled local meter offsets using training labels only.
    origin = coords[train_idx].mean(dim=0)
    meters_per_degree = torch.tensor(
        [111195 * torch.cos(torch.deg2rad(origin[1])), 111195], dtype=torch.float64
    )
    targets = ((coords - origin) * meters_per_degree / TARGET_SCALE).float()

    # This frozen preprocessing does not learn from or use the GPS labels.
    generate_masks(names, torch.device("cpu"))
    if device.type == "cuda":
        torch.cuda.empty_cache()

    weights = ConvNeXt_Tiny_Weights.DEFAULT
    preprocess = weights.transforms()
    resize = transforms.Resize((IMAGE_SIZE, IMAGE_SIZE),
                               interpolation=transforms.InterpolationMode.BICUBIC)
    normalize = transforms.Normalize(preprocess.mean, preprocess.std)
    # Only RGB colors are augmented; mask and image geometry remain aligned.
    train_transform = transforms.Compose([
        resize, transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(), normalize,
    ])
    test_transform = transforms.Compose([resize, transforms.ToTensor(), normalize])

    train_data = GPSDataset([names[i] for i in train_idx], targets[train_idx], train_transform)
    test_data = GPSDataset([names[i] for i in test_idx], targets[test_idx], test_transform)
    loader_args = dict(batch_size=BATCH_SIZE, num_workers=NUM_WORKERS,
                       pin_memory=device.type == "cuda", persistent_workers=NUM_WORKERS > 0)
    train_loader = DataLoader(train_data, shuffle=True, **loader_args)
    test_loader = DataLoader(test_data, shuffle=False, **loader_args)

    model = SemanticGPSModel(weights=weights).to(device)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"Trainable parameters: {trainable:,} / {total:,}")

    optimizer = torch.optim.AdamW([
        {"params": model.rgb.features[-1].parameters(), "lr": LAST_STAGE_LR},
        {"params": model.semantic.parameters(), "lr": HEAD_LR},
        {"params": model.head.parameters(), "lr": HEAD_LR},
    ], weight_decay=WEIGHT_DECAY)
    criterion = nn.SmoothL1Loss()

    # Metadata required for inference and conversion back to GPS coordinates.
    metadata = {
        "architecture": "convnext_tiny_semantic_fusion",
        "segmentation_model": SEGMENTATION_MODEL,
        "mask_classes": MASK_CLASSES,
        "head_dims": [896, 256, 128, 2],
        "dropout": DROPOUT,
        "origin": origin,
        "meters_per_degree": meters_per_degree,
        "target_scale": TARGET_SCALE,
        "image_size": IMAGE_SIZE,
        "train_names": train_data.names,
        "test_names": test_data.names,
    }

    if EPOCHS < 1:
        raise ValueError("EPOCHS must be at least 1.")

    history = []
    best_test_loss = float("inf")
    best_epoch = None
    best_predictions = None

    for epoch in range(1, EPOCHS + 1):
        model.train()
        # Keep frozen ConvNeXt stages in evaluation mode (no stochastic depth).
        model.rgb.eval()
        model.rgb.features[-1].train()

        total_loss = 0.0
        for images, masks, labels in train_loader:
            images, masks, labels = images.to(device), masks.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(images, masks), labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * images.size(0)

        train_loss = total_loss / len(train_data)
        test_loss, predictions = evaluate(model, test_loader, criterion, device)
        if not math.isfinite(train_loss) or not math.isfinite(test_loss):
            raise RuntimeError(f"Non-finite loss at epoch {epoch}: {train_loss}, {test_loss}")

        history.append([epoch, train_loss, test_loss])
        print(f"Epoch {epoch:02d}/{EPOCHS} | Train loss: {train_loss:.6f} | "
              f"Test loss: {test_loss:.6f}", flush=True)

        # Checkpoint immediately when the test loss improves.
        if test_loss < best_test_loss:
            best_test_loss = test_loss
            best_epoch = epoch
            best_predictions = predictions
            save_checkpoint(model, metadata, epoch, train_loss, test_loss, "best_model.pt")
            print(f"  New best model saved (epoch {epoch})", flush=True)

        save_history(history, best_epoch)

    # Preserve the original final-epoch checkpoint as well.
    save_checkpoint(model, metadata, EPOCHS, train_loss, test_loss, "model.pt")

    # Report GPS accuracy for the BEST checkpoint, not necessarily the final epoch.
    predicted = best_predictions.double()
    predicted = origin + predicted * TARGET_SCALE / meters_per_degree
    actual = coords[test_idx]
    errors = ((predicted - actual) * meters_per_degree).norm(dim=1)

    metrics = {
        "best_epoch": best_epoch,
        "best_test_loss": best_test_loss,
        "test_images": len(test_data),
        "mean_error_m": errors.mean().item(),
        "median_error_m": errors.quantile(0.5).item(),
        "rmse_m": errors.square().mean().sqrt().item(),
        "within_5m_percent": 100 * (errors <= 5).double().mean().item(),
        "within_10m_percent": 100 * (errors <= 10).double().mean().item(),
    }
    print(f"\nFinal results for best checkpoint (epoch {best_epoch}):")
    for key, value in metrics.items():
        print(f"{key}: {value:.6f}" if isinstance(value, float) else f"{key}: {value}")

    with (RESULTS / "metrics.json").open("w") as f:
        json.dump(metrics, f, indent=4)

    with (RESULTS / "predictions.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image_name", "X", "Y", "pred_X", "pred_Y", "error_m"])
        for name, true_xy, pred_xy, error in zip(test_data.names, actual, predicted, errors):
            writer.writerow([name, *true_xy.tolist(), *pred_xy.tolist(), error.item()])

    print(f"Results saved to: {RESULTS}")


if __name__ == "__main__":
    main()
