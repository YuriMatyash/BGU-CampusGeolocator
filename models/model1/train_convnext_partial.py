import csv
import json
from pathlib import Path

import torch
from torch import nn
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
EPOCHS = 50
LAST_STAGE_LR = 1e-4
HEAD_LR = 1e-3
DROPOUT = 0.2
WEIGHT_DECAY = 1e-4
TARGET_SCALE = 100.0  # 1 model output unit = 100 meters
NUM_WORKERS = 2


class GPSDataset(Dataset):
    def __init__(self, names, targets, transform):
        self.names = names
        self.targets = targets
        self.transform = transform

    def __len__(self):
        return len(self.names)

    def __getitem__(self, idx):
        with Image.open(DATASET / self.names[idx]) as image:
            image = ImageOps.exif_transpose(image).convert("RGB")
            image = self.transform(image)
        return image, self.targets[idx]


def main():
    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    RESULTS.mkdir(parents=True, exist_ok=True)

    # Read image filenames and ground-truth longitude (X), latitude (Y).
    with (DATASET / "coordinates.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    names = [row["image_name"] for row in rows]
    coords = torch.tensor([[float(r["X"]), float(r["Y"])] for r in rows],
                          dtype=torch.float64)

    if len(rows) < 2:
        raise ValueError("At least two labeled images are required.")

    # Reproducible random 80% train / 20% test split.
    indices = torch.randperm(len(rows), generator=torch.Generator().manual_seed(SEED))
    n_train = int(TRAIN_RATIO * len(rows))
    train_idx, test_idx = indices[:n_train], indices[n_train:]
    print(f"Train: {len(train_idx)} | Test: {len(test_idx)}")

    # Convert GPS degrees into scaled local meter offsets from the TRAIN mean.
    # Longitude degrees cover fewer meters than latitude degrees.
    origin = coords[train_idx].mean(dim=0)
    meters_per_degree = torch.tensor(
        [111195 * torch.cos(torch.deg2rad(origin[1])), 111195], dtype=torch.float64
    )
    targets = ((coords - origin) * meters_per_degree / TARGET_SCALE).float()

    # Keep the entire scene (no center crop); mild lighting augmentation.
    weights = ConvNeXt_Tiny_Weights.DEFAULT
    preprocess = weights.transforms()
    resize = transforms.Resize((IMAGE_SIZE, IMAGE_SIZE),
                               interpolation=transforms.InterpolationMode.BICUBIC)
    normalize = transforms.Normalize(preprocess.mean, preprocess.std)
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

    # Freeze the entire pretrained backbone, then unfreeze only its last stage.
    model = convnext_tiny(weights=weights)
    model.requires_grad_(False)
    model.features[-1].requires_grad_(True)

    # Replace the final classification layer with a trainable MLP regression head.
    feature_dim = model.classifier[-1].in_features
    model.classifier[-1] = nn.Sequential(
        nn.Linear(feature_dim, 256),
        nn.ReLU(),
        nn.Dropout(DROPOUT),
        nn.Linear(256, 128),
        nn.ReLU(),
        nn.Linear(128, 2),
    )
    model.to(device)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"Trainable parameters: {trainable:,} / {total:,}")

    # Use a smaller learning rate for the pretrained stage than for the new MLP.
    optimizer = torch.optim.AdamW([
        {"params": model.features[-1].parameters(), "lr": LAST_STAGE_LR},
        {"params": model.classifier[-1].parameters(), "lr": HEAD_LR},
    ], weight_decay=WEIGHT_DECAY)
    criterion = nn.SmoothL1Loss()  # Robust to noisy GPS labels

    # Fine-tune the last ConvNeXt stage and train the MLP.
    history = []
    for epoch in range(1, EPOCHS + 1):
        model.train()
        # Disable stochastic depth in frozen stages while keeping the last stage trainable.
        model.features.eval()
        model.features[-1].train()
        total_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * images.size(0)

        epoch_loss = total_loss / len(train_data)
        history.append([epoch, epoch_loss])
        print(f"Epoch {epoch:02d}/{EPOCHS} | Train loss: {epoch_loss:.6f}")

    # Final held-out evaluation: convert predictions back to GPS coordinates.
    model.eval()
    with torch.inference_mode():
        predicted = torch.cat([model(images.to(device)).cpu()
                               for images, _ in test_loader]).double()

    predicted = origin + predicted * TARGET_SCALE / meters_per_degree
    actual = coords[test_idx]
    errors = ((predicted - actual) * meters_per_degree).norm(dim=1)

    metrics = {
        "test_images": len(test_data),
        "mean_error_m": errors.mean().item(),
        "median_error_m": errors.quantile(0.5).item(),
        "rmse_m": errors.square().mean().sqrt().item(),
        "within_5m_percent": 100 * (errors <= 5).double().mean().item(),
        "within_10m_percent": 100 * (errors <= 10).double().mean().item(),
    }
    print("\nFinal test results:")
    for key, value in metrics.items():
        print(f"{key}: {value:.2f}")

    with (RESULTS / "metrics.json").open("w") as f:
        json.dump(metrics, f, indent=4)

    with (RESULTS / "history.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_loss"])
        writer.writerows(history)

    with (RESULTS / "predictions.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image_name", "X", "Y", "pred_X", "pred_Y", "error_m"])
        for name, true_xy, pred_xy, error in zip(test_data.names, actual, predicted, errors):
            writer.writerow([name, *true_xy.tolist(), *pred_xy.tolist(), error.item()])

    torch.save({
        "model_state_dict": model.state_dict(),
        "backbone": "convnext_tiny",
        "head_dims": [feature_dim, 256, 128, 2],
        "dropout": DROPOUT,
        "unfrozen_backbone_stage": "features[-1]",
        "origin": origin,
        "meters_per_degree": meters_per_degree,
        "target_scale": TARGET_SCALE,
        "image_size": IMAGE_SIZE,
        "train_names": train_data.names,
        "test_names": test_data.names,
    }, RESULTS / "model.pt")

    print(f"Results saved to: {RESULTS}")


if __name__ == "__main__":
    main()
