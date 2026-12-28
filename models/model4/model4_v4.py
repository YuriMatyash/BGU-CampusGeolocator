'''
--- V2 -----------------------------------------------------------------------
chain of thought:
models struggles to get good generalization, dropout and wd should help.
I'm concerned different models might overfit sooner, different LR should have been implemented earlier...

changes:
- Added dropout to the CNN 
- Added different LR for different networks
- Added weight decay

observations:
slightly better generalization, very little improvement though
------------------------------------------------------------------------------



--- V3 -----------------------------------------------------------------------
chain of thought:
slightly better generalization which isn't the improvement i had hoped for.
checked the segmentation masks, they were decent but not great...
could use better models for the feature extraction and segmentation, no harm in that.
after this i should start improving our own architecture.

changes:
- Changed feature extraction from dinov2-small to dinov2-base
- Changed segmentation from SegFormer-B0 to SegFormer-B5
- Moved segmentation model inference to GPU
- Changed from 50 epochs to 100 epochs
- Changed the image processor in the feature extractor model(Dino) to recieve the normalization statistics from the model itself instead of hard coding them(should have done it earlier)
- Using a pre-trained STN(training done in a seperate python file)
- Saving one random image per epoch from the STN
- Fixed image loading issues(they were being loaded sideways)
- Added augmentations

observations:
significant improvement, val error went down to roughly 18m instead of 22m
200 epochs might have been too little, seems like it was still learning(slowly)
masking isn't perfect, but it got much better.
images are now being loaded correctly.
STN fixes rotation augmentations very nicely!
------------------------------------------------------------------------------



--- V4 -----------------------------------------------------------------------
chain of thought:
Our coordinate normalization statistics are quite different between axes this meants MSE might not be the best option
I'll look into a different loss function.
seems like 

changes:
- changed MSE to smooth geographical distance(LLM suggestion)
- Added more masks, mainly added person(hopefully it learns to ignore it...)
- changes 100 epochs to 250 epochs
- changed 16 batch size to 32
- Added statistics
- Added parallel data loading(hopefully to reduce training time)


observations:
huge improvement, we're down to 4-5m val error from 18m
It seems like the model was still learning VERY VERY VERY slowly and 250epochs was maybe still too early to stop, best epoch was 249.
------------------------------------------------------------------------------
'''

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

from transformers import AutoImageProcessor
from transformers import AutoModelForSemanticSegmentation
from transformers import AutoModel

import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image, ImageOps
import json
import math


RUN_NAME = "run_4_V4"

# Models
#SEG_MODEL = "nvidia/segformer-b0-finetuned-ade-512-512"
SEG_MODEL = "nvidia/segformer-b5-finetuned-ade-640-640"
# CNN_MODEL = "facebook/dinov2-small"         # not really using a CNN anymore, it's a transformer, but kept the naming
# CNN_MODEL = "facebook/dinov3-vitb16-pretrain-lvd1689m"
CNN_MODEL = "facebook/dinov2-base"
MASK_CLASSES = {
    "wall": 0,
    "building": 1,
    "sky": 2,
    "tree": 4,
    "road": 6,
    "window": 8,
    "grass": 9,
    "sidewalk": 11,
    "door": 14,
    "plant": 17,
    "floor": 3,
    "ceiling": 5,
    "person": 12,
    "earth": 13,
    "car": 20,
    "fence": 32,
    "railing": 38,
    "column": 42,
    "signboard": 43,
    "path": 52,
    "stairs": 53,
    "stairway": 59,
    "bench": 69,
    "streetlight": 87,
    "pole": 93,
    "bicycle": 127
}
NUM_MASKS = len(MASK_CLASSES)

# Paths
ROOT = Path(__file__).resolve().parent.parent.parent
TRAIN_DIR = ROOT / "dataset/train"
TEST_DIR = ROOT / "dataset/test"
MASK_DIR = ROOT / "dataset/masks"
OUTPUT_DIR = ROOT / "results/stn_seg_cnn" / RUN_NAME
STN_WEIGHTS = ROOT / "results/stn_pretraining/pretrained_stn.pt"


# Hyperparameters
WEIGHT_DECAY = 0.1
IMAGE_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 250
LR_REGRESSION= 1e-4
LR_CNN = 1e-4
VAL_FRACTION = 0.2
EVALUATE_TEST = False
MAX_ROTATION = 15.0
ROTATION_PROB = 0.5
BRIGHTNESS = 0.2
CONTRAST = 0.2
LOSS_SMOOTHING_M = 1.0
SEED = 42
torch.manual_seed(SEED)
NUM_WORKERS = 12

# device
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {DEVICE}")

# create directories if they don't exist
if not TRAIN_DIR.exists():
    raise FileNotFoundError(f"No training directory found: {TRAIN_DIR}")
if not TEST_DIR.exists():
    raise FileNotFoundError(f"No testing directory found: {TEST_DIR}")
MASK_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# convert each image to tensor and resize it to 3 x IMAGE_SIZE x IMAGE_SIZE
image_transform = transforms.Compose([transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)), transforms.ToTensor()])


# Utility functions #########
#############################

# training data augmentations
@torch.no_grad()
def augment(images, masks):
    batch = images.size(0)
    device = images.device

    # Random rotation
    angles = (2 * torch.rand(batch, device=device) - 1)
    angles *= math.radians(MAX_ROTATION)

    # Only rotate some images
    angles *= torch.rand(batch, device=device) < ROTATION_PROB

    c, s = angles.cos(), angles.sin()

    # Minimum zoom required to eliminate black corners
    zoom = c.abs() + s.abs()

    zeros = torch.zeros_like(c)

    theta = torch.stack([
        c / zoom, -s / zoom, zeros,
        s / zoom,  c / zoom, zeros
    ], dim=1).reshape(-1, 2, 3)

    grid = F.affine_grid(theta, images.shape, align_corners=False)

    # Identical spatial transformation for images and masks
    images = F.grid_sample(
        images, grid, padding_mode="border", align_corners=False
    )

    masks = F.grid_sample(
        masks, grid, padding_mode="border",
        mode="nearest", align_corners=False
    )

    # Random brightness and contrast (RGB only)
    brightness = 1 + (2 * torch.rand(
        batch, 1, 1, 1, device=device
    ) - 1) * BRIGHTNESS

    contrast = 1 + (2 * torch.rand(
        batch, 1, 1, 1, device=device
    ) - 1) * CONTRAST

    mean = images.mean(dim=(2, 3), keepdim=True)

    images = (images - mean) * contrast + mean
    images = (images * brightness).clamp(0, 1)

    return images, masks

# Uniform way to load images
def load_rgb(path):
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")

# statistics for test
@torch.no_grad()
def distance_statistics(loader):
    model.eval()
    errors = []

    for images, masks, coords in loader:
        images = images.to(DEVICE)
        masks = masks.to(DEVICE)
        coords = coords.to(DEVICE)

        predictions, _ = model(images, masks)
        errors.append(geographical_error(predictions, coords).cpu())

    errors = torch.cat(errors)

    return {
        "mean": errors.mean().item(),
        "std": errors.std(unbiased=False).item(),
        "median": errors.quantile(0.5).item(),
        "max": errors.max().item(),
        "p90": errors.quantile(0.9).item()
    }

# dataset handling #################
####################################
def load_split(folder) -> pd.DataFrame:
    csv_path = folder / "coordinates.csv"

    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.lower()

    return df.reset_index(drop=True)

# dataset class to handle the dataset, returns image, masks, and coordinates
class CampusDataset(Dataset):
    def __init__(self, folder, df):
        self.folder = folder
        self.df = df.reset_index(drop=True)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        name = row["image_name"]

        image = load_rgb(self.folder / name)
        image = image_transform(image)

        masks = load_masks(self.folder, name)

        coords = torch.tensor(
            [row["x"], row["y"]],
            dtype=torch.float32
        )

        return image, masks, coords

test_df = load_split(TEST_DIR)
train_df = load_split(TRAIN_DIR)

val_df = train_df.sample(frac=VAL_FRACTION, random_state=SEED).copy()

train_df = train_df.drop(val_df.index).reset_index(drop=True)
val_df = val_df.reset_index(drop=True)

print(f"number of training images: {len(train_df)}")
print(f"number of testing images: {len(test_df)}")
print(f"number of validation images: {len(val_df)}")


# z score normalization ###############
#######################################
coord_mean = train_df[["x", "y"]].mean()
coord_std = train_df[["x", "y"]].std(ddof=0).replace(0, 1)

for df in [train_df, val_df, test_df]:
    df[["x", "y"]] = (df[["x", "y"]] - coord_mean) / coord_std


# generate masks ###################
####################################
def mask_path(folder, image_name) -> Path:
    return MASK_DIR / f"segformer_b0_{IMAGE_SIZE}" / folder.name / f"{image_name}.pt"

# converts the seg maps to sperate masks for each class and returns a tensor of shape (num_classes, IMAGE_SIZE, IMAGE_SIZE)
def load_masks(folder, name) -> torch.Tensor:
    labels = torch.load(mask_path(folder, name), weights_only=True)

    masks = torch.stack([
        labels == class_id
        for class_id in MASK_CLASSES.values()
    ])

    return masks.float()

# generate the segmentation maps for all images in the dataset and cache them to disk
@torch.inference_mode()
def generate_masks() -> None:
    missing = []

    for folder, df in [(TRAIN_DIR, train_df),(TRAIN_DIR, val_df),(TEST_DIR, test_df)]:
        for name in df["image_name"]:
            if not mask_path(folder, name).exists():
                missing.append((folder, name))

    if not missing:
        print("All segmentation maps are cached.")
        return

    processor = AutoImageProcessor.from_pretrained(SEG_MODEL)
    seg_model = AutoModelForSemanticSegmentation.from_pretrained(SEG_MODEL).to(DEVICE).eval()

    for i, (folder, name) in enumerate(missing):
        image = load_rgb(folder / name)

        inputs = processor(images=image, return_tensors="pt").to(DEVICE)

        logits = seg_model(**inputs).logits

        logits = F.interpolate(
            logits,
            size=(IMAGE_SIZE, IMAGE_SIZE),
            mode="bilinear",
            align_corners=False
        )

        labels = logits.argmax(dim=1)[0].to(torch.uint8).cpu()

        path = mask_path(folder, name)
        path.parent.mkdir(parents=True, exist_ok=True)

        torch.save(labels, path)

        print(f"Segmentation: {i + 1}/{len(missing)}")


# generate masks and create dataloaders
generate_masks()
train_dataset = CampusDataset(TRAIN_DIR, train_df)
val_dataset = CampusDataset(TRAIN_DIR, val_df)
test_dataset = CampusDataset(TEST_DIR, test_df)
train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=NUM_WORKERS,
    persistent_workers=True,
    pin_memory=True,
    prefetch_factor=1
)
val_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    persistent_workers=True,
    pin_memory=True,
    prefetch_factor=1
)
test_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    persistent_workers=True,
    pin_memory=True,
    prefetch_factor=1
)



##############################
# STN model ##################
##############################
'''
uses localization, affine transform, grid generator.
rgb image (3,224,224)
conv layers (3,8,16,32)
pooling (32,4,4)
flatten, relu, linear (512, 64, 6)
affine matrix (2,3)
grid generator -> rgb sampler (3,224,224), mask sampler (NUM_MASKS,224,224)
'''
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

    def forward(self, images, masks):
        features = self.localization(images)

        theta = self.fc(features).reshape(-1, 2, 3)
        scale = theta.abs().sum(dim=2).amax(dim=1)
        theta = theta / scale.clamp_min(1).view(-1, 1, 1)

        grid = F.affine_grid(theta, images.shape, align_corners=False)

        images = F.grid_sample(images, grid, padding_mode="border", align_corners=False)

        masks = F.grid_sample(masks, grid, padding_mode="border", align_corners=False)

        return images, masks, theta


###############################################################
# STN, pretrained DINOv2, CNN and regression head into one NN #
###############################################################

# custom cnn for our masks
class SemanticCNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Conv2d(NUM_MASKS, 16, kernel_size=5, stride=2, padding=2),
            nn.ReLU(),
            nn.Dropout2d(0.2),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Dropout2d(0.2),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Dropout2d(0.2),
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
            nn.Linear(64 * 4 * 4, 128),
            nn.ReLU()
        )

    def forward(self, masks):
        return self.network(masks)

class CampusGeolocator(nn.Module):
    def __init__(self):
        super().__init__()

        self.stn = SpatialTransformer()

        self.stn.load_state_dict(
            torch.load(STN_WEIGHTS, map_location="cpu", weights_only=True)
        )

        self.stn.requires_grad_(False)
        self.stn.eval()

        # Pretrained model feature extractor
        self.backbone = AutoModel.from_pretrained(CNN_MODEL)

        self.backbone.requires_grad_(False)
        self.backbone.eval()

        # Semantic feature extractor for the masks
        self.semantic_cnn = SemanticCNN()

        # backbone image normalization
        processor = AutoImageProcessor.from_pretrained(CNN_MODEL)
        self.register_buffer("mean", torch.tensor(processor.image_mean).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(processor.image_std).view(1, 3, 1, 1))

        # Regression head
        self.regressor = nn.Sequential(
            # nn.Linear(384 + 128, 128),        # used for dinov2-mini
            nn.Linear(self.backbone.config.hidden_size + 128, 128),       # used for dinov3-base
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 2)
        )

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        self.stn.eval()
        return self

    def forward(self, images, masks):
        # apply shared spatial transformations from our STN to both image and mask
        images, masks, theta = self.stn(images, masks)

        # normalize rgb images
        images = (images - self.mean) / self.std

        # pass though frozen cnn
        rgb_features = self.backbone(pixel_values=images).last_hidden_state[:, 0]

        # pass through our cnn 
        semantic_features = self.semantic_cnn(masks)

        # combine features from both nns
        features = torch.cat([rgb_features, semantic_features], dim=1)

        # predict from combined features
        coords = self.regressor(features)

        return coords, theta

model = CampusGeolocator().to(DEVICE)


###########################
# training and evaluation #
###########################
# criterion = nn.MSELoss()

meters_per_degree = 6371000 * math.pi / 180
coord_scale_m = torch.tensor([coord_std["x"] * meters_per_degree * math.cos(math.radians(coord_mean["y"])), coord_std["y"] * meters_per_degree], dtype=torch.float32, device=DEVICE)
def criterion(predictions, targets):
    errors_m = (predictions - targets) * coord_scale_m

    distances = torch.sqrt(
        errors_m.square().sum(dim=1) + LOSS_SMOOTHING_M ** 2
    ) - LOSS_SMOOTHING_M

    return distances.mean()


optimizer = torch.optim.AdamW([
    {"params": model.semantic_cnn.parameters(), "lr": LR_CNN},
    {"params": model.regressor.parameters(), "lr": LR_REGRESSION}
], weight_decay=WEIGHT_DECAY)

# returns the error in meters
# MSE doesn't make sense for us, we want to see the error in meters
coord_mean_tensor = torch.tensor(coord_mean.to_numpy(), dtype=torch.float64, device=DEVICE)
coord_std_tensor = torch.tensor(coord_std.to_numpy(), dtype=torch.float64, device=DEVICE)
@torch.no_grad()
def geographical_error(predictions, targets) -> torch.Tensor:
    # reverse the normalization
    predictions = predictions.double() * coord_std_tensor + coord_mean_tensor
    targets = targets.double() * coord_std_tensor + coord_mean_tensor

    # convert to radians
    lon1, lat1 = torch.deg2rad(predictions).unbind(dim=1)
    lon2, lat2 = torch.deg2rad(targets).unbind(dim=1)

    dlon = lon2 - lon1
    dlat = lat2 - lat1

    # use haversine formula to get the distance in meters
    a = (
        torch.sin(dlat / 2) ** 2
        + torch.cos(lat1) * torch.cos(lat2)
        * torch.sin(dlon / 2) ** 2
    )

    return 2 * 6371000 * torch.asin(torch.sqrt(a.clamp(0, 1)))

def run_epoch(loader, training) -> tuple[float, float]:
    model.train(training)

    total_loss = 0.0
    total_error = 0.0
    total_samples = 0

    for images, masks, coords in loader:
        images = images.to(DEVICE)
        masks = masks.to(DEVICE)
        coords = coords.to(DEVICE)

        if training:
            optimizer.zero_grad()
            images, masks = augment(images, masks)

        with torch.set_grad_enabled(training):
            predictions, theta = model(images, masks)

            loss = criterion(predictions, coords)

            if training:
                loss.backward()
                optimizer.step()

        batch_size = images.size(0)

        total_loss += loss.item() * batch_size
        total_error += geographical_error(predictions, coords).sum().item()
        total_samples += batch_size

    return (total_loss / total_samples, total_error / total_samples)

# main training loop
history = []

best_val_error = float("inf")
best_epoch = 0
checkpoint_path = OUTPUT_DIR / "best_model.pt"

# training loop
for epoch in range(EPOCHS):
    train_loss, train_error = run_epoch(train_loader, training=True)

    val_loss, val_error = run_epoch(val_loader, training=False)

    history.append({
        "epoch": epoch + 1,
        "train_loss": train_loss,
        "train_error_m": train_error,
        "val_loss": val_loss,
        "val_error_m": val_error
    })

    # save the best performing model
    if val_error < best_val_error:
        best_val_error = val_error
        best_epoch = epoch + 1

        torch.save(model.state_dict(), checkpoint_path)

    print(
        f"Epoch {epoch + 1}/{EPOCHS} | "
        f"Train Loss: {train_loss:.6f} | "
        f"Val Loss: {val_loss:.6f} | "
        f"Train Error: {train_error:.2f} m | "
        f"Val Error: {val_error:.2f} m"
    )

model.load_state_dict(torch.load(checkpoint_path, map_location=DEVICE, weights_only=True))

val_stats = distance_statistics(val_loader)
print("\nValidation statistics:")
for metric, value in val_stats.items():
    print(f"{metric}: {value:.2f} m")

if EVALUATE_TEST:
    test_loss, test_error = run_epoch(test_loader, training=False)
    
    print(f"Test loss: {test_loss:.6f}")
    print(f"Test error: {test_error:.2f} m")

print(f"\nBest epoch: {best_epoch}")
print(f"Best validation error: {best_val_error:.2f} m")

pd.DataFrame(history).to_csv(OUTPUT_DIR / "history.csv", index=False)


##################
# Visual results #
##################
summary = {
    "model": CNN_MODEL,
    "segmentation_model": SEG_MODEL,
    "mask_classes": MASK_CLASSES,
    "image_size": IMAGE_SIZE,
    "batch_size": BATCH_SIZE,
    "epochs": EPOCHS,
    "lr_cnn": LR_CNN,
    "lr_regression": LR_REGRESSION,
    "weight_decay": WEIGHT_DECAY,
    "stn_pretrained": True,
    "stn_frozen": True,
    "stn_weights": str(STN_WEIGHTS.relative_to(ROOT)),
    "dropout_cnn": 0.2,
    "dropout_regression": 0.2,
    "seed": SEED,
    "val_fraction": VAL_FRACTION,
    "max_rotation": MAX_ROTATION,
    "rotation_prob": ROTATION_PROB,
    "brightness": BRIGHTNESS,
    "contrast": CONTRAST,
    "loss_function": "smooth_geographical_distance",
    "loss_smoothing_m": LOSS_SMOOTHING_M,
    "validation_statistics_m": val_stats,

    "train_size": len(train_dataset),
    "val_size": len(val_dataset),
    "test_size": len(test_dataset),

    "best_epoch": best_epoch,
    "best_val_error_m": best_val_error,

    "coord_mean": coord_mean.to_dict(),
    "coord_std": coord_std.to_dict()
}

if EVALUATE_TEST:
    summary["test_loss"] = test_loss
    summary["test_error_m"] = test_error
    summary["test_statistics_m"] = distance_statistics(test_loader)

with open(OUTPUT_DIR / "summary.json", "w") as f:
    json.dump(summary, f, indent=4)

splits = pd.concat([
    train_df[["image_name"]].assign(split="train"),
    val_df[["image_name"]].assign(split="validation"),
    test_df[["image_name"]].assign(split="test")
])

splits.to_csv(OUTPUT_DIR / "splits.csv", index=False)

history_df = pd.DataFrame(history)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# MSE loss
axes[0].plot(history_df["epoch"], history_df["train_loss"], label="Train")
axes[0].plot(history_df["epoch"], history_df["val_loss"], label="Validation")
axes[0].axvline(best_epoch, color="gray", linestyle="--", label="Best epoch")
axes[0].set_title("Loss")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Smoothed geographical loss")
axes[0].legend()
axes[0].grid(alpha=0.3)

# Geographical error
axes[1].plot(history_df["epoch"], history_df["train_error_m"], label="Train")
axes[1].plot(history_df["epoch"], history_df["val_error_m"], label="Validation")
axes[1].axvline(best_epoch, color="gray", linestyle="--", label="Best epoch")
axes[1].set_title("Geographical Error")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Mean error (meters)")
axes[1].legend()
axes[1].grid(alpha=0.3)

fig.tight_layout()
fig.savefig(OUTPUT_DIR / "training_curves.png", dpi=150)

plt.close(fig)