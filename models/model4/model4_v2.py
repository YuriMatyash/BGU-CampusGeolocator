'''
--- V2 ---
chain of thought:
models struggles to get good generalization, dropout and wd should help.
I'm concerned different models might overfit sooner, different LR should have been implemented earlier...

changes:
- Added dropout to the CNN 
- Added different LR for different networks
- Added weight decay

observations:
slightly better generalization, very little improvement though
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
from PIL import Image
import json

RUN_NAME = "run_2_V2"

# Models
SEG_MODEL = "nvidia/segformer-b0-finetuned-ade-512-512"
CNN_MODEL = "facebook/dinov2-small"         # not really a CNN, dinov2 is a transformer, but i name it CNN for convinience...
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
    "plant": 17
}
NUM_MASKS = len(MASK_CLASSES)

# Paths
ROOT = Path(__file__).resolve().parent.parent.parent
TRAIN_DIR = ROOT / "dataset/train"
TEST_DIR = ROOT / "dataset/test"
MASK_DIR = ROOT / "dataset/masks"
OUTPUT_DIR = ROOT / "results/stn_seg_cnn" / RUN_NAME

# Hyperparameters
WEIGHT_DECAY = 0.1
IMAGE_SIZE = 224
BATCH_SIZE = 16
EPOCHS = 50
LR_REGRESSION= 1e-4
LR_CNN = 1e-4
LR_STN = 1e-5
VAL_FRACTION = 0.2
EVALUATE_TEST = False
SEED = 42
torch.manual_seed(SEED)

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

        image = Image.open(self.folder / name).convert("RGB")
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
    seg_model = AutoModelForSemanticSegmentation.from_pretrained(SEG_MODEL).eval()

    for i, (folder, name) in enumerate(missing):
        image = Image.open(folder / name).convert("RGB")

        inputs = processor(images=image, return_tensors="pt")

        logits = seg_model(**inputs).logits

        logits = F.interpolate(
            logits,
            size=(IMAGE_SIZE, IMAGE_SIZE),
            mode="bilinear",
            align_corners=False
        )

        labels = logits.argmax(dim=1)[0].to(torch.uint8)

        path = mask_path(folder, name)
        path.parent.mkdir(parents=True, exist_ok=True)

        torch.save(labels, path)

        print(f"Segmentation: {i + 1}/{len(missing)}")


# generate masks and create dataloaders
generate_masks()
train_dataset = CampusDataset(TRAIN_DIR, train_df)
val_dataset = CampusDataset(TRAIN_DIR, val_df)
test_dataset = CampusDataset(TEST_DIR, test_df)
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)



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

        grid = F.affine_grid(theta, images.shape, align_corners=False)

        images = F.grid_sample(images, grid, align_corners=False)

        masks = F.grid_sample(masks, grid, align_corners=False)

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

        # Pretrained model feature extractor
        self.dinov2 = AutoModel.from_pretrained(CNN_MODEL)

        self.dinov2.requires_grad_(False)
        self.dinov2.eval()

        # Semantic feature extractor for the masks
        self.semantic_cnn = SemanticCNN()

        # DINOv2 image normalization
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std",torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        # Regression head
        self.regressor = nn.Sequential(
            nn.Linear(384 + 128, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 2)
        )

    def train(self, mode=True):
        super().train(mode)
        self.dinov2.eval()
        return self

    def forward(self, images, masks):
        # apply shared spatial transformations from our STN to both image and mask
        images, masks, theta = self.stn(images, masks)

        # normalize rgb images for DINOv2
        images = (images - self.mean) / self.std

        # pass though frozen cnn
        rgb_features = self.dinov2(pixel_values=images).last_hidden_state[:, 0]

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
criterion = nn.MSELoss()

optimizer = torch.optim.AdamW([
    {"params": model.stn.parameters(), "lr": LR_STN},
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
    "lr_stn": LR_STN,
    "lr_cnn": LR_CNN,
    "lr_regression": LR_REGRESSION,
    "weight_decay": WEIGHT_DECAY,
    "dropout_cnn": 0.2,
    "dropout_regression": 0.2,
    "seed": SEED,
    "val_fraction": VAL_FRACTION,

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
axes[0].set_ylabel("MSE")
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