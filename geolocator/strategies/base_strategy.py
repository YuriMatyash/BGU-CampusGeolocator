"""Baseline direct-regression geolocation strategy using a timm backbone."""
import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms
import timm

from geolocator.strategies import Strategy, register_strategy
from geolocator.strategies.utils import (
    amp_autocast,
    make_grad_scaler,
    random_split_df,
    spatial_group_split,
)  



class CampusGeoModel(nn.Module):
    def __init__(self, backbone_name="resnet34", pretrained=True):
        super().__init__()
        # Load any backbone from timm without its classification head
        self.backbone = timm.create_model(backbone_name, pretrained=pretrained, num_classes=0)
        in_features = self.backbone.num_features
        
        self.head = nn.Sequential(
            nn.Linear(in_features, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, 2)
        )

    def forward(self, x):
        features = self.backbone(x)
        return self.head(features)


@register_strategy("BaseStrategy")
class BaseStrategy(Strategy):
    """Direct regression baseline on standardized (latitude, longitude) targets."""

    def __init__(
        self,
        backbone_name: str = "resnet34",
        pretrained: bool = True,
        image_size: int = 224,
        lr: float = 1e-4,
        weight_decay: float = 1e-4,
        val_ratio: float = 0.15,
        val_seed: int = 42,
        split_mode: str = "spatial",
        split_cell_m: float = 5.0,
        val_per_cell: int = 5,
        use_amp: bool = True,
        **kwargs,
    ):
        self.backbone_name = backbone_name
        self.pretrained = bool(pretrained)
        self.image_size = int(image_size)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.val_ratio = float(val_ratio)
        self.val_seed = int(val_seed)
        self.split_mode = str(split_mode)
        self.split_cell_m = float(split_cell_m)
        self.val_per_cell = int(val_per_cell)
        self.use_amp = bool(use_amp)
        self.kwargs = kwargs

        # Initialized later in fit_metadata() and configure()
        self.coord_mean = None
        self.coord_std = None
        self.model = None
        self.criterion = None
        self.optimizer = None
        self.scaler = None

    def split_train_val(self, train_df):
        if self.split_mode == "random":
            return random_split_df(train_df, val_ratio=self.val_ratio, seed=self.val_seed)
        return spatial_group_split(
            train_df,
            val_ratio=self.val_ratio,
            seed=self.val_seed,
            cell_size_m=self.split_cell_m,
            val_per_cell=self.val_per_cell,
        )

    def fit_metadata(self, train_df):
        coords = train_df[["latitude", "longitude"]].to_numpy(dtype=np.float64)
        self.coord_mean = coords.mean(axis=0)
        self.coord_std = np.maximum(coords.std(axis=0), 1e-8)

    def build_transform(self, train: bool):
        imagenet_mean = (0.485, 0.456, 0.406)
        imagenet_std = (0.229, 0.224, 0.225)

        if train:
            resize_dim = int(round(self.image_size * 1.1))
            return transforms.Compose([
                transforms.Resize((resize_dim, resize_dim)),
                transforms.RandomCrop((self.image_size, self.image_size)),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
                transforms.ToTensor(),
                transforms.Normalize(mean=imagenet_mean, std=imagenet_std),
            ])

        return transforms.Compose([
            transforms.Resize((self.image_size, self.image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=imagenet_mean, std=imagenet_std),
        ])

    def configure(self, device):
        self.model = CampusGeoModel(
            backbone_name=self.backbone_name,
            pretrained=self.pretrained,
        ).to(device)
        self.criterion = nn.SmoothL1Loss()
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.lr,
            weight_decay=self.weight_decay,
        )
        self.scaler = make_grad_scaler(enabled=self.use_amp and device.type == "cuda")

    def train_step(self, images, gps_targets, device) -> dict:
        self.model.train()
        images = images.to(device, non_blocking=True)

        mean = torch.as_tensor(self.coord_mean, dtype=torch.float64)
        std = torch.as_tensor(self.coord_std, dtype=torch.float64)
        norm_targets = ((gps_targets.to(device="cpu", dtype=torch.float64) - mean) / std).to(
            device=device, dtype=torch.float32
        )

        self.optimizer.zero_grad(set_to_none=True)
        amp_on = self.use_amp and device.type == "cuda"
        with amp_autocast(device, enabled=amp_on):
            norm_preds = self.model(images)
            loss = self.criterion(norm_preds, norm_targets)

        if self.scaler is not None and amp_on:
            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            loss.backward()
            self.optimizer.step()

        return {"loss": float(loss.item())}

    def predict_batch(self, images, device) -> np.ndarray:
        self.model.eval()
        images = images.to(device, non_blocking=True)
        amp_on = self.use_amp and device.type == "cuda"
        with torch.no_grad(), amp_autocast(device, enabled=amp_on):
            norm_preds = self.model(images).float().cpu().numpy().astype(np.float64)

        gps_preds = norm_preds * self.coord_std + self.coord_mean
        return gps_preds.astype(np.float32)

    def state_dict(self) -> dict:
        return {
            "backbone_name": self.backbone_name,
            "image_size": self.image_size,
            "split_mode": self.split_mode,
            "split_cell_m": self.split_cell_m,
            "val_per_cell": self.val_per_cell,
            "coord_mean": self.coord_mean.tolist() if self.coord_mean is not None else None,
            "coord_std": self.coord_std.tolist() if self.coord_std is not None else None,
            "model_state_dict": self.model.state_dict(),
        }

    def load_state_dict(self, state: dict):
        self.backbone_name = state.get("backbone_name", self.backbone_name)
        self.image_size = int(state.get("image_size", self.image_size))
        self.split_mode = state.get("split_mode", self.split_mode)
        self.split_cell_m = float(state.get("split_cell_m", self.split_cell_m))
        self.val_per_cell = int(state.get("val_per_cell", self.val_per_cell))
        if state.get("coord_mean") is not None:
            self.coord_mean = np.asarray(state["coord_mean"], dtype=np.float64)
        if state.get("coord_std") is not None:
            self.coord_std = np.asarray(state["coord_std"], dtype=np.float64)
        if self.model is None:
            self.model = CampusGeoModel(backbone_name=self.backbone_name, pretrained=False)
        self.model.load_state_dict(state["model_state_dict"])
