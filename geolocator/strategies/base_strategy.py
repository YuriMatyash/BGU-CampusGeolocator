"""Baseline direct-regression geolocation strategy using a timm backbone."""
import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms
import timm

from geolocator.strategies import Strategy, register_strategy
from geolocator.strategies.utils import (
    EARTH_RADIUS_M,
    amp_autocast,
    build_spatial_train_sampler,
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
    """Direct regression baseline on isotropic local-meter targets with 4:3 portrait inputs."""

    def __init__(
        self,
        backbone_name: str = "resnet34",
        pretrained: bool = True,
        image_size: int = 240,
        portrait_4_3: bool = True,
        lr: float = 1e-4,
        weight_decay: float = 1e-4,
        smooth_l1_beta: float = 0.2,
        use_scheduler: bool = True,
        val_ratio: float = 0.15,
        val_seed: int = 42,
        split_mode: str = "spatial",
        split_cell_m: float = 5.0,
        val_per_cell: int = 5,
        balance_train_spots: bool = True,
        max_train_per_cell: float = 8.0,
        use_amp: bool = True,
        **kwargs,
    ):
        self.backbone_name = backbone_name
        self.pretrained = bool(pretrained)
        self.image_size = int(image_size)
        self.portrait_4_3 = bool(portrait_4_3)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.smooth_l1_beta = float(smooth_l1_beta)
        self.use_scheduler = bool(use_scheduler)
        self.val_ratio = float(val_ratio)
        self.val_seed = int(val_seed)
        self.split_mode = str(split_mode)
        self.split_cell_m = float(split_cell_m)
        self.val_per_cell = int(val_per_cell)
        self.balance_train_spots = bool(balance_train_spots)
        self.max_train_per_cell = float(max_train_per_cell)
        self.use_amp = bool(use_amp)
        self.total_epochs = 20
        self.kwargs = kwargs

        # Initialized later in fit_metadata() and configure()
        self.origin_latlon = None
        self.meters_per_deg = None
        self.meter_scale = None
        # Legacy Z-score fields kept for backwards compatibility with Experiment 01 checkpoints
        self.coord_mean = None
        self.coord_std = None

        self.model = None
        self.criterion = None
        self.optimizer = None
        self.scheduler = None
        self.scaler = None

    def _input_hw(self) -> tuple[int, int]:
        """Return `(height, width)` preserving 4:3 vertical portrait ratio when enabled."""
        w = self.image_size
        h = int(round(w * 4.0 / 3.0)) if self.portrait_4_3 else w
        return h, w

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

    def build_train_sampler(self, train_df):
        if not self.balance_train_spots or len(train_df) < 2:
            return None
        return build_spatial_train_sampler(
            train_df,
            cell_size_m=self.split_cell_m,
            max_effective_per_cell=self.max_train_per_cell,
        )

    def fit_metadata(self, train_df):
        coords = train_df[["latitude", "longitude"]].to_numpy(dtype=np.float64)
        self.origin_latlon = coords.mean(axis=0)
        lat0_rad = np.radians(float(self.origin_latlon[0]))
        deg_to_m_lat = EARTH_RADIUS_M * (np.pi / 180.0)
        deg_to_m_lon = deg_to_m_lat * float(np.cos(lat0_rad))
        self.meters_per_deg = np.array([deg_to_m_lat, deg_to_m_lon], dtype=np.float64)

        offsets_m = (coords - self.origin_latlon) * self.meters_per_deg
        rms_radius_m = float(np.sqrt(np.mean(np.sum(offsets_m ** 2, axis=1))))
        self.meter_scale = max(rms_radius_m, 1.0)

    def build_transform(self, train: bool):
        imagenet_mean = (0.485, 0.456, 0.406)
        imagenet_std = (0.229, 0.224, 0.225)
        img_h, img_w = self._input_hw()

        if train:
            resize_h = int(round(img_h * 1.1))
            resize_w = int(round(img_w * 1.1))
            return transforms.Compose([
                transforms.Resize((resize_h, resize_w)),
                transforms.RandomCrop((img_h, img_w)),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
                transforms.ToTensor(),
                transforms.Normalize(mean=imagenet_mean, std=imagenet_std),
            ])

        return transforms.Compose([
            transforms.Resize((img_h, img_w)),
            transforms.ToTensor(),
            transforms.Normalize(mean=imagenet_mean, std=imagenet_std),
        ])

    def configure(self, device):
        self.model = CampusGeoModel(
            backbone_name=self.backbone_name,
            pretrained=self.pretrained,
        ).to(device)
        self.criterion = nn.SmoothL1Loss(beta=self.smooth_l1_beta)
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.lr,
            weight_decay=self.weight_decay,
        )
        if self.use_scheduler:
            t_max = max(1, int(getattr(self, "total_epochs", 20)))
            self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=t_max,
                eta_min=1e-6,
            )
        else:
            self.scheduler = None
        self.scaler = make_grad_scaler(enabled=self.use_amp and device.type == "cuda")

    def on_epoch_end(self, epoch: int, metrics: dict):
        if self.scheduler is not None:
            self.scheduler.step()

    def train_step(self, images, gps_targets, device) -> dict:
        self.model.train()
        images = images.to(device, non_blocking=True)

        origin = torch.as_tensor(self.origin_latlon, dtype=torch.float64)
        m_per_deg = torch.as_tensor(self.meters_per_deg, dtype=torch.float64)
        offsets_m = (gps_targets.to(device="cpu", dtype=torch.float64) - origin) * m_per_deg
        norm_targets = (offsets_m / self.meter_scale).to(device=device, dtype=torch.float32)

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

        if self.meter_scale is not None and self.origin_latlon is not None:
            offsets_m = norm_preds * self.meter_scale
            gps_preds = self.origin_latlon + (offsets_m / self.meters_per_deg)
        else:
            gps_preds = norm_preds * self.coord_std + self.coord_mean
        return gps_preds.astype(np.float32)

    def state_dict(self) -> dict:
        return {
            "backbone_name": self.backbone_name,
            "image_size": self.image_size,
            "portrait_4_3": self.portrait_4_3,
            "split_mode": self.split_mode,
            "split_cell_m": self.split_cell_m,
            "val_per_cell": self.val_per_cell,
            "origin_latlon": self.origin_latlon.tolist() if self.origin_latlon is not None else None,
            "meters_per_deg": self.meters_per_deg.tolist() if self.meters_per_deg is not None else None,
            "meter_scale": self.meter_scale,
            "coord_mean": self.coord_mean.tolist() if self.coord_mean is not None else None,
            "coord_std": self.coord_std.tolist() if self.coord_std is not None else None,
            "model_state_dict": self.model.state_dict(),
        }

    def load_state_dict(self, state: dict):
        self.backbone_name = state.get("backbone_name", self.backbone_name)
        self.image_size = int(state.get("image_size", self.image_size))
        # Old Experiment 01 checkpoints lacked `portrait_4_3` and used 1:1 square inputs
        self.portrait_4_3 = bool(state.get("portrait_4_3", False))
        self.split_mode = state.get("split_mode", self.split_mode)
        self.split_cell_m = float(state.get("split_cell_m", self.split_cell_m))
        self.val_per_cell = int(state.get("val_per_cell", self.val_per_cell))
        if state.get("origin_latlon") is not None:
            self.origin_latlon = np.asarray(state["origin_latlon"], dtype=np.float64)
            self.meters_per_deg = np.asarray(state["meters_per_deg"], dtype=np.float64)
            self.meter_scale = float(state["meter_scale"])
        if state.get("coord_mean") is not None:
            self.coord_mean = np.asarray(state["coord_mean"], dtype=np.float64)
        if state.get("coord_std") is not None:
            self.coord_std = np.asarray(state["coord_std"], dtype=np.float64)
        if self.model is None:
            self.model = CampusGeoModel(backbone_name=self.backbone_name, pretrained=False)
        self.model.load_state_dict(state["model_state_dict"])
