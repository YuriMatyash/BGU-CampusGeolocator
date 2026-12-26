"""Pluggable Strategy interface and registry.

Each teammate works on their own branch by implementing a `Strategy` subclass
under `geolocator/strategies/<my_strategy>.py`, registering it with
`@register_strategy("my_strategy")`, and importing that module at the bottom of
this file.

Keeping preprocessing, target encoding, model architecture, loss, optimizer,
and inference inside a `Strategy` lets different approaches (direct regression,
grid classification + offset, embedding retrieval, etc.) share the exact same
data pipeline, splits, training runner, and meter-level evaluation without
merge conflicts.
"""
import numpy as np
from PIL import Image

STRATEGIES = {}


def register_strategy(name):
    """Class/factory decorator that registers a strategy by CLI/config name."""
    def decorator(cls_or_fn):
        if name in STRATEGIES:
            raise ValueError(f"Strategy {name!r} is already registered")
        STRATEGIES[name] = cls_or_fn
        return cls_or_fn
    return decorator


def build_strategy(name, **kwargs):
    if name not in STRATEGIES:
        available = ", ".join(sorted(STRATEGIES)) or "(none)"
        raise ValueError(f"Unknown strategy {name!r}. Registered: {available}")
    return STRATEGIES[name](**kwargs)


class Strategy:
    """Base interface that every geolocation strategy implements."""

    def split_train_val(self, train_df):
        """Optional hook to carve `(train_sub_df, val_sub_df)` out of `train_df`
        when `splits.csv` only defines `train` and `test`."""
        return train_df, train_df.iloc[0:0]

    def fit_metadata(self, train_df):
        """Optional hook called once before training with the `train` DataFrame
        (columns: `image_name`, `image_path`, `latitude`, `longitude`, `split`).
        Use this to fit training-only statistics (e.g. coordinate origin/scale,
        spatial grid cells, or retrieval gallery metadata).
        """

    def build_train_sampler(self, train_df):
        """Optional hook returning a PyTorch `Sampler` for the `train` DataLoader
        (or `None` to use standard uniform shuffling)."""
        return None

    def build_transform(self, train: bool):
        """Return a callable `PIL.Image (RGB) -> Tensor` for DataLoader."""
        raise NotImplementedError("Implement build_transform(train) in your Strategy.")

    def configure(self, device):
        """Build model(s), loss, optimizer, scheduler, etc. on `device`."""
        raise NotImplementedError("Implement configure(device) in your Strategy.")

    def train_step(self, images, gps_targets, device) -> dict:
        """Execute one training batch (forward, loss, backward, optimizer step).

        Args:
            images: batch returned by DataLoader using `build_transform(train=True)`.
            gps_targets: float64 Tensor of shape `(B, 2)` with `[latitude, longitude]`.
            device: torch.device selected for training.

        Returns:
            dict of scalar floats to average over the epoch (e.g. `{"loss": ...}`).
        """
        raise NotImplementedError("Implement train_step(...) in your Strategy.")

    def on_epoch_end(self, epoch: int, metrics: dict):
        """Optional hook called at the end of each epoch (e.g. `scheduler.step()`)."""

    def predict_batch(self, images, device) -> np.ndarray:
        """Predict absolute GPS coordinates for a batch of eval images.

        Args:
            images: batch returned by DataLoader using `build_transform(train=False)`.
            device: torch.device selected for evaluation.

        Returns:
            float32 `np.ndarray` of shape `(B, 2)` where `[:, 0]` is latitude
            and `[:, 1]` is longitude (in decimal degrees).
        """
        raise NotImplementedError("Implement predict_batch(...) in your Strategy.")

    def predict_image(self, image_rgb: np.ndarray, device) -> np.ndarray:
        """Single-image helper matching the course's `predict_gps(image)` API:
        `image_rgb` is uint8 RGB `(H, W, 3)` -> float32 `(2,)` `[latitude, longitude]`.
        """
        pil_image = Image.fromarray(image_rgb, mode="RGB")
        batch = self.build_transform(train=False)(pil_image).unsqueeze(0)
        pred = self.predict_batch(batch, device)[0]
        return np.asarray(pred, dtype=np.float32)

    def state_dict(self) -> dict:
        """Return a checkpoint dict (model weights + any fitted metadata)."""
        raise NotImplementedError("Implement state_dict() in your Strategy.")

    def load_state_dict(self, state: dict):
        """Restore weights and metadata from `state_dict()`."""
        raise NotImplementedError("Implement load_state_dict(state) in your Strategy.")


# Import strategy modules so their @register_strategy decorators run.
from geolocator.strategies import template  # noqa: E402,F401
from geolocator.strategies import base_strategy  # noqa: E402,F401
from geolocator.strategies import landmark_geo_strategy_experiment3  # noqa: E402,F401
from geolocator.strategies import landmark_geo_v2_nohf_experiment4  # noqa: E402,F401
from geolocator.strategies import landmark_geo_v3_experiment5  # noqa: E402,F401
from geolocator.strategies import landmark_geo_v4_experiment6  # noqa: E402,F401
from geolocator.strategies import landmark_geo_v5_experiment7  # noqa: E402,F401
