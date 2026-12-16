"""Empty strategy template.

Copy this file on your branch (e.g. `geolocator/strategies/my_strategy.py`),
rename the class and `@register_strategy(...)` key, import your module at the
bottom of `geolocator/strategies/__init__.py`, and implement the methods below.
"""
import numpy as np

from geolocator.strategies import Strategy, register_strategy


@register_strategy("template")
class TemplateStrategy(Strategy):
    """Skeleton placeholder — contains no modeling or preprocessing choices."""

    def __init__(self, **kwargs):
        # Any extra keys from `--config configs/my_exp.json` or `-o key=val`
        # are passed here as keyword arguments.
        self.kwargs = kwargs

    def split_train_val(self, train_df):
        # Optional: split `train_df` into `(train_sub_df, val_sub_df)` for validation.
        return train_df, train_df.iloc[0:0]

    def fit_metadata(self, train_df):
        # Optional: compute training-split statistics (origin, grid, etc.).
        pass

    def build_transform(self, train: bool):
        # TODO: return your torchvision / custom transform (PIL RGB -> Tensor).
        raise NotImplementedError("Copy template.py on your branch and implement build_transform().")

    def configure(self, device):
        # TODO: initialize your model, criterion, optimizer, scheduler on `device`.
        raise NotImplementedError("Copy template.py on your branch and implement configure().")

    def train_step(self, images, gps_targets, device) -> dict:
        # TODO: forward + loss + backward + optimizer.step(); return {"loss": float(...)}.
        raise NotImplementedError("Copy template.py on your branch and implement train_step().")

    def predict_batch(self, images, device) -> np.ndarray:
        # TODO: return np.ndarray of shape (B, 2), dtype=np.float32 with [latitude, longitude].
        raise NotImplementedError("Copy template.py on your branch and implement predict_batch().")

    def state_dict(self) -> dict:
        # TODO: return weights + any fitted metadata needed at inference time.
        raise NotImplementedError("Copy template.py on your branch and implement state_dict().")

    def load_state_dict(self, state: dict):
        # TODO: restore weights + fitted metadata from `state`.
        raise NotImplementedError("Copy template.py on your branch and implement load_state_dict().")
