"""Shared GPS evaluation metrics and course Evaluation API validation.

All strategies are evaluated on exact absolute `(latitude, longitude)` degrees
using great-circle (haversine) distance in meters, so results across branches
and ablations are directly comparable.
"""
import numpy as np
from PIL import Image, ImageOps

EARTH_RADIUS_M = 6_371_000.0


def haversine_m(lat1, lon1, lat2, lon2):
    """Great-circle distance in meters between GPS coordinates in degrees."""
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    return 2.0 * EARTH_RADIUS_M * np.arcsin(np.clip(np.sqrt(a), 0.0, 1.0))


def compute_gps_metrics(true_lat, true_lon, pred_lat, pred_lon) -> dict:
    """Standardized meter-level metrics reported for every validation/test split."""
    errors = np.asarray(haversine_m(true_lat, true_lon, pred_lat, pred_lon), dtype=np.float64)
    return {
        "mean_m": float(np.mean(errors)),
        "median_m": float(np.median(errors)),
        "p90_m": float(np.percentile(errors, 90)),
        "acc_5m": float(np.mean(errors <= 5.0)),
        "acc_10m": float(np.mean(errors <= 10.0)),
        "acc_25m": float(np.mean(errors <= 25.0)),
    }


def validate_prediction(output) -> np.ndarray:
    """Verify strict compliance with Final Instructions.pdf `predict_gps` spec."""
    if not isinstance(output, np.ndarray):
        raise TypeError(f"predict_gps must return np.ndarray, got {type(output).__name__}")
    if output.shape != (2,):
        raise ValueError(f"predict_gps output shape must be (2,), got {output.shape}")
    if output.dtype != np.float32:
        raise TypeError(f"predict_gps output dtype must be float32, got {output.dtype}")
    if not np.all(np.isfinite(output)):
        raise ValueError(f"predict_gps returned non-finite values: {output}")
    lat, lon = float(output[0]), float(output[1])
    if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
        raise ValueError(f"predict_gps coordinates out of valid GPS range: ({lat}, {lon})")
    return output


def evaluate_predict_gps_fn(predict_fn, df) -> dict:
    """Evaluate a `predict_gps(image_uint8_rgb) -> np.ndarray` callable on a DataFrame."""
    preds = []
    for path in df["image_path"]:
        with Image.open(path) as img:
            rgb = np.asarray(ImageOps.exif_transpose(img).convert("RGB"), dtype=np.uint8)
        preds.append(validate_prediction(predict_fn(rgb)))
    preds = np.stack(preds, axis=0)
    return compute_gps_metrics(
        df["latitude"].values,
        df["longitude"].values,
        preds[:, 0],
        preds[:, 1],
    )
