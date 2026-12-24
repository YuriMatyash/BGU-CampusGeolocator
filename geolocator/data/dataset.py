"""Shared dataset loader for campus images labelled with GPS coordinates.

Reads `dataset/gt_extended.csv` when present (falling back to the official
`dataset/gt.csv`) together with `dataset/images/`, joined with the committed
`splits.csv` file (`image_name,split`).

Contains no strategy-specific image augmentations or coordinate encodings;
those are provided by each teammate's `Strategy`.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from pillow_heif import register_heif_opener
from torch.utils.data import Dataset

from geolocator import config

register_heif_opener()

VALID_SPLITS = {"train", "val", "test"}


def load_gt(gt_csv=None):
    """Read gt_extended.csv (if present) or gt.csv -> validated DataFrame."""
    gt_csv = config.resolve_gt_csv(gt_csv)
    if not gt_csv.is_file():
        raise FileNotFoundError(
            f"Missing {gt_csv}. Sync the Drive dataset or run "
            "`python -m geolocator.data.prepare_dataset` first."
        )

    df = pd.read_csv(gt_csv)
    required = {"image_name", "Latitude", "Longitude"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{gt_csv.name} is missing columns: {', '.join(sorted(missing))}")
    if df.empty:
        raise ValueError(f"{gt_csv.name} contains no rows.")

    df = df.rename(columns={"Latitude": "latitude", "Longitude": "longitude"})
    for col in ("latitude", "longitude"):
        df[col] = pd.to_numeric(df[col], errors="coerce")

    valid = df["latitude"].between(-90, 90) & df["longitude"].between(-180, 180)
    if not valid.all():
        rows = (df.index[~valid] + 2).tolist()
        raise ValueError(f"Invalid coordinates in {gt_csv.name} rows: {rows}")

    images_dir = gt_csv.parent / "images"
    df["image_path"] = [str(images_dir / name) for name in df["image_name"]]
    return df


def load_dataset_table(gt_csv=None, splits_csv=None):
    """Join gt_extended.csv (or gt.csv) with splits.csv -> DataFrame with image_path, latitude, longitude, split (+ extra EXIF columns)."""
    resolved_gt = config.resolve_gt_csv(gt_csv)
    gt_df = load_gt(resolved_gt)
    splits_csv = Path(splits_csv) if splits_csv is not None else config.SPLITS_CSV
    if not splits_csv.is_file():
        raise FileNotFoundError(
            f"Missing {splits_csv}. Run `python -m geolocator.data.prepare_dataset` to generate it."
        )

    splits_df = pd.read_csv(splits_csv)
    required = {"image_name", "split"}
    missing = required - set(splits_df.columns)
    if missing:
        raise ValueError(f"{splits_csv.name} is missing columns: {', '.join(sorted(missing))}")

    bad_splits = set(splits_df["split"].dropna()) - VALID_SPLITS
    if bad_splits or splits_df["split"].isna().any():
        raise ValueError(f"Invalid split values in {splits_csv.name}; expected one of {sorted(VALID_SPLITS)}")

    if splits_df["image_name"].duplicated().any():
        raise ValueError(f"Duplicate image_name entries in {splits_csv.name}")

    gt_names = set(gt_df["image_name"])
    split_names = set(splits_df["image_name"])
    unassigned = gt_names - split_names
    orphaned = split_names - gt_names
    if unassigned:
        print(f"Warning: {len(unassigned)} image(s) in {resolved_gt.name} are not in {splits_csv.name} and will be skipped.")
    if orphaned:
        print(f"Warning: {len(orphaned)} image(s) in {splits_csv.name} are missing from {resolved_gt.name} and will be skipped.")

    return gt_df.merge(splits_df[["image_name", "split"]], on="image_name", how="inner")


class CampusDataset(Dataset):
    """Returns `(image, gps_latlon, index)` for each row in `df`.

    - `image`: result of `transform(pil_rgb_image)`.
    - `gps_latlon`: `float64` Tensor `tensor([latitude, longitude])` in degrees
      (kept in float64 so subtracting a campus origin inside a Strategy preserves
      full sub-meter precision).
    - `index`: integer row index into `self.df`.
    """

    def __init__(self, df, transform):
        if transform is None:
            raise ValueError("CampusDataset requires a `transform` callable from Strategy.build_transform().")
        self.df = df.reset_index(drop=True)
        self.transform = transform
        coords = np.stack([self.df["latitude"].values, self.df["longitude"].values], axis=-1)
        self.gps = torch.tensor(coords, dtype=torch.float64)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):
        with Image.open(self.df.at[index, "image_path"]) as image:
            image = ImageOps.exif_transpose(image).convert("RGB")
        return self.transform(image), self.gps[index], index
