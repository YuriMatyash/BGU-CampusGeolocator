"""Shared modeling utilities for geolocation strategies (splits & mixed precision)."""
from contextlib import nullcontext

import numpy as np
import pandas as pd
import torch
from torch.utils.data import WeightedRandomSampler

EARTH_RADIUS_M = 6_371_000.0


def random_split_df(train_df, val_ratio: float = 0.15, seed: int = 42):
    """Per-image deterministic random split into `(train_sub_df, val_sub_df)`."""
    if val_ratio <= 0.0 or len(train_df) < 2:
        return train_df, train_df.iloc[0:0]

    n_val = min(len(train_df) - 1, max(1, int(round(len(train_df) * val_ratio))))
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(train_df))
    val_idx = perm[:n_val]
    train_idx = perm[n_val:]
    return (
        train_df.iloc[train_idx].reset_index(drop=True),
        train_df.iloc[val_idx].reset_index(drop=True),
    )


def _pick_diverse_k(
    train_df: pd.DataFrame,
    member_indices: list[int],
    k: int,
    rng: np.random.Generator,
) -> list[int]:
    """Select exactly `k` distinct indices from `member_indices`, spread across compass angles."""
    if len(member_indices) <= k:
        return list(member_indices)

    ordered = list(member_indices)
    if "GPSImgDirection" in train_df.columns:
        dirs = pd.to_numeric(train_df.iloc[ordered]["GPSImgDirection"], errors="coerce").to_numpy()
        order_key = np.where(np.isnan(dirs), 999.0, dirs)
        ordered = [ordered[int(i)] for i in np.argsort(order_key, kind="mergesort")]
    else:
        ordered = [ordered[int(i)] for i in rng.permutation(len(ordered))]

    n = len(ordered)
    offset = int(rng.integers(0, n))
    return [ordered[(offset + (i * n) // k) % n] for i in range(k)]


def spatial_group_split(
    train_df,
    val_ratio: float = 0.15,
    seed: int = 42,
    cell_size_m: float = 5.0,
    val_per_cell: int = 5,
):
    """Group-aware spatial validation split using `cell_size_m × cell_size_m` metric tiles.

    - Only cells with at least `val_per_cell` images are selected as validation spots,
      and **exact `val_per_cell` images** (default: 5, spread across compass angles) are
      evaluated per validation cell so every spot gets equal weight in validation metrics.
    - All remaining images from those chosen validation cells are excluded from `train`
      so zero images from any validation spot leak into training.
    """
    if val_ratio <= 0.0 or len(train_df) < 2:
        return train_df, train_df.iloc[0:0]

    lats = train_df["latitude"].to_numpy(dtype=np.float64)
    lons = train_df["longitude"].to_numpy(dtype=np.float64)
    lat0 = float(np.mean(lats))
    min_lat = float(np.min(lats))
    min_lon = float(np.min(lons))

    east_m = EARTH_RADIUS_M * np.radians(lons - min_lon) * np.cos(np.radians(lat0))
    north_m = EARTH_RADIUS_M * np.radians(lats - min_lat)

    cell_size = max(float(cell_size_m), 1.0)
    k = max(1, int(val_per_cell))
    gx = np.floor(east_m / cell_size).astype(np.int64)
    gy = np.floor(north_m / cell_size).astype(np.int64)

    groups: dict[tuple[int, int], list[int]] = {}
    for idx, key in enumerate(zip(gx.tolist(), gy.tolist())):
        groups.setdefault(key, []).append(idx)

    if len(groups) < 2:
        return random_split_df(train_df, val_ratio=val_ratio, seed=seed)

    rng = np.random.default_rng(seed)
    eligible_keys = [key for key, members in groups.items() if len(members) >= k]

    # Fallback for tiny synthetic DataFrames where no cell has >= k images
    if not eligible_keys:
        group_keys = list(groups.keys())
        n_val_cells = min(len(group_keys) - 1, max(1, int(round(len(group_keys) * val_ratio))))
        chosen_keys = [group_keys[int(i)] for i in rng.permutation(len(group_keys))[:n_val_cells]]
    else:
        max_allowed = len(eligible_keys) - 1 if len(eligible_keys) == len(groups) else len(eligible_keys)
        n_val_cells = min(max(1, max_allowed), max(1, int(round(len(eligible_keys) * val_ratio))))
        chosen_keys = [eligible_keys[int(i)] for i in rng.permutation(len(eligible_keys))[:n_val_cells]]

    train_keep_mask = np.ones(len(train_df), dtype=bool)
    val_indices: list[int] = []
    for key in chosen_keys:
        members = groups[key]
        # Exclude ALL images in this 5x5m cell from training (prevent spot leakage)
        train_keep_mask[members] = False
        # Evaluate on EXACTLY `k` (5) diverse-angle images from this cell
        val_indices.extend(_pick_diverse_k(train_df, members, k, rng))

    return (
        train_df.iloc[train_keep_mask].reset_index(drop=True),
        train_df.iloc[val_indices].reset_index(drop=True),
    )


def proportionate_val_split(
    train_df: pd.DataFrame,
    val_ratio: float = 0.18,
    seed: int = 42,
    cell_size_m: float = 5.0,
    max_val_per_cell: int = 12,
):
    """Iteratively move unseen spatial cells from `train` to `val` until `val` reaches ~`val_ratio`.

    - Groups images purely by `(latitude, longitude)` into `cell_size_m x cell_size_m` cells.
    - While the active validation image share `len(val) / (len(train) + len(val))` is below
      `val_ratio`, moves one more cell from `train` to `val` (removing ALL images of that cell
      from `train` to prevent spot leakage, and capping each `val` cell at `max_val_per_cell`
      so mega-burst spots do not dominate validation metrics).
    """
    if val_ratio <= 0.0 or len(train_df) < 2:
        return train_df, train_df.iloc[0:0]

    lats = train_df["latitude"].to_numpy(dtype=np.float64)
    lons = train_df["longitude"].to_numpy(dtype=np.float64)
    lat0 = float(np.mean(lats))
    min_lat = float(np.min(lats))
    min_lon = float(np.min(lons))

    east_m = EARTH_RADIUS_M * np.radians(lons - min_lon) * np.cos(np.radians(lat0))
    north_m = EARTH_RADIUS_M * np.radians(lats - min_lat)

    cell_size = max(float(cell_size_m), 1.0)
    gx = np.floor(east_m / cell_size).astype(np.int64)
    gy = np.floor(north_m / cell_size).astype(np.int64)

    groups: dict[tuple[int, int], list[int]] = {}
    for idx, key in enumerate(zip(gx.tolist(), gy.tolist())):
        groups.setdefault(key, []).append(idx)

    if len(groups) < 2:
        return random_split_df(train_df, val_ratio=val_ratio, seed=seed)

    rng = np.random.default_rng(seed)
    group_keys = list(groups.keys())
    shuffled_keys = [group_keys[int(i)] for i in rng.permutation(len(group_keys))]

    train_keep_mask = np.ones(len(train_df), dtype=bool)
    n_train = len(train_df)
    val_indices: list[int] = []
    cap = int(max_val_per_cell)

    # Keep at least 1 spatial cell in train
    for key in shuffled_keys[:-1]:
        active_total = n_train + len(val_indices)
        if len(val_indices) > 0 and active_total > 0:
            if (len(val_indices) / float(active_total)) >= val_ratio:
                break

        members = groups[key]
        if n_train - len(members) < 1:
            continue

        # Remove ALL photos of this cell from train (zero spatial spot leakage)
        train_keep_mask[members] = False
        n_train -= len(members)

        if cap > 0 and len(members) > cap:
            perm_local = rng.permutation(len(members))[:cap]
            chosen_members = [members[int(i)] for i in sorted(perm_local)]
        else:
            chosen_members = list(members)
        val_indices.extend(chosen_members)

    return (
        train_df.iloc[train_keep_mask].reset_index(drop=True),
        train_df.iloc[val_indices].reset_index(drop=True),
    )


def build_spatial_train_sampler(
    train_df: pd.DataFrame,
    cell_size_m: float = 5.0,
    max_effective_per_cell: float = 8.0,
) -> WeightedRandomSampler:
    """Build a `WeightedRandomSampler` that caps dense multi-shot standing spots in `train`.

    Cells with `<= max_effective_per_cell` images keep weight `1.0` per image, while
    dense burst cells (e.g. 35–70 shots at one spot) are down-weighted to
    `max_effective_per_cell / cell_count` so no single spot dominates gradient updates.
    """
    lats = train_df["latitude"].to_numpy(dtype=np.float64)
    lons = train_df["longitude"].to_numpy(dtype=np.float64)
    lat0 = float(np.mean(lats))
    min_lat = float(np.min(lats))
    min_lon = float(np.min(lons))

    east_m = EARTH_RADIUS_M * np.radians(lons - min_lon) * np.cos(np.radians(lat0))
    north_m = EARTH_RADIUS_M * np.radians(lats - min_lat)

    cell_size = max(float(cell_size_m), 1.0)
    gx = np.floor(east_m / cell_size).astype(np.int64)
    gy = np.floor(north_m / cell_size).astype(np.int64)

    keys = list(zip(gx.tolist(), gy.tolist()))
    counts: dict[tuple[int, int], int] = {}
    for k in keys:
        counts[k] = counts.get(k, 0) + 1

    cap = max(float(max_effective_per_cell), 1.0)
    weights = torch.tensor(
        [min(1.0, cap / float(counts[k])) for k in keys],
        dtype=torch.double,
    )
    return WeightedRandomSampler(weights=weights, num_samples=len(train_df), replacement=True)


def build_balanced_spatial_train_sampler(
    train_df: pd.DataFrame,
    cell_size_m: float = 5.0,
    target_per_cell: float = 8.0,
    max_upsample: float = 3.5,
) -> WeightedRandomSampler:
    """Symmetric spatial `WeightedRandomSampler` equalizing dense (West) and sparse (East) cells.

    - Dense burst cells (`count > target_per_cell`) are down-weighted to `target_per_cell / count`.
    - Sparse walkway cells (`count < target_per_cell`, e.g. 1-3 photos) are moderately up-weighted
      up to `max_upsample` per image so scattered campus zones receive balanced class priors
      without extreme single-photo repetition.
    """
    lats = train_df["latitude"].to_numpy(dtype=np.float64)
    lons = train_df["longitude"].to_numpy(dtype=np.float64)
    lat0 = float(np.mean(lats))
    min_lat = float(np.min(lats))
    min_lon = float(np.min(lons))

    east_m = EARTH_RADIUS_M * np.radians(lons - min_lon) * np.cos(np.radians(lat0))
    north_m = EARTH_RADIUS_M * np.radians(lats - min_lat)

    cell_size = max(float(cell_size_m), 1.0)
    gx = np.floor(east_m / cell_size).astype(np.int64)
    gy = np.floor(north_m / cell_size).astype(np.int64)

    keys = list(zip(gx.tolist(), gy.tolist()))
    counts: dict[tuple[int, int], int] = {}
    for k in keys:
        counts[k] = counts.get(k, 0) + 1

    target = max(float(target_per_cell), 1.0)
    up_cap = max(float(max_upsample), 1.0)
    weights = torch.tensor(
        [min(up_cap, target / float(counts[k])) for k in keys],
        dtype=torch.double,
    )
    return WeightedRandomSampler(weights=weights, num_samples=len(train_df), replacement=True)


def make_grad_scaler(enabled: bool):
    """Create a CUDA GradScaler compatible across PyTorch 2.x versions."""
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except TypeError:
        return torch.cuda.amp.GradScaler(enabled=enabled)


def amp_autocast(device: torch.device, enabled: bool):
    """Return a CUDA FP16 autocast context when `enabled` on a CUDA device."""
    if enabled and device.type == "cuda":
        return torch.amp.autocast(device_type="cuda", dtype=torch.float16)
    return nullcontext()
