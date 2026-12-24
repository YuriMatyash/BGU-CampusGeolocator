"""Visualize training curves, error distributions, and interactive campus prediction maps.

Usage:
    python -m geolocator.visualize_run                          # latest run in runs/, val split
    python -m geolocator.visualize_run --serve                  # also open interactive map in browser
    python -m geolocator.visualize_run --run runs/<run_folder>  # specific run directory
    python -m geolocator.visualize_run --run runs/exp1 runs/exp2  # compare multiple runs
    python -m geolocator.visualize_run --split test             # explicit opt-in to visualize test split
"""
import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
from urllib.parse import quote, unquote
import webbrowser

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import torch
from torch.utils.data import DataLoader

from geolocator import config
from geolocator.data.dataset import CampusDataset, ensure_image_cache, load_dataset_table
from geolocator.evaluate import compute_gps_metrics, haversine_m
from geolocator.strategies import build_strategy
from geolocator.train import pick_device, seed_everything


# ==================== Run Resolution ====================

def resolve_run_dir(raw_path: str | None) -> Path:
    """Resolve an explicit run path/name, or pick the latest run under `runs/`."""
    if raw_path:
        candidate = Path(raw_path)
        if not candidate.is_dir() and (config.RUNS_DIR / raw_path).is_dir():
            candidate = config.RUNS_DIR / raw_path
        if not candidate.is_dir():
            raise FileNotFoundError(f"Run directory not found: {raw_path}")
        return candidate.resolve()

    if not config.RUNS_DIR.is_dir():
        raise FileNotFoundError(f"No runs directory found at {config.RUNS_DIR}")

    candidates = sorted(
        (d for d in config.RUNS_DIR.iterdir() if d.is_dir() and (d / "metrics.csv").is_file()),
        key=lambda d: d.stat().st_mtime,
    )
    if not candidates:
        raise FileNotFoundError(f"No completed runs with metrics.csv found in {config.RUNS_DIR}")
    return candidates[-1].resolve()


# ==================== 1. Training Curves ====================

def plot_training_curves(run_dir: Path) -> Path | None:
    metrics_csv = run_dir / "metrics.csv"
    if not metrics_csv.is_file():
        print(f"Skipping training curves (missing {metrics_csv}).")
        return None

    df = pd.read_csv(metrics_csv)
    if df.empty or "epoch" not in df.columns:
        return None

    epochs = df["epoch"]
    has_val = "val_mean_m" in df.columns
    ncols = 3 if has_val else 1
    fig, axes = plt.subplots(1, ncols, figsize=(5.4 * ncols, 4.6))
    if ncols == 1:
        axes = [axes]

    # Panel 1: Training loss
    ax0 = axes[0]
    if "train_loss" in df.columns:
        ax0.plot(epochs, df["train_loss"], marker="o", markersize=4, linewidth=2, color="#1f77b4")
    ax0.set_title("Training Loss")
    ax0.set_xlabel("Epoch")
    ax0.set_ylabel("Loss")
    ax0.grid(True, alpha=0.3)

    if has_val:
        best_idx = int(df["val_mean_m"].idxmin())
        best_epoch = int(df.loc[best_idx, "epoch"])
        best_mean = float(df.loc[best_idx, "val_mean_m"])

        # Panel 2: Validation distance errors (meters)
        ax1 = axes[1]
        ax1.plot(epochs, df["val_mean_m"], marker="o", markersize=4, linewidth=2, label="Mean (m)", color="#d62728")
        if "val_median_m" in df.columns:
            ax1.plot(epochs, df["val_median_m"], marker="s", markersize=4, linewidth=2, label="Median (m)", color="#2ca02c")
        if "val_p90_m" in df.columns:
            ax1.plot(epochs, df["val_p90_m"], linestyle="--", linewidth=1.6, label="P90 (m)", color="#ff7f0e")
        ax1.axvline(best_epoch, color="#555555", linestyle=":", linewidth=1.5, label=f"Best: Ep {best_epoch} ({best_mean:.1f}m)")
        ax1.scatter([best_epoch], [best_mean], color="#d62728", s=70, zorder=5)
        ax1.set_title("Validation Error (Meters)")
        ax1.set_xlabel("Epoch")
        ax1.set_ylabel("Error (m)")
        ax1.legend(fontsize=9)
        ax1.grid(True, alpha=0.3)

        # Panel 3: Threshold accuracies (%)
        ax2 = axes[2]
        for col, label, color in (
            ("val_acc_5m", "Acc ≤ 5m", "#2ca02c"),
            ("val_acc_10m", "Acc ≤ 10m", "#1f77b4"),
            ("val_acc_25m", "Acc ≤ 25m", "#9467bd"),
        ):
            if col in df.columns:
                ax2.plot(epochs, df[col] * 100.0, marker="o", markersize=4, linewidth=2, label=label, color=color)
        ax2.axvline(best_epoch, color="#555555", linestyle=":", linewidth=1.5)
        ax2.set_title("Validation Accuracy (%)")
        ax2.set_xlabel("Epoch")
        ax2.set_ylabel("Images within threshold (%)")
        ax2.set_ylim(0, 100)
        ax2.legend(fontsize=9)
        ax2.grid(True, alpha=0.3)

    fig.suptitle(f"Training Summary — {run_dir.name}", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    out_path = run_dir / "training_curves.png"
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")
    return out_path


def plot_runs_comparison(run_dirs: list[Path], out_dir: Path) -> Path | None:
    """Overlay training loss and validation metrics across multiple runs."""
    loaded = []
    for d in run_dirs:
        csv_path = d / "metrics.csv"
        if csv_path.is_file():
            loaded.append((d.name, pd.read_csv(csv_path)))
    if len(loaded) < 2:
        return None

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))
    specs = [
        ("train_loss", "Training Loss", "Loss", 1.0),
        ("val_mean_m", "Validation Mean Error (m)", "Meters", 1.0),
        ("val_acc_25m", "Validation Acc ≤ 25m (%)", "Accuracy (%)", 100.0),
    ]
    for ax, (col, title, ylabel, scale) in zip(axes, specs):
        for name, df in loaded:
            if col in df.columns and "epoch" in df.columns:
                ax.plot(df["epoch"], df[col] * scale, marker="o", markersize=3.5, linewidth=2, label=name)
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

    fig.suptitle("Runs Comparison", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    out_path = out_dir / "comparison_curves.png"
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")
    return out_path


# ==================== 2. Checkpoint Inference & Error Plots ====================

_FILENAME_TIME_RE = re.compile(r"(?:19|20)\d{6}[_-](\d{2})(\d{2})(\d{2})")


def classify_day_night(hour_val, image_name: str = "") -> tuple[str, str]:
    """Return `(period, display_time)` where `'night'` is 17:00–05:00 and `'day'` is the rest."""
    text = "" if hour_val is None or pd.isna(hour_val) else str(hour_val).strip()
    if text:
        parts = text.split(":")
        try:
            hh = int(parts[0])
            mm = int(parts[1]) if len(parts) > 1 else 0
            ss = int(float(parts[2])) if len(parts) > 2 else 0
            if 0 <= hh <= 23 and 0 <= mm <= 59 and 0 <= ss <= 59:
                total_sec = hh * 3600 + mm * 60 + ss
                period = "night" if (total_sec >= 17 * 3600 or total_sec <= 5 * 3600) else "day"
                return period, f"{hh:02d}:{mm:02d}:{ss:02d}"
        except ValueError:
            pass

    match = _FILENAME_TIME_RE.search(str(image_name))
    if match:
        hh, mm, ss = map(int, match.groups())
        if 0 <= hh <= 23 and 0 <= mm <= 59 and 0 <= ss <= 59:
            total_sec = hh * 3600 + mm * 60 + ss
            period = "night" if (total_sec >= 17 * 3600 or total_sec <= 5 * 3600) else "day"
            return period, f"{hh:02d}:{mm:02d}:{ss:02d}"

    if "night" in str(image_name).lower():
        return "night", "unknown"
    return "day", "unknown"


def _annotate_day_night(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    hours = df["hour"] if "hour" in df.columns else [None] * len(df)
    parsed = [classify_day_night(h, name) for h, name in zip(hours, df["image_name"])]
    df["period"] = [p[0] for p in parsed]
    df["time_str"] = [p[1] for p in parsed]
    return df


def run_checkpoint_predictions(
    run_dir: Path,
    split_name: str = "val",
    checkpoint_name: str = "best.pt",
    device_name: str = "auto",
    batch_size: int = 32,
    num_workers: int = 0,
):
    ckpt_path = run_dir / checkpoint_name
    if not ckpt_path.is_file() and checkpoint_name == "best.pt" and (run_dir / "last.pt").is_file():
        ckpt_path = run_dir / "last.pt"
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"No checkpoint found at {ckpt_path}")

    device = pick_device(device_name)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    train_cfg = ckpt.get("config", {})
    strategy_name = ckpt["strategy_name"]
    strategy_args = train_cfg.get("strategy_args", {})
    seed = int(train_cfg.get("seed", 42))
    splits_csv_cfg = train_cfg.get("splits_csv", "")
    splits_path = Path(splits_csv_cfg) if splits_csv_cfg else config.SPLITS_CSV

    seed_everything(seed)
    df = load_dataset_table(config.resolve_gt_csv(), splits_path)
    strategy = build_strategy(strategy_name, **strategy_args)

    # Preserve exact split mode used when the checkpoint was trained
    state = ckpt.get("strategy_state", {})
    if isinstance(state, dict) and "split_mode" in state:
        strategy.split_mode = state["split_mode"]
        if "split_cell_m" in state:
            strategy.split_cell_m = float(state["split_cell_m"])
        if "val_per_cell" in state:
            strategy.val_per_cell = int(state["val_per_cell"])
    elif strategy_name == "BaseStrategy" and "split_mode" not in strategy_args:
        strategy.split_mode = "random"

    short_side = max(512, int(round(getattr(strategy, "image_size", 224) * 1.25)))
    if (config.DATASET_DIR / f".cache_{short_side}").is_dir():
        df = ensure_image_cache(df, short_side=short_side)

    splits = {s: df[df["split"] == s].reset_index(drop=True) for s in ("train", "val", "test")}
    if len(splits["val"]) == 0:
        train_sub, val_sub = strategy.split_train_val(splits["train"])
        splits["train"] = train_sub.reset_index(drop=True)
        splits["val"] = val_sub.reset_index(drop=True)

    target_df = splits.get(split_name)
    if target_df is None or target_df.empty:
        raise ValueError(f"Split {split_name!r} is empty or unavailable.")

    # Skip unnecessary pretrained weight downloads before loading checkpoint state
    if hasattr(strategy, "pretrained"):
        strategy.pretrained = False
    strategy.fit_metadata(splits["train"])
    strategy.configure(device)
    strategy.load_state_dict(ckpt["strategy_state"])
    if getattr(strategy, "model", None) is not None:
        strategy.model.to(device)

    eval_tf = strategy.build_transform(train=False)
    ds = CampusDataset(target_df, transform=eval_tf)
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    preds = []
    with torch.no_grad():
        for images, _, _ in loader:
            batch_pred = np.asarray(strategy.predict_batch(images, device), dtype=np.float32)
            preds.append(batch_pred)
    preds = np.concatenate(preds, axis=0)

    pred_df = _annotate_day_night(target_df)
    train_annotated = _annotate_day_night(splits["train"])
    pred_df["pred_lat"] = preds[:, 0].astype(np.float64)
    pred_df["pred_lon"] = preds[:, 1].astype(np.float64)
    pred_df["error_m"] = np.asarray(
        haversine_m(
            pred_df["latitude"].values,
            pred_df["longitude"].values,
            pred_df["pred_lat"].values,
            pred_df["pred_lon"].values,
        ),
        dtype=np.float64,
    )
    summary = compute_gps_metrics(
        pred_df["latitude"].values,
        pred_df["longitude"].values,
        pred_df["pred_lat"].values,
        pred_df["pred_lon"].values,
    )
    summary["epoch"] = int(ckpt.get("epoch", -1))
    summary["checkpoint"] = ckpt_path.name
    summary["strategy"] = strategy_name
    summary["split"] = split_name
    summary["count"] = len(pred_df)

    csv_out = run_dir / f"predictions_{split_name}.csv"
    pred_df[
        ["image_name", "period", "time_str", "latitude", "longitude", "pred_lat", "pred_lon", "error_m"]
    ].to_csv(csv_out, index=False)
    print(f"Saved: {csv_out}")
    return pred_df, train_annotated, summary


def plot_error_distribution(pred_df: pd.DataFrame, summary: dict, run_dir: Path) -> Path:
    errors = pred_df["error_m"].to_numpy(dtype=np.float64)
    split_label = summary["split"].upper()

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(13.5, 4.8))

    # Left: Histogram of meter errors
    bins = min(35, max(12, int(np.sqrt(len(errors)) * 2)))
    ax0.hist(errors, bins=bins, color="#4c78a8", edgecolor="white", alpha=0.88)
    ax0.axvline(summary["mean_m"], color="#d62728", linestyle="-", linewidth=2, label=f"Mean: {summary['mean_m']:.1f} m")
    ax0.axvline(summary["median_m"], color="#2ca02c", linestyle="--", linewidth=2, label=f"Median: {summary['median_m']:.1f} m")
    ax0.axvline(summary["p90_m"], color="#ff7f0e", linestyle=":", linewidth=2, label=f"P90: {summary['p90_m']:.1f} m")
    ax0.set_title(f"{split_label} Error Histogram ({len(errors)} images)")
    ax0.set_xlabel("Haversine Error (meters)")
    ax0.set_ylabel("Image Count")
    ax0.legend()
    ax0.grid(True, alpha=0.25)

    # Right: Cumulative Distribution Function (CDF)
    sorted_err = np.sort(errors)
    cdf_pct = np.arange(1, len(sorted_err) + 1) / len(sorted_err) * 100.0
    max_x = max(60.0, float(np.percentile(errors, 96)) * 1.05)
    ax1.plot(np.concatenate(([0.0], sorted_err)), np.concatenate(([0.0], cdf_pct)), linewidth=2.4, color="#1f77b4")
    for thresh, key, color in (
        (5.0, "acc_5m", "#2ca02c"),
        (10.0, "acc_10m", "#ff7f0e"),
        (25.0, "acc_25m", "#9467bd"),
    ):
        pct = summary[key] * 100.0
        ax1.axvline(thresh, color=color, linestyle="--", alpha=0.75, linewidth=1.4)
        ax1.scatter([thresh], [pct], color=color, s=45, zorder=5, label=f"≤ {int(thresh)}m: {pct:.1f}%")
    ax1.set_xlim(0, max_x)
    ax1.set_ylim(0, 102)
    ax1.set_title(f"{split_label} Cumulative Localization Accuracy (CDF)")
    ax1.set_xlabel("Distance Threshold (meters)")
    ax1.set_ylabel("Images Localized (%)")
    ax1.legend(loc="lower right")
    ax1.grid(True, alpha=0.3)

    fig.suptitle(
        f"{run_dir.name} — {summary['checkpoint']} (Epoch {summary['epoch']})",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    out_path = run_dir / f"error_distribution_{summary['split']}.png"
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")
    return out_path


def plot_best_worst_examples(pred_df: pd.DataFrame, summary: dict, run_dir: Path, k: int = 5) -> Path | None:
    k = min(k, len(pred_df) // 2)
    if k < 1:
        return None

    ordered = pred_df.sort_values("error_m").reset_index(drop=True)
    best_rows = ordered.iloc[:k]
    worst_rows = ordered.iloc[-k:][::-1]

    fig, axes = plt.subplots(2, k, figsize=(3.3 * k, 6.8))
    if k == 1:
        axes = np.array([[axes[0]], [axes[1]]])

    for row_idx, (subset, tag, title_color) in enumerate((
        (best_rows, "Best", "#1b7837"),
        (worst_rows, "Worst", "#c51b29"),
    )):
        for col_idx, (_, item) in enumerate(subset.iterrows()):
            ax = axes[row_idx, col_idx]
            img_path = Path(item["image_path"])
            if img_path.is_file():
                with Image.open(img_path) as img:
                    img = ImageOps.exif_transpose(img).convert("RGB")
                    img.thumbnail((360, 360))
                    ax.imshow(np.asarray(img))
            else:
                ax.text(0.5, 0.5, "Image missing", ha="center", va="center")
            ax.axis("off")
            short_name = str(item["image_name"])
            if len(short_name) > 22:
                short_name = short_name[:19] + "..."
            ax.set_title(
                f"{tag} #{col_idx + 1}: {item['error_m']:.1f} m\n{short_name}",
                fontsize=9.5,
                color=title_color,
                fontweight="bold",
            )

    fig.suptitle(
        f"Best vs. Worst Predictions ({summary['split'].upper()}) — {run_dir.name}",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    out_path = run_dir / f"best_worst_{summary['split']}.png"
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")
    return out_path


# ==================== 3. Interactive Campus Prediction Map ====================

def _relative_image_url(image_path: str, run_dir: Path) -> str:
    try:
        rel = os.path.relpath(image_path, start=run_dir).replace("\\", "/")
        return "/".join(quote(part) for part in rel.split("/"))
    except ValueError:
        # Different Windows drive fallback
        return "/__images__/" + quote(Path(image_path).name)


def create_predictions_map(
    pred_df: pd.DataFrame,
    train_df: pd.DataFrame,
    summary: dict,
    run_dir: Path,
) -> Path:
    records = []
    has_phone = "phone_type" in pred_df.columns
    for i, row in pred_df.reset_index(drop=True).iterrows():
        err = float(row["error_m"])
        if err <= 10.0:
            bucket = "good"
        elif err <= 25.0:
            bucket = "medium"
        else:
            bucket = "bad"
        phone = ""
        if has_phone and pd.notna(row["phone_type"]):
            phone = str(row["phone_type"]).strip()
        records.append({
            "id": int(i),
            "image_name": str(row["image_name"]),
            "period": str(row.get("period", "day")),
            "time_str": str(row.get("time_str", "unknown")),
            "phone": phone,
            "true_lat": float(row["latitude"]),
            "true_lon": float(row["longitude"]),
            "pred_lat": float(row["pred_lat"]),
            "pred_lon": float(row["pred_lon"]),
            "error_m": round(err, 2),
            "bucket": bucket,
            "rel_img": _relative_image_url(str(row["image_path"]), run_dir),
            "srv_img": "/__images__/" + quote(str(row["image_name"])),
        })

    train_points = [
        {
            "lat": float(r["latitude"]),
            "lon": float(r["longitude"]),
            "name": str(r["image_name"]),
            "period": str(r.get("period", "day")),
            "time_str": str(r.get("time_str", "unknown")),
        }
        for _, r in train_df.iterrows()
    ]

    all_lons = (
        [r["true_lon"] for r in records]
        + [r["pred_lon"] for r in records]
        + [p["lon"] for p in train_points]
    )
    all_lats = (
        [r["true_lat"] for r in records]
        + [r["pred_lat"] for r in records]
        + [p["lat"] for p in train_points]
    )
    bounds = [[min(all_lons), min(all_lats)], [max(all_lons), max(all_lats)]]
    if bounds[0] == bounds[1]:
        lon, lat = bounds[0]
        bounds = [[lon - 0.0001, lat - 0.0001], [lon + 0.0001, lat + 0.0001]]

    meta = {
        "run_name": run_dir.name,
        "strategy": summary["strategy"],
        "split": summary["split"].upper(),
        "epoch": summary["epoch"],
        "count": summary["count"],
    }

    template = '''<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Predictions Map — __RUN_TITLE__</title>
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/maplibre-gl@5.6.2/dist/maplibre-gl.css">
<script src="https://cdn.jsdelivr.net/npm/maplibre-gl@5.6.2/dist/maplibre-gl.js"></script>
<style>
html, body, #map { height: 100%; width: 100%; margin: 0; font-family: system-ui, -apple-system, Arial, sans-serif; }
#panel {
  position: absolute; z-index: 2; top: 12px; left: 12px; width: 335px; max-height: calc(100vh - 36px);
  overflow-y: auto; background: rgba(255,255,255,0.96); padding: 14px 16px; border-radius: 10px;
  box-shadow: 0 2px 12px rgba(0,0,0,0.18); font-size: 13px; color: #1f2937;
}
#panel h3 { margin: 0 0 4px 0; font-size: 15px; }
.sub { color: #6b7280; font-size: 12px; margin-bottom: 10px; }
.stats { display: grid; grid-template-columns: repeat(3, 1fr); gap: 6px; margin-bottom: 12px; }
.stat-box { background: #f3f4f6; padding: 6px 8px; border-radius: 6px; text-align: center; }
.stat-box .val { font-weight: 700; font-size: 14px; display: block; }
.stat-box .lbl { font-size: 11px; color: #6b7280; }
.section-title { font-weight: 700; margin: 10px 0 6px; font-size: 12px; text-transform: uppercase; color: #4b5563; }
label.layer-toggle { display: flex; align-items: center; gap: 7px; margin: 5px 0; cursor: pointer; font-weight: 500; }
.dot { width: 10px; height: 10px; border-radius: 50%; display: inline-block; flex-shrink: 0; }
#worst-list { list-style: none; padding: 0; margin: 4px 0 0; }
#worst-list li {
  display: flex; justify-content: space-between; padding: 5px 7px; border-radius: 5px;
  cursor: pointer; font-size: 12px; border-bottom: 1px solid #f1f5f9;
}
#worst-list li:hover { background: #fee2e2; }
.err-badge { font-weight: 700; color: #b91c1c; flex-shrink: 0; margin-left: 6px; }
.popup-card { font-size: 12.5px; line-height: 1.45; min-width: 225px; }
.popup-card img { width: 100%; max-height: 180px; object-fit: cover; border-radius: 6px; margin-bottom: 6px; background: #e5e7eb; }
#status { font-size: 12px; color: #6b7280; margin-top: 6px; }
</style>
</head>
<body>
<div id="map"></div>
<div id="panel">
  <h3 id="run-title"></h3>
  <div class="sub" id="run-sub"></div>
  <div class="stats" id="stats-grid"></div>
  <div class="section-title">Time of Day</div>
  <div id="period-layers"></div>
  <div class="section-title">Error Layers (True ● → Predicted ×)</div>
  <div id="layers"></div>
  <div class="section-title">Train Coverage Background</div>
  <div id="train-layers"></div>
  <div class="section-title">Top 10 Largest Errors (Click to fly)</div>
  <ul id="worst-list"></ul>
  <div id="status">Loading campus street map…</div>
</div>
<script>
const records = __RECORDS__;
const trainPoints = __TRAIN_POINTS__;
const bounds = __BOUNDS__;
const meta = __META__;

const PERIODS = [
  {key: 'day',   icon: '☀️', label: 'Day (05:00 – 17:00)',   color: '#f59e0b', trainColor: '#3b82f6'},
  {key: 'night', icon: '🌙', label: 'Night (17:00 – 05:00)', color: '#4f46e5', trainColor: '#7c3aed'}
];

const BUCKETS = [
  {key: 'good',   label: '≤ 10 m (Accurate)',   color: '#16a34a'},
  {key: 'medium', label: '10 – 25 m (Moderate)', color: '#ea580c'},
  {key: 'bad',    label: '> 25 m (Large Error)', color: '#dc2626'}
];

const activePeriods = new Set(['day', 'night']);
const activeBuckets = new Set(['good', 'medium', 'bad']);
const activeTrainPeriods = new Set(['day', 'night']);

document.getElementById('run-title').textContent = meta.run_name;
const statusEl = document.getElementById('status');
let activePopup = null;

function percentile(sorted, q) {
  if (!sorted.length) return 0;
  const idx = q * (sorted.length - 1);
  const lo = Math.floor(idx), hi = Math.ceil(idx);
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (idx - lo);
}

function computeStats(subset) {
  if (!subset.length) {
    return {count: 0, mean: '—', median: '—', p90: '—', a5: '—', a10: '—', a25: '—'};
  }
  const errs = subset.map(r => r.error_m).sort((a, b) => a - b);
  const n = errs.length;
  const sum = errs.reduce((acc, v) => acc + v, 0);
  const pct = thr => ((errs.filter(e => e <= thr).length / n) * 100).toFixed(1) + '%';
  return {
    count: n,
    mean: (sum / n).toFixed(2) + ' m',
    median: percentile(errs, 0.5).toFixed(2) + ' m',
    p90: percentile(errs, 0.9).toFixed(2) + ' m',
    a5: pct(5.0),
    a10: pct(10.0),
    a25: pct(25.0)
  };
}

function imgUrlFor(rec) {
  return window.location.protocol.startsWith('http') ? rec.srv_img : rec.rel_img;
}

function openRecordPopup(map, rec) {
  if (activePopup) activePopup.remove();
  const color = rec.bucket === 'good' ? '#16a34a' : (rec.bucket === 'medium' ? '#ea580c' : '#dc2626');
  const pBadge = rec.period === 'night' ? '🌙 Night' : '☀️ Day';
  const phoneLine = rec.phone ? `<br>Phone: ${rec.phone}` : '';
  const html = `
    <div class="popup-card">
      <img src="${imgUrlFor(rec)}" onerror="this.onerror=null;this.src='${rec.rel_img}';" alt="${rec.image_name}">
      <div><strong>${rec.image_name}</strong></div>
      <div>Error: <strong style="color:${color}">${rec.error_m.toFixed(1)} m</strong></div>
      <div style="color:#4b5563;font-size:11.5px;">
        Time: ${rec.time_str} (${pBadge})${phoneLine}<br>
        True: ${rec.true_lat.toFixed(6)}, ${rec.true_lon.toFixed(6)}<br>
        Pred: ${rec.pred_lat.toFixed(6)}, ${rec.pred_lon.toFixed(6)}
      </div>
    </div>`;
  activePopup = new maplibregl.Popup({maxWidth: '265px'})
    .setLngLat([rec.true_lon, rec.true_lat])
    .setHTML(html)
    .addTo(map);
}

try {
  const map = new maplibregl.Map({
    container: 'map',
    style: 'https://tiles.openfreemap.org/styles/liberty',
    bounds: bounds,
    fitBoundsOptions: {padding: 70, maxZoom: 19},
    maxZoom: 22,
    pitchWithRotate: false,
    dragRotate: false
  });
  map.addControl(new maplibregl.NavigationControl({showCompass: false}), 'top-right');
  map.addControl(new maplibregl.ScaleControl({unit: 'metric'}), 'bottom-right');

  map.on('load', () => {
    statusEl.textContent = '';

    // Train background sources & layers (Day & Night separately)
    for (const p of PERIODS) {
      const srcId = `train_bg_${p.key}`;
      const pts = trainPoints.filter(t => t.period === p.key);
      map.addSource(srcId, {
        type: 'geojson',
        data: {
          type: 'FeatureCollection',
          features: pts.map(t => ({
            type: 'Feature',
            geometry: {type: 'Point', coordinates: [t.lon, t.lat]},
            properties: {name: t.name, time_str: t.time_str}
          }))
        }
      });
      map.addLayer({
        id: `${srcId}_layer`, type: 'circle', source: srcId,
        paint: {'circle-radius': 3.5, 'circle-color': p.trainColor, 'circle-opacity': 0.4}
      });
    }

    // Prediction sources & layers per error bucket
    for (const b of BUCKETS) {
      const lineSrc = `lines_${b.key}`;
      const trueSrc = `true_${b.key}`;
      const predSrc = `pred_${b.key}`;

      map.addSource(lineSrc, {type: 'geojson', data: {type: 'FeatureCollection', features: []}});
      map.addSource(trueSrc, {type: 'geojson', data: {type: 'FeatureCollection', features: []}});
      map.addSource(predSrc, {type: 'geojson', data: {type: 'FeatureCollection', features: []}});

      map.addLayer({
        id: `${lineSrc}_l`, type: 'line', source: lineSrc,
        paint: {'line-color': b.color, 'line-width': 2.2, 'line-opacity': 0.8}
      });
      map.addLayer({
        id: `${predSrc}_l`, type: 'circle', source: predSrc,
        paint: {'circle-radius': 3.5, 'circle-color': '#111827', 'circle-stroke-color': b.color, 'circle-stroke-width': 1.5}
      });
      map.addLayer({
        id: `${trueSrc}_l`, type: 'circle', source: trueSrc,
        paint: {'circle-radius': 6, 'circle-color': b.color, 'circle-stroke-color': '#ffffff', 'circle-stroke-width': 1.5}
      });

      map.on('mouseenter', `${trueSrc}_l`, () => { map.getCanvas().style.cursor = 'pointer'; });
      map.on('mouseleave', `${trueSrc}_l`, () => { map.getCanvas().style.cursor = ''; });
      map.on('click', `${trueSrc}_l`, e => {
        const rec = records[e.features[0].properties.id];
        if (rec) openRecordPopup(map, rec);
      });
    }

    const bucketSpans = {};

    // Build Time of Day checkboxes
    const periodDiv = document.getElementById('period-layers');
    for (const p of PERIODS) {
      const pSubset = records.filter(r => r.period === p.key);
      const pStats = computeStats(pSubset);
      const lbl = document.createElement('label');
      lbl.className = 'layer-toggle';
      const cb = document.createElement('input');
      cb.type = 'checkbox'; cb.checked = true;
      cb.addEventListener('change', () => {
        if (cb.checked) activePeriods.add(p.key); else activePeriods.delete(p.key);
        refreshMapAndStats();
      });
      const dot = document.createElement('span');
      dot.className = 'dot'; dot.style.background = p.color;
      const summaryTxt = pSubset.length ? `${pSubset.length} · mean ${pStats.mean}` : '0';
      lbl.append(cb, dot, ` ${p.icon} ${p.label} (${summaryTxt})`);
      periodDiv.append(lbl);
    }

    // Build Error Bucket checkboxes
    const layersDiv = document.getElementById('layers');
    for (const b of BUCKETS) {
      const lbl = document.createElement('label');
      lbl.className = 'layer-toggle';
      const cb = document.createElement('input');
      cb.type = 'checkbox'; cb.checked = true;
      cb.addEventListener('change', () => {
        if (cb.checked) activeBuckets.add(b.key); else activeBuckets.delete(b.key);
        refreshMapAndStats();
      });
      const dot = document.createElement('span');
      dot.className = 'dot'; dot.style.background = b.color;
      const txtSpan = document.createElement('span');
      bucketSpans[b.key] = txtSpan;
      lbl.append(cb, dot, txtSpan);
      layersDiv.append(lbl);
    }

    // Build Train Coverage Day/Night checkboxes
    const trainDiv = document.getElementById('train-layers');
    for (const p of PERIODS) {
      const pts = trainPoints.filter(t => t.period === p.key);
      const lbl = document.createElement('label');
      lbl.className = 'layer-toggle';
      const cb = document.createElement('input');
      cb.type = 'checkbox'; cb.checked = true;
      cb.addEventListener('change', () => {
        if (cb.checked) activeTrainPeriods.add(p.key); else activeTrainPeriods.delete(p.key);
        refreshTrainLayers();
      });
      const dot = document.createElement('span');
      dot.className = 'dot'; dot.style.background = p.trainColor; dot.style.opacity = '0.65';
      lbl.append(cb, dot, ` ${p.icon} Train ${p.key === 'day' ? 'Day' : 'Night'} (${pts.length})`);
      trainDiv.append(lbl);
    }

    function refreshTrainLayers() {
      for (const p of PERIODS) {
        const show = activeTrainPeriods.has(p.key) && activePeriods.has(p.key);
        map.setLayoutProperty(`train_bg_${p.key}_layer`, 'visibility', show ? 'visible' : 'none');
      }
    }

    function refreshMapAndStats() {
      const periodRecords = records.filter(r => activePeriods.has(r.period));
      const st = computeStats(periodRecords);

      document.getElementById('run-sub').textContent =
        `Strategy: ${meta.strategy} | Split: ${meta.split} (${st.count}/${meta.count}) | Epoch: ${meta.epoch}`;
      document.getElementById('stats-grid').innerHTML = [
        ['Mean', st.mean], ['Median', st.median], ['P90', st.p90],
        ['≤ 5m', st.a5], ['≤ 10m', st.a10], ['≤ 25m', st.a25]
      ].map(([l, v]) => `<div class="stat-box"><span class="val">${v}</span><span class="lbl">${l}</span></div>`).join('');

      for (const b of BUCKETS) {
        const periodBucket = periodRecords.filter(r => r.bucket === b.key);
        bucketSpans[b.key].textContent = ` ${b.label} (${periodBucket.length})`;
        const visible = activeBuckets.has(b.key) ? periodBucket : [];

        map.getSource(`lines_${b.key}`).setData({
          type: 'FeatureCollection',
          features: visible.map(r => ({
            type: 'Feature',
            geometry: {type: 'LineString', coordinates: [[r.true_lon, r.true_lat], [r.pred_lon, r.pred_lat]]},
            properties: {id: r.id}
          }))
        });
        map.getSource(`true_${b.key}`).setData({
          type: 'FeatureCollection',
          features: visible.map(r => ({
            type: 'Feature',
            geometry: {type: 'Point', coordinates: [r.true_lon, r.true_lat]},
            properties: {id: r.id}
          }))
        });
        map.getSource(`pred_${b.key}`).setData({
          type: 'FeatureCollection',
          features: visible.map(r => ({
            type: 'Feature',
            geometry: {type: 'Point', coordinates: [r.pred_lon, r.pred_lat]},
            properties: {id: r.id}
          }))
        });
      }

      refreshTrainLayers();

      const visibleAll = periodRecords.filter(r => activeBuckets.has(r.bucket));
      const worstList = document.getElementById('worst-list');
      worstList.innerHTML = '';
      [...visibleAll].sort((a, b) => b.error_m - a.error_m).slice(0, 10).forEach((rec, idx) => {
        const li = document.createElement('li');
        const icon = rec.period === 'night' ? '🌙' : '☀️';
        li.innerHTML = `<span>#${idx + 1} ${icon} ${rec.image_name}</span><span class="err-badge">${rec.error_m.toFixed(1)} m</span>`;
        li.addEventListener('click', () => {
          map.flyTo({center: [rec.true_lon, rec.true_lat], zoom: 19});
          openRecordPopup(map, rec);
        });
        worstList.append(li);
      });
    }

    refreshMapAndStats();
  });
} catch (err) {
  statusEl.textContent = 'Failed to initialize map. Check your internet connection.';
  console.error(err);
}
</script>
</body>
</html>'''

    def _safe_json(obj):
        return json.dumps(obj, allow_nan=False).replace("</", "<\\/")

    html = (
        template.replace("__RUN_TITLE__", meta["run_name"])
        .replace("__RECORDS__", _safe_json(records))
        .replace("__TRAIN_POINTS__", _safe_json(train_points))
        .replace("__BOUNDS__", _safe_json(bounds))
        .replace("__META__", _safe_json(meta))
    )
    out_path = run_dir / f"predictions_map_{summary['split']}.html"
    out_path.write_text(html, encoding="utf-8")
    print(f"Saved: {out_path}")
    return out_path


class _MapRequestHandler(SimpleHTTPRequestHandler):
    """Serves the run directory and maps `/__images__/<name>` to `config.IMAGES_DIR`."""

    def translate_path(self, path: str) -> str:
        clean = path.split("?", 1)[0].split("#", 1)[0]
        if clean.startswith("/__images__/"):
            img_name = Path(unquote(clean[len("/__images__/"):])).name
            return str(config.IMAGES_DIR / img_name)
        return super().translate_path(path)


class _MapHTTPServer(ThreadingHTTPServer):
    daemon_threads = True


def serve_map(html_path: Path):
    handler = partial(_MapRequestHandler, directory=str(html_path.parent))
    with _MapHTTPServer(("127.0.0.1", 0), handler) as server:
        url = f"http://127.0.0.1:{server.server_port}/{quote(html_path.name)}"
        print(f"\nOpening interactive predictions map:\n  {url}")
        print("Keep this terminal open while viewing the map. Press Ctrl+C to stop.", flush=True)
        webbrowser.open(url)
        try:
            server.serve_forever(poll_interval=0.2)
        except KeyboardInterrupt:
            print("\nMap server stopped.")


# ==================== CLI Entry Point ====================

def main(argv=None):
    parser = argparse.ArgumentParser(description="Visualize a trained geolocation run.")
    parser.add_argument(
        "-r", "--run", nargs="+", default=None,
        help="One or more run folders (defaults to the most recent run in runs/).",
    )
    parser.add_argument(
        "--split", choices=("val", "test", "train"), default="val",
        help="Dataset split to visualize predictions on (default: val).",
    )
    parser.add_argument("--checkpoint", default="best.pt", help="Checkpoint file inside run dir (default: best.pt).")
    parser.add_argument("--device", default="auto", help="Device for inference: auto | cpu | cuda | mps.")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--no-eval", action="store_true", help="Only plot metrics.csv curves without running checkpoint inference.")
    parser.add_argument("--serve", action="store_true", help="Serve and open the interactive campus predictions map in your browser.")
    args = parser.parse_args(argv)

    run_dirs = [resolve_run_dir(r) for r in args.run] if args.run else [resolve_run_dir(None)]
    for run_dir in run_dirs:
        print(f"\n=== Visualizing run: {run_dir.name} ===")
        plot_training_curves(run_dir)

    primary_run = run_dirs[-1]
    if len(run_dirs) >= 2:
        plot_runs_comparison(run_dirs, primary_run)

    if args.no_eval:
        return

    pred_df, train_df, summary = run_checkpoint_predictions(
        run_dir=primary_run,
        split_name=args.split,
        checkpoint_name=args.checkpoint,
        device_name=args.device,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )
    print(
        f"{summary['split'].upper()} ({summary['checkpoint']}, ep={summary['epoch']}): "
        f"mean={summary['mean_m']:.1f}m  median={summary['median_m']:.1f}m  "
        f"p90={summary['p90_m']:.1f}m  acc_10m={summary['acc_10m']*100:.1f}%  acc_25m={summary['acc_25m']*100:.1f}%"
    )
    for period_key, label in (("day", "DAY  "), ("night", "NIGHT")):
        sub = pred_df[pred_df["period"] == period_key]
        if not sub.empty:
            pm = compute_gps_metrics(
                sub["latitude"].values,
                sub["longitude"].values,
                sub["pred_lat"].values,
                sub["pred_lon"].values,
            )
            print(
                f"  {label} (n={len(sub):3d}): mean={pm['mean_m']:.1f}m  "
                f"median={pm['median_m']:.1f}m  p90={pm['p90_m']:.1f}m  "
                f"acc_10m={pm['acc_10m']*100:.1f}%  acc_25m={pm['acc_25m']*100:.1f}%"
            )
    plot_error_distribution(pred_df, summary, primary_run)
    plot_best_worst_examples(pred_df, summary, primary_run)
    html_path = create_predictions_map(pred_df, train_df, summary, primary_run)

    if args.serve:
        serve_map(html_path)
    else:
        print(f"\nTip: add `--serve` to open {html_path.name} interactively in your browser.")


if __name__ == "__main__":
    main()
