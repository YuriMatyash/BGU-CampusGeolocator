"""Shared training runner skeleton.

    python -m geolocator.train --strategy <my_strategy>
    python -m geolocator.train --config configs/my_exp.json
    python -m geolocator.train --strategy <my_strategy> -o lr=3e-4 -o backbone=foo
    python -m geolocator.train --strategy <my_strategy> --skip-update --epochs 1 --max-batches 2

Flow:
  1. Sync dataset from Drive (`update_data`) & prepare official `dataset/` if needed
  2. Load `dataset/gt_extended.csv` (or `dataset/gt.csv`) + `splits.csv` (`train` / `val` / `test`)
  3. Instantiate the chosen `Strategy`, fit training-only metadata, build DataLoaders
  4. Run epoch loop, evaluate in meters (`mean_m`, `median_m`, `p90_m`, `acc_*`),
     log `metrics.csv`, save `last.pt` and `best.pt` under `runs/<timestamp>_<run_name>/`
  5. If `--test` is passed, reload `best.pt` and report final `test` metrics in `test_metrics.json`
"""
import argparse
import csv
import json
import random
import time
from dataclasses import asdict, dataclass, field, fields
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from geolocator import config
from geolocator.data.dataset import CampusDataset, ensure_image_cache, load_dataset_table
from geolocator.data.prepare_dataset import prepare_dataset
from geolocator.data.update_data import DriveSyncError, update_data
from geolocator.evaluate import compute_gps_metrics
from geolocator.strategies import STRATEGIES, build_strategy


# ==================== Runner Config ====================

@dataclass
class TrainConfig:
    run_name: str = "experiment"
    strategy: str = "template"
    batch_size: int = 32
    epochs: int = 20
    num_workers: int = 2
    seed: int = 42
    device: str = "auto"         # auto | cpu | cuda | mps
    splits_csv: str = ""         # empty -> repo root splits.csv
    skip_update: bool = False    # don't sync from Drive (offline work)
    cache_images: bool = True    # cache pre-resized images in dataset/.cache_* for fast training
    test: bool = False           # evaluate on the test split only when explicitly requested
    max_batches: int = 0         # >0: cap batches per epoch (smoke testing)
    strategy_args: dict = field(default_factory=dict)


def _parse_override_value(raw):
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return raw


def parse_config(argv=None):
    """Priority: CLI flags & `-o key=val` > `--config` JSON > TrainConfig defaults.

    Any unrecognized keys in the JSON config (or `-o key=val` overrides) are
    forwarded as `**strategy_args` to `Strategy.__init__`, so teammates can add
    strategy-specific hyperparameters without editing `train.py`.
    """
    parser = argparse.ArgumentParser(description="Train a campus geolocation strategy.")
    parser.add_argument("--config", help="JSON file with TrainConfig + strategy overrides.")
    parser.add_argument(
        "-o", "--opt", action="append", default=[], metavar="KEY=VALUE",
        help="Strategy hyperparameter override (repeatable, e.g. -o lr=3e-4).",
    )
    runner_fields = {f.name: f for f in fields(TrainConfig) if f.name != "strategy_args"}
    for name, f in runner_fields.items():
        flag = "--" + name.replace("_", "-")
        if f.type is bool:
            parser.add_argument(flag, action=argparse.BooleanOptionalAction, default=None)
        else:
            parser.add_argument(flag, type=f.type, default=None)

    parsed = vars(parser.parse_args(argv))
    config_path = parsed.pop("config")
    cli_opts = parsed.pop("opt")

    runner_values = {}
    strategy_args = {}

    if config_path:
        with open(config_path, encoding="utf-8") as file:
            raw_cfg = json.load(file)
        if isinstance(raw_cfg.get("strategy_args"), dict):
            strategy_args.update(raw_cfg.pop("strategy_args"))
        for k, v in raw_cfg.items():
            if k in runner_fields:
                runner_values[k] = v
            else:
                strategy_args[k] = v

    for k, v in parsed.items():
        if v is not None:
            runner_values[k] = v

    for item in cli_opts:
        if "=" not in item:
            parser.error(f"Expected KEY=VALUE for -o/--opt, got {item!r}")
        k, v = item.split("=", 1)
        k, v = k.strip(), _parse_override_value(v.strip())
        if k in runner_fields:
            runner_values[k] = v
        else:
            strategy_args[k] = v

    cfg = TrainConfig(**runner_values, strategy_args=strategy_args)
    if cfg.strategy not in STRATEGIES:
        parser.error(f"--strategy must be one of: {', '.join(sorted(STRATEGIES))}")
    return cfg


# ==================== Setup helpers ====================

def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def pick_device(name):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def make_run_dir(run_name):
    run_dir = config.RUNS_DIR / f"{datetime.now():%Y%m%d_%H%M%S}_{run_name}"
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


# ==================== Data ====================

def prepare_data(cfg):
    """Sync from Drive (unless skipped) and load gt_extended.csv (or gt.csv) + splits.csv."""
    downloaded = 0
    official_remote = False
    if cfg.skip_update:
        print("Skipping Drive sync (--skip-update).")
    else:
        try:
            sync_info = update_data()
            downloaded = sync_info["downloaded"]
            official_remote = sync_info.get("official_remote", False)
        except (DriveSyncError, OSError) as e:
            if not config.DATASET_DIR.is_dir() and not config.RAW_DATASET_DIR.is_dir():
                raise
            print(f"Warning: Drive sync failed, using existing local data.\n  {e}")

    splits_path = Path(cfg.splits_csv) if cfg.splits_csv else config.SPLITS_CSV
    if not official_remote and config.RAW_DATASET_DIR.is_dir() and (
        downloaded
        or not config.GT_CSV.is_file()
        or not config.GT_EXTENDED_CSV.is_file()
        or not splits_path.is_file()
    ):
        prepare_dataset(
            raw_dir=config.RAW_DATASET_DIR,
            out_dir=config.DATASET_DIR,
            splits_path=splits_path,
            seed=cfg.seed,
        )

    return load_dataset_table(config.resolve_gt_csv(), splits_path)


def build_dataloaders(cfg, df, strategy):
    if cfg.cache_images:
        short_side = max(512, int(round(getattr(strategy, "image_size", 224) * 1.25)))
        df = ensure_image_cache(df, short_side=short_side)

    splits = {s: df[df["split"] == s].reset_index(drop=True) for s in ("train", "val", "test")}
    if len(splits["val"]) == 0:
        train_sub, val_sub = strategy.split_train_val(splits["train"])
        splits["train"] = train_sub.reset_index(drop=True)
        splits["val"] = val_sub.reset_index(drop=True)
    if len(splits["train"]) == 0:
        raise RuntimeError("No training images found - check gt.csv and splits.csv.")

    strategy.fit_metadata(splits["train"])
    train_tf = strategy.build_transform(train=True)
    eval_tf = strategy.build_transform(train=False)

    def make_loader(split_df, transform, train):
        ds = CampusDataset(split_df, transform=transform)
        sampler = strategy.build_train_sampler(split_df) if train else None
        return DataLoader(
            ds,
            batch_size=cfg.batch_size,
            shuffle=(train and sampler is None),
            sampler=sampler,
            num_workers=cfg.num_workers,
            pin_memory=torch.cuda.is_available(),
            persistent_workers=cfg.num_workers > 0,
            drop_last=train and len(ds) > cfg.batch_size,
        )

    loaders = {"train": make_loader(splits["train"], train_tf, True)}
    if len(splits["val"]):
        loaders["val"] = make_loader(splits["val"], eval_tf, False)
    if cfg.test and len(splits["test"]):
        loaders["test"] = make_loader(splits["test"], eval_tf, False)
    print("Split sizes: " + ", ".join(f"{k}={len(v.dataset)}" for k, v in loaders.items()))
    return loaders


# ==================== Train / Eval ====================

def train_one_epoch(strategy, loader, device, max_batches=0):
    totals = {}
    count = 0
    for i, (images, gps_targets, _) in enumerate(loader):
        if max_batches and i >= max_batches:
            break
        batch_size = len(gps_targets)
        step_metrics = strategy.train_step(images, gps_targets, device)
        for k, v in step_metrics.items():
            totals[k] = totals.get(k, 0.0) + float(v) * batch_size
        count += batch_size
    return {k: v / max(count, 1) for k, v in totals.items()}


@torch.no_grad()
def evaluate_split(strategy, loader, device, max_batches=0):
    preds = []
    indices = []
    for i, (images, _, idx) in enumerate(loader):
        if max_batches and i >= max_batches:
            break
        batch_pred = np.asarray(strategy.predict_batch(images, device), dtype=np.float32)
        if batch_pred.ndim != 2 or batch_pred.shape[1] != 2:
            raise ValueError(
                f"Strategy.predict_batch must return shape (B, 2) [lat, lon], got {batch_pred.shape}"
            )
        preds.append(batch_pred)
        indices.append(idx.numpy())

    preds = np.concatenate(preds, axis=0)
    subset = loader.dataset.df.iloc[np.concatenate(indices)]
    return compute_gps_metrics(
        subset["latitude"].values,
        subset["longitude"].values,
        preds[:, 0],
        preds[:, 1],
    )


def save_checkpoint(path, strategy, epoch, cfg, metrics):
    torch.save({
        "strategy_name": cfg.strategy,
        "strategy_state": strategy.state_dict(),
        "epoch": epoch,
        "config": asdict(cfg),
        "metrics": metrics,
    }, path)


class MetricsLogger:
    """Prints one line per epoch and appends it to runs/<run>/metrics.csv."""

    def __init__(self, path):
        self.path, self.writer, self.file = path, None, None

    def log(self, row):
        print("  ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
                        for k, v in row.items()))
        if self.writer is None:
            self.file = self.path.open("w", newline="", encoding="utf-8")
            self.writer = csv.DictWriter(self.file, fieldnames=list(row))
            self.writer.writeheader()
        self.writer.writerow(row)
        self.file.flush()

    def close(self):
        if self.file:
            self.file.close()


# ==================== Main ====================

def run_training(cfg):
    seed_everything(cfg.seed)
    device = pick_device(cfg.device)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    df = prepare_data(cfg)
    strategy = build_strategy(cfg.strategy, **cfg.strategy_args)
    strategy.total_epochs = cfg.epochs
    loaders = build_dataloaders(cfg, df, strategy)
    strategy.configure(device)

    run_dir = make_run_dir(cfg.run_name)
    (run_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")
    logger = MetricsLogger(run_dir / "metrics.csv")
    print(f"Run dir: {run_dir}\nDevice: {device}  Strategy: {cfg.strategy}")

    best_score = float("inf")
    try:
        for epoch in range(1, cfg.epochs + 1):
            start = time.time()
            row = {"epoch": epoch}
            train_metrics = train_one_epoch(strategy, loaders["train"], device, cfg.max_batches)
            row.update({f"train_{k}": v for k, v in train_metrics.items()})
            if "val" in loaders:
                val_metrics = evaluate_split(strategy, loaders["val"], device, cfg.max_batches)
                row.update({f"val_{k}": v for k, v in val_metrics.items()})
            strategy.on_epoch_end(epoch, row)
            row["time_s"] = round(time.time() - start, 1)
            logger.log(row)

            save_checkpoint(run_dir / "last.pt", strategy, epoch, cfg, row)
            score = row.get("val_mean_m", next(iter(train_metrics.values()), float("inf")))
            if score < best_score:
                best_score = score
                save_checkpoint(run_dir / "best.pt", strategy, epoch, cfg, row)
    except KeyboardInterrupt:
        print("\nInterrupted - last.pt / best.pt hold the latest saved state.")
    finally:
        logger.close()

    if cfg.test and "test" in loaders and (run_dir / "best.pt").is_file():
        ckpt = torch.load(run_dir / "best.pt", map_location=device)
        strategy.load_state_dict(ckpt["strategy_state"])
        test = evaluate_split(strategy, loaders["test"], device, cfg.max_batches)
        print(
            f"Test (best checkpoint): mean={test['mean_m']:.1f} m  "
            f"median={test['median_m']:.1f} m  p90={test['p90_m']:.1f} m"
        )
        (run_dir / "test_metrics.json").write_text(json.dumps(test, indent=2), encoding="utf-8")

    return run_dir


def main():
    run_training(parse_config())


if __name__ == "__main__":
    main()
