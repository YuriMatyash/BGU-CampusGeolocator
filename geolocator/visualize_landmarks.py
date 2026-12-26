"""Visualize High-Frequency Detail Maps and Multi-Landmark Spatial Attention slots.

Generates two identical-layout diagnostic figures inside the run directory:
1. `landmark_attention_val.png`     — best/accurate Day & Night validation predictions.
2. `landmark_attention_bad_val.png` — 5 representative bad predictions sampled from errors
   above `--bad-threshold-m` (default: 30 m), falling back to the 5 worst predictions overall
   when fewer than 5 (or zero) images exceed 30 m.

Usage:
    python -m geolocator.visualize_landmarks
    python -m geolocator.visualize_landmarks --run runs/<run_folder>
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import torch
import torch.nn.functional as F

from geolocator import config
from geolocator.data.dataset import ensure_image_cache, load_dataset_table
from geolocator.evaluate import EARTH_RADIUS_M, haversine_m
from geolocator.strategies import build_strategy
from geolocator.train import pick_device, seed_everything
from geolocator.visualize_run import classify_day_night, resolve_run_dir


def _select_bad_indices(
    val_sub: pd.DataFrame,
    num_bad: int = 5,
    threshold_m: float = 30.0,
    seed: int = 42,
) -> list[int]:
    """Sample `num_bad` representative indices with error > `threshold_m` (or top-k worst fallback)."""
    k = min(max(1, int(num_bad)), len(val_sub))
    if k == 0:
        return []

    over_thr = val_sub[val_sub["err_m"] > float(threshold_m)]
    if len(over_thr) <= k:
        # Includes the case where ALL images have error <= 30 m -> take the 5 worst overall
        return list(val_sub.nlargest(k, "err_m").index)

    # Prefer distinct 5x5m standing spots first so the 5 rows don't repeat one burst spot
    lats = over_thr["latitude"].to_numpy(dtype=np.float64)
    lons = over_thr["longitude"].to_numpy(dtype=np.float64)
    lat0 = float(np.mean(lats))
    east_m = EARTH_RADIUS_M * np.radians(lons - float(np.min(lons))) * np.cos(np.radians(lat0))
    north_m = EARTH_RADIUS_M * np.radians(lats - float(np.min(lats)))
    gx = np.floor(east_m / 5.0).astype(np.int64)
    gy = np.floor(north_m / 5.0).astype(np.int64)

    spot_groups: dict[tuple[int, int], list[int]] = {}
    for df_idx, key in zip(over_thr.index.tolist(), zip(gx.tolist(), gy.tolist())):
        spot_groups.setdefault(key, []).append(int(df_idx))

    rng = np.random.default_rng(seed)
    spot_keys = list(spot_groups.keys())
    shuffled_spots = [spot_keys[int(i)] for i in rng.permutation(len(spot_keys))]

    picked: list[int] = []
    for key in shuffled_spots:
        members = spot_groups[key]
        pick = members[int(rng.integers(0, len(members)))]
        picked.append(pick)
        if len(picked) >= k:
            break

    if len(picked) < k:
        remaining = [int(i) for i in over_thr.index.tolist() if int(i) not in set(picked)]
        extra_idx = rng.permutation(len(remaining))[: (k - len(picked))]
        picked.extend(remaining[int(i)] for i in extra_idx)

    # Order sampled bad examples from largest error to smallest for readability
    return sorted(picked, key=lambda idx: float(val_sub.loc[idx, "err_m"]), reverse=True)


def _render_landmark_grid(
    chosen_indices: list[int],
    val_sub: pd.DataFrame,
    imgs_t: torch.Tensor,
    strategy,
    device: torch.device,
    title: str,
    out_path: Path,
    title_color: str = "#111827",
) -> Path | None:
    if not chosen_indices:
        return None

    ncols = 5
    nrows = len(chosen_indices)
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.4 * ncols, 4.2 * nrows))
    if nrows == 1:
        axes = np.expand_dims(axes, axis=0)

    slot_colors = ["#ff3b30", "#00e5ff", "#ffea00", "#00e676", "#ff9100", "#d500f9"]
    img_h, img_w = strategy._input_hw()

    for row_i, idx in enumerate(chosen_indices):
        row = val_sub.loc[idx]
        with Image.open(row["image_path"]) as raw_im:
            pil_rgb = ImageOps.exif_transpose(raw_im).convert("RGB")
        disp_rgb = np.asarray(pil_rgb.resize((img_w, img_h)))
        x = imgs_t[idx : idx + 1].to(device)

        with torch.no_grad():
            out = strategy.model(x, return_attention=True)

        ax0 = axes[row_i, 0]
        ax0.imshow(disp_rgb)
        ax0.set_title(
            f"{row['period'].upper()} | Error: {row['err_m']:.1f} m\n{str(row['image_name'])[:22]}",
            fontsize=9.5,
            fontweight="bold",
            color=title_color,
        )
        ax0.axis("off")

        ax1 = axes[row_i, 1]
        if "hf_map" in out:
            hf_up = F.interpolate(out["hf_map"], size=(img_h, img_w), mode="bilinear", align_corners=False)
            ax1.imshow(hf_up[0, 0].cpu().numpy(), cmap="inferno")
            ax1.set_title("High-Freq Detail Map\n(Day/Night Invariant)", fontsize=9.5)
        else:
            comb = (out["attn_grid"][0] * out["slot_weights"][0].view(-1, 1, 1)).sum(dim=0, keepdim=True).unsqueeze(0)
            comb_up = F.interpolate(comb, size=(img_h, img_w), mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
            comb_norm = (comb_up - comb_up.min()) / (comb_up.max() - comb_up.min() + 1e-8)
            ax1.imshow(disp_rgb)
            ax1.imshow(comb_norm, cmap="inferno", alpha=0.55)
            ax1.set_title("Combined Landmark Heatmap\n(HF Branch Ablated)", fontsize=9.5)
        ax1.axis("off")

        attn_grid = out["attn_grid"][0]  # (M, Hp, Wp)
        slot_w = out["slot_weights"][0].cpu().numpy()  # (M,)
        geom = out["geom"][0].cpu().numpy()  # (M, 5 or 6)
        top_slots = np.argsort(-slot_w)[:3]

        for k_pos, slot_id in enumerate(top_slots):
            ax = axes[row_i, 2 + k_pos]
            amap = F.interpolate(
                attn_grid[slot_id : slot_id + 1].unsqueeze(0),
                size=(img_h, img_w),
                mode="bilinear",
                align_corners=False,
            )[0, 0].cpu().numpy()
            amap_norm = (amap - amap.min()) / (amap.max() - amap.min() + 1e-8)

            ax.imshow(disp_rgb)
            ax.imshow(amap_norm, cmap="jet", alpha=0.48)

            mu_u, mu_v, sig_u, sig_v = geom[slot_id, :4]
            cx = (mu_u + 1.0) * 0.5 * (img_w - 1)
            cy = (mu_v + 1.0) * 0.5 * (img_h - 1)
            col = slot_colors[int(slot_id) % len(slot_colors)]
            ax.scatter([cx], [cy], c=col, s=55, marker="+", linewidths=2.2)
            ell = Ellipse(
                (cx, cy),
                width=sig_u * img_w,
                height=sig_v * img_h,
                fill=False,
                edgecolor=col,
                linewidth=1.8,
                linestyle="--",
            )
            ax.add_patch(ell)
            ax.set_title(
                f"Landmark #{slot_id + 1} (w={slot_w[slot_id]:.2f})\n"
                f"u={mu_u:+.2f}, v={mu_v:+.2f}, scale={0.5 * (sig_u + sig_v):.2f}",
                fontsize=8.8,
            )
            ax.axis("off")

    fig.suptitle(title, fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")
    return out_path


def main():
    parser = argparse.ArgumentParser(description="Plot High-Freq & Landmark Spatial Attention maps.")
    parser.add_argument("--run", default=None, help="Run folder (defaults to latest run under runs/).")
    parser.add_argument("--num-samples", type=int, default=4, help="Number of accurate examples to plot.")
    parser.add_argument("--num-bad", type=int, default=5, help="Number of bad (>30m or worst) examples to plot.")
    parser.add_argument("--bad-threshold-m", type=float, default=30.0, help="Meter threshold for sampling bad cases.")
    args = parser.parse_args()

    run_dir = resolve_run_dir(args.run)
    ckpt_path = run_dir / "best.pt"
    if not ckpt_path.is_file():
        ckpt_path = run_dir / "last.pt"
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"No checkpoint found in {run_dir}")

    device = pick_device("auto")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    train_cfg = ckpt.get("config", {})
    strategy_name = ckpt["strategy_name"]
    strategy_args = dict(train_cfg.get("strategy_args", {}))
    strategy_args["pretrained"] = False
    seed = int(train_cfg.get("seed", 42))

    seed_everything(seed)
    df = load_dataset_table(config.resolve_gt_csv(), config.SPLITS_CSV)
    short_side = max(512, int(round(strategy_args.get("image_size", 336) * 1.25)))
    if (config.DATASET_DIR / f".cache_{short_side}").is_dir():
        df = ensure_image_cache(df, short_side=short_side)

    strategy = build_strategy(strategy_name, **strategy_args)
    state = ckpt.get("strategy_state", {})
    if isinstance(state, dict) and "split_mode" in state:
        strategy.split_mode = state["split_mode"]
        if "split_cell_m" in state:
            strategy.split_cell_m = float(state["split_cell_m"])
        if "val_per_cell" in state:
            strategy.val_per_cell = int(state["val_per_cell"])

    train_all = df[df["split"] == "train"].reset_index(drop=True)
    train_sub, val_sub = strategy.split_train_val(train_all)
    strategy.fit_metadata(train_sub)
    strategy.configure(device)
    strategy.load_state_dict(ckpt["strategy_state"])
    strategy.model.to(device).eval()

    eval_tf = strategy.build_transform(train=False)
    hours = val_sub["hour"] if "hour" in val_sub.columns else [None] * len(val_sub)
    periods = [classify_day_night(h, name)[0] for h, name in zip(hours, val_sub["image_name"])]
    val_sub = val_sub.copy()
    val_sub["period"] = periods

    imgs_t = torch.stack([
        eval_tf(ImageOps.exif_transpose(Image.open(p)).convert("RGB"))
        for p in val_sub["image_path"]
    ])
    pred_chunks = [
        strategy.predict_batch(imgs_t[start : start + 32], device)
        for start in range(0, len(imgs_t), 32)
    ]
    preds = np.concatenate(pred_chunks, axis=0)
    val_sub["err_m"] = haversine_m(
        val_sub["latitude"].values,
        val_sub["longitude"].values,
        preds[:, 0],
        preds[:, 1],
    )

    # 1. Accurate predictions figure (Day + Night)
    n_half = max(1, args.num_samples // 2)
    day_picks = val_sub[val_sub["period"] == "day"].nsmallest(n_half, "err_m")
    night_picks = val_sub[val_sub["period"] == "night"].nsmallest(args.num_samples - len(day_picks), "err_m")
    good_indices = (list(day_picks.index) + list(night_picks.index))[: args.num_samples]
    _render_landmark_grid(
        chosen_indices=good_indices,
        val_sub=val_sub,
        imgs_t=imgs_t,
        strategy=strategy,
        device=device,
        title=f"Multi-Landmark Triangulation (Best Predictions) — {run_dir.name}",
        out_path=run_dir / "landmark_attention_val.png",
        title_color="#1b7837",
    )

    # 2. Bad predictions figure (5 representative samples > 30m, or 5 worst overall fallback)
    bad_indices = _select_bad_indices(
        val_sub=val_sub,
        num_bad=args.num_bad,
        threshold_m=args.bad_threshold_m,
        seed=seed,
    )
    _render_landmark_grid(
        chosen_indices=bad_indices,
        val_sub=val_sub,
        imgs_t=imgs_t,
        strategy=strategy,
        device=device,
        title=f"Multi-Landmark Triangulation (Bad Predictions >{int(args.bad_threshold_m)}m / Worst) — {run_dir.name}",
        out_path=run_dir / "landmark_attention_bad_val.png",
        title_color="#c51b29",
    )


if __name__ == "__main__":
    main()
