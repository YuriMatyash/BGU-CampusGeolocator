# Use "python visualize_dataset.py --serve" to view the dataset coverage in a web browser.

from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np


# ==================== Configuration ====================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_PATH = PROJECT_ROOT / "dataset"
CSV_PATH = DATASET_PATH / "coordinates.csv"

EARTH_RADIUS = 6_371_000
COLORS = {"train": "blue", "test": "red"}
PADDING = 5
DOT_SIZE = 20
DOT_ALPHA = 0.6


# ==================== Load CSV ====================

def load_coordinates():
    if not CSV_PATH.is_file():
        raise FileNotFoundError(
            f"Missing CSV: {CSV_PATH}\nRun util_dataset_csv.py first."
        )

    df = pd.read_csv(CSV_PATH)
    required = {"image_name", "X", "Y", "train"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing CSV columns: {', '.join(sorted(missing))}")

    if df.empty:
        raise ValueError("coordinates.csv contains no images.")

    # The CSV generator stores longitude in X and latitude in Y.
    df = df.rename(columns={"X": "longitude", "Y": "latitude"})
    for column in ("longitude", "latitude", "train"):
        df[column] = pd.to_numeric(df[column], errors="coerce")

    valid = (
        df["longitude"].between(-180, 180)
        & df["latitude"].between(-90, 90)
        & df["train"].isin([0, 1])
    )
    if not valid.all():
        # Account for the CSV header when reporting row numbers.
        rows = (df.index[~valid] + 2).tolist()
        raise ValueError(f"Invalid coordinates or train labels in CSV rows: {rows}")

    # 1 = training, 0 = testing.
    df["split"] = df["train"].map({1: "train", 0: "test"})
    return df


# ==================== Dataset Summary ====================

def print_summary(df):
    print("\n========== Dataset Summary ==========")
    for split in ("train", "test"):
        subset = df[df["split"] == split]
        unique_locations = subset[["latitude", "longitude"]].drop_duplicates().shape[0]
        print(f"\n{split.capitalize()}:")
        print(f"  Images: {len(subset)}")
        print(f"  Unique GPS locations: {unique_locations}")

    print(f"\nTotal images: {len(df)}")


# ==================== Coordinate Conversion ====================

def convert_to_meters(df):
    # Use a shared origin for both splits, at the southwest corner.
    lat0 = df["latitude"].mean()
    min_lat = df["latitude"].min()
    min_lon = df["longitude"].min()

    df["x"] = (
        EARTH_RADIUS
        * np.radians(df["longitude"] - min_lon)
        * np.cos(np.radians(lat0))
    )
    df["y"] = EARTH_RADIUS * np.radians(df["latitude"] - min_lat)
    return df


# ==================== Scatter Plot ====================

def plot_coverage(df, splits, title, filename):
    # Keep the same limits and scale across all three plots.
    x_limits = (-PADDING, df["x"].max() + PADDING)
    y_limits = (-PADDING, df["y"].max() + PADDING)
    map_width = x_limits[1] - x_limits[0]
    map_height = y_limits[1] - y_limits[0]

    fig_width = 14
    fig_height = max(3, min(14, fig_width * map_height / map_width + 1))
    fig, ax = plt.subplots(figsize=(fig_width, fig_height))
    total_images = 0

    for split in splits:
        subset = df[df["split"] == split]
        total_images += len(subset)
        ax.scatter(
            subset["x"],
            subset["y"],
            color=COLORS[split],
            s=DOT_SIZE,
            alpha=DOT_ALPHA,
            edgecolors="none",
            label=f"{split.capitalize()} ({len(subset)} images)"
        )

    ax.set_title(f"{title} - {total_images} Images", fontsize=14, pad=12)
    ax.set_xlabel("East (meters)")
    ax.set_ylabel("North (meters)")
    ax.set_xlim(x_limits)
    ax.set_ylim(y_limits)
    ax.set_aspect("equal", adjustable="box")
    ax.set_axisbelow(True)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper right")

    fig.tight_layout()
    fig.savefig(DATASET_PATH / filename, dpi=300, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    print(f"Saved: {filename}")


# ==================== Main ====================

def main():
    df = load_coordinates()
    print_summary(df)
    df = convert_to_meters(df)

    print(f"\nDataset width: {df['x'].max():.2f} meters")
    print(f"Dataset height: {df['y'].max():.2f} meters")
    print("\n========== Generating Scatter Plots ==========")

    plot_coverage(df, ["train"], "Training Dataset Coverage", "train_coverage.png")
    plot_coverage(df, ["test"], "Testing Dataset Coverage", "test_coverage.png")
    plot_coverage(df, ["train", "test"], "Combined Dataset Coverage", "combined_coverage.png")
    print("\nDone!")


if __name__ == "__main__":
    main()
