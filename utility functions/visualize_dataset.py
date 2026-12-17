# Run with "python visualize_dataset.py --serve" to open the interactive maps in your browser.
from pathlib import Path
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import argparse
import json
import webbrowser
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


# ==================== Interactive Maps ====================

def render_map(points, bounds, title):
    """Generate a standalone interactive satellite map with embedded GPS data."""
    template = '''<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Dataset coverage</title>
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/maplibre-gl@5.6.2/dist/maplibre-gl.css">
<script src="https://cdn.jsdelivr.net/npm/maplibre-gl@5.6.2/dist/maplibre-gl.js"></script>
<style>
html, body, #map { height: 100%; width: 100%; margin: 0; }
#panel { position: absolute; z-index: 2; top: 12px; left: 12px; background: white;
 padding: 12px 16px; border-radius: 7px; box-shadow: 0 1px 7px #0003;
 font: 14px Arial, sans-serif; max-width: 75%; }
#panel strong { display: block; margin-bottom: 8px; }
#panel label { display: block; margin: 6px 0; }
#status { font-size: 12px; max-width: 320px; color: #555; }
</style>
</head>
<body>
<div id="map"></div>
<div id="panel"><strong id="title"></strong><div id="layers"></div><div id="status">Loading satellite map…</div></div>
<script>
const points = __POINTS__;
const bounds = __BOUNDS__;
const title = __TITLE__;
const status = document.getElementById('status');
document.getElementById('title').textContent = title;
try {
 const map = new maplibregl.Map({
   container: 'map',
   style: {
     version: 8,
     sources: {
       satellite: {
         type: 'raster',
         tiles: ['https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}'],
         tileSize: 256,
         maxzoom: 17,
         attribution: 'Imagery &copy; Esri, Vantor, Earthstar Geographics, and the GIS User Community'
       }
     },
     layers: [{id: 'satellite', type: 'raster', source: 'satellite'}]
   },
   bounds: bounds, fitBoundsOptions: {padding: 65, maxZoom: 20},
   maxZoom: 22, pitchWithRotate: false, dragRotate: false
 });
 map.addControl(new maplibregl.NavigationControl({showCompass: false}), 'top-right');
 map.addControl(new maplibregl.ScaleControl({unit: 'metric'}), 'bottom-left');
 map.on('error', e => {
   status.textContent = 'Map resource failed to load. Check your internet connection or browser console.';
   console.error(e.error || e);
 });
 map.on('load', () => {
   status.textContent = '';
   for (const split of ['train', 'test']) {
     const features = points.filter(p => p.split === split).map(p => ({
       type: 'Feature', geometry: {type: 'Point', coordinates: [p.longitude, p.latitude]},
       properties: {split: p.split, image_name: p.image_name}
     }));
     if (!features.length) continue;
     const color = split === 'train' ? 'blue' : 'red';
     map.addSource(split, {type: 'geojson', data: {type: 'FeatureCollection', features}});
     map.addLayer({id: split, type: 'circle', source: split, paint: {
       'circle-radius': 5, 'circle-color': color, 'circle-opacity': 0.85,
       'circle-stroke-color': '#ffffff', 'circle-stroke-width': 1
     }});
     const label = document.createElement('label');
     const checkbox = document.createElement('input');
     checkbox.type = 'checkbox'; checkbox.checked = true;
     checkbox.addEventListener('change', () => map.setLayoutProperty(split, 'visibility', checkbox.checked ? 'visible' : 'none'));
     label.append(checkbox, ` ${split === 'train' ? 'Train' : 'Test'} (${features.length} images)`);
     label.style.color = color; document.getElementById('layers').append(label);
     map.on('mouseenter', split, () => {map.getCanvas().style.cursor = 'pointer';});
     map.on('mouseleave', split, () => {map.getCanvas().style.cursor = '';});
     map.on('click', split, e => {
       const coords = e.features[0].geometry.coordinates;
       new maplibregl.Popup().setLngLat(coords).setText(`${e.features[0].properties.image_name} (${split})\n${coords[1].toFixed(7)}, ${coords[0].toFixed(7)}`).addTo(map);
     });
   }
 });
} catch(e) {
 status.textContent = 'Map initialization failed. Check internet access and WebGL support.';
 console.error(e);
}
</script>
</body>
</html>'''
    return (template.replace('__POINTS__', json.dumps(points, allow_nan=False).replace("<", "\\u003c"))
            .replace('__BOUNDS__', json.dumps(bounds, allow_nan=False))
            .replace('__TITLE__', json.dumps(title)))


def create_interactive_map(df, splits, title, filename):
    subset = df[df["split"].isin(splits)]
    points = subset[["latitude", "longitude", "split", "image_name"]].copy()
    points["image_name"] = points["image_name"].fillna("").astype(str)
    # MapLibre expects longitude first, latitude second.
    bounds = [
        [float(df["longitude"].min()), float(df["latitude"].min())],
        [float(df["longitude"].max()), float(df["latitude"].max())],
    ]
    if bounds[0] == bounds[1]:
        lon, lat = bounds[0]
        bounds = [[lon - 0.00005, lat - 0.00005],
                  [lon + 0.00005, lat + 0.00005]]
    (DATASET_PATH / filename).write_text(
        render_map(points.to_dict("records"), bounds, title), encoding="utf-8"
    )
    print(f"Saved: {filename}")


def serve_maps():
    handler = partial(SimpleHTTPRequestHandler, directory=str(DATASET_PATH))
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        base_url = f"http://127.0.0.1:{server.server_port}"
        print("\n========== Interactive Map Links ==========")
        for filename in ("train_map.html", "test_map.html", "combined_map.html"):
            print(f"{base_url}/{filename}")
        print("Keep this terminal open while viewing maps. Ctrl+C to stop.", flush=True)
        webbrowser.open(f"{base_url}/combined_map.html")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\nMap server stopped.")


# ==================== Main ====================

def main():
    parser = argparse.ArgumentParser(description="Visualize dataset coordinates from CSV.")
    parser.add_argument("--serve", action="store_true", help="Open interactive maps in your browser.")
    args = parser.parse_args()
    df = load_coordinates()
    print_summary(df)
    df = convert_to_meters(df)

    print(f"\nDataset width: {df['x'].max():.2f} meters")
    print(f"Dataset height: {df['y'].max():.2f} meters")
    print("\n========== Generating Scatter Plots ==========")

    plot_coverage(df, ["train"], "Training Dataset Coverage", "train_coverage.png")
    plot_coverage(df, ["test"], "Testing Dataset Coverage", "test_coverage.png")
    plot_coverage(df, ["train", "test"], "Combined Dataset Coverage", "combined_coverage.png")
    print("\n========== Generating Interactive Maps ==========")
    create_interactive_map(df, ["train"], "Training dataset", "train_map.html")
    create_interactive_map(df, ["test"], "Testing dataset", "test_map.html")
    create_interactive_map(df, ["train", "test"], "Combined dataset", "combined_map.html")
    print("\nDone!")
    if args.serve:
        serve_maps()
    else:
        print("Run with --serve to open the interactive maps in your browser.")


if __name__ == "__main__":
    main()
