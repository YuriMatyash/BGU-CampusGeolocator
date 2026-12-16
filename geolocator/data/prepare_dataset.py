"""Convert raw split folders (train/, test/, including nested subfolders) into
the official course dataset format and generate/update the committed splits.csv file.

Official format (per Final Instructions.pdf):
    dataset/
      images/          # .jpg / .png with EXIF rotation baked in
      gt.csv           # image_name,Latitude,Longitude

Committed split file (in repo root):
    splits.csv         # image_name,split   (train | val | test)

The existing folder split is preserved: everything under a test/ directory stays
`test`, and everything under a train/ directory stays `train` (unless
`--val-fraction` > 0 is explicitly passed).

Usage:
    python -m geolocator.data.prepare_dataset
    python -m geolocator.data.prepare_dataset --raw-dir raw_dataset --out-dir dataset
"""
import argparse
import csv
import math
import random
from pathlib import Path

from PIL import Image, ImageOps
from PIL.ExifTags import GPS, IFD
from pillow_heif import register_heif_opener

from geolocator import config

register_heif_opener()

SUPPORTED_FORMATS = {".jpg", ".jpeg", ".png", ".heic", ".heif"}
FOLDER_SPLITS = ("train", "val", "test")
JPEG_QUALITY = 95


# ==================== EXIF GPS extraction ====================

def to_decimal(coordinate, direction):
    """Convert EXIF DMS GPS coordinates to signed decimal degrees."""
    degrees, minutes, seconds = map(float, coordinate)
    decimal = degrees + minutes / 60.0 + seconds / 3600.0
    if direction in ("S", "W"):
        decimal = -decimal
    return decimal


def extract_gps(image):
    """Extract (latitude, longitude) from an open PIL Image, or None if missing/invalid."""
    exif = image.getexif()
    gps = exif.get_ifd(IFD.GPSInfo)
    required = (GPS.GPSLatitude, GPS.GPSLatitudeRef, GPS.GPSLongitude, GPS.GPSLongitudeRef)
    if not gps or not all(tag in gps for tag in required):
        return None

    lat = to_decimal(gps[GPS.GPSLatitude], gps[GPS.GPSLatitudeRef])
    lon = to_decimal(gps[GPS.GPSLongitude], gps[GPS.GPSLongitudeRef])
    if not (math.isfinite(lat) and math.isfinite(lon)):
        return None
    if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
        return None
    return lat, lon


# ==================== Splits management ====================

def load_splits(splits_path):
    """Return {image_name: split} from an existing splits.csv, or {} if absent."""
    splits_path = Path(splits_path)
    if not splits_path.is_file():
        return {}
    splits = {}
    with splits_path.open("r", newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            splits[row["image_name"]] = row["split"]
    return splits


def assign_splits(folder_by_image, existing_splits, val_fraction=0.0, seed=42):
    """Build {image_name: split} preserving folder boundaries and existing assignments.

    - Images from test/ always become `test`.
    - Images from val/ always become `val`.
    - Images from train/ keep their previous `train`/`val` assignment if present;
      newly added train/ images get `val` with fraction `val_fraction` (unless a
      val/ folder was explicitly provided).
    """
    has_explicit_val = "val" in folder_by_image.values()
    result = {}
    new_train = []

    for name in sorted(folder_by_image):
        folder = folder_by_image[name]
        if folder in ("test", "val"):
            result[name] = folder
        elif not has_explicit_val and existing_splits.get(name) in ("train", "val"):
            result[name] = existing_splits[name]
        else:
            new_train.append(name)

    if new_train:
        if has_explicit_val or val_fraction <= 0:
            for name in new_train:
                result[name] = "train"
        else:
            shuffled = list(new_train)
            random.Random(seed).shuffle(shuffled)
            n_val = int(round(len(shuffled) * val_fraction))
            if len(shuffled) >= 2:
                n_val = min(n_val, len(shuffled) - 1)
            else:
                n_val = 0
            val_set = set(shuffled[:n_val])
            for name in new_train:
                result[name] = "val" if name in val_set else "train"

    return result


def write_splits_csv(splits_path, splits):
    splits_path = Path(splits_path)
    splits_path.parent.mkdir(parents=True, exist_ok=True)
    with splits_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["image_name", "split"])
        for name in sorted(splits):
            writer.writerow([name, splits[name]])


# ==================== Image discovery, conversion & gt.csv ====================

def _detect_folder_split(rel_path):
    """Return 'train', 'val', or 'test' from directory parts of `rel_path`, or None."""
    for part in rel_path.parts[:-1]:
        lower = part.lower()
        if lower in FOLDER_SPLITS:
            return lower
    return None


def _discover_raw_images(raw_dir, out_images_dir):
    """Yield (folder_split, src_path, rel_path) recursively under raw_dir."""
    out_images_resolved = out_images_dir.resolve()
    candidates = []
    for path in raw_dir.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_FORMATS:
            continue
        if out_images_resolved in path.resolve().parents:
            continue
        rel_path = path.relative_to(raw_dir)
        folder_split = _detect_folder_split(rel_path)
        if folder_split is not None:
            candidates.append((folder_split, path, rel_path))
    candidates.sort(key=lambda item: (FOLDER_SPLITS.index(item[0]), item[2].as_posix()))
    return candidates


def _unique_output_name(src_path, folder_split, used_names):
    ext = ".png" if src_path.suffix.lower() == ".png" else ".jpg"
    candidate = f"{src_path.stem}{ext}"
    if candidate not in used_names:
        return candidate

    prefixed = f"{folder_split}_{src_path.stem}{ext}"
    if prefixed not in used_names:
        print(f"Name collision for {src_path.name}; saving as {prefixed}")
        return prefixed

    counter = 2
    while True:
        numbered = f"{folder_split}_{src_path.stem}_{counter}{ext}"
        if numbered not in used_names:
            print(f"Name collision for {src_path.name}; saving as {numbered}")
            return numbered
        counter += 1


def _save_normalized_image(image, dest_path):
    oriented = ImageOps.exif_transpose(image).convert("RGB")
    if dest_path.suffix.lower() == ".png":
        oriented.save(dest_path, format="PNG")
    else:
        oriented.save(dest_path, format="JPEG", quality=JPEG_QUALITY)


def prepare_dataset(raw_dir=None, out_dir=None, splits_path=None,
                    val_fraction=0.0, seed=42, overwrite=False, reset_splits=False):
    """Convert raw train/test folders -> official images/ + gt.csv and update splits.csv."""
    raw_dir = Path(raw_dir or config.RAW_DATASET_DIR)
    out_dir = Path(out_dir or config.DATASET_DIR)
    splits_path = Path(splits_path or config.SPLITS_CSV)

    if not raw_dir.is_dir():
        raise FileNotFoundError(f"Raw dataset directory not found: {raw_dir}")

    images_dir = out_dir / "images"
    discovered = _discover_raw_images(raw_dir, images_dir)
    if not discovered:
        raise FileNotFoundError(
            f"No images inside train/ or test/ folders found under {raw_dir}. "
            "Pass --raw-dir pointing to the folder containing train/ and test/."
        )

    images_dir.mkdir(parents=True, exist_ok=True)
    gt_csv = out_dir / "gt.csv"

    used_names = set()
    gt_rows = []
    folder_by_image = {}
    skipped = 0
    converted = 0
    reused = 0

    for folder_split, src_path, rel_path in discovered:
        try:
            with Image.open(src_path) as image:
                coords = extract_gps(image)
                if coords is None:
                    print(f"No GPS data: {rel_path.as_posix()}")
                    skipped += 1
                    continue

                out_name = _unique_output_name(src_path, folder_split, used_names)
                dest_path = images_dir / out_name
                if overwrite or not dest_path.is_file() or dest_path.stat().st_mtime < src_path.stat().st_mtime:
                    _save_normalized_image(image, dest_path)
                    converted += 1
                else:
                    reused += 1

                used_names.add(out_name)
                gt_rows.append((out_name, coords[0], coords[1]))
                folder_by_image[out_name] = folder_split
        except Exception as e:
            print(f"Error: {rel_path.as_posix()}: {e}")
            skipped += 1

    gt_rows.sort(key=lambda row: row[0])
    with gt_csv.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["image_name", "Latitude", "Longitude"])
        writer.writerows(gt_rows)

    existing = {} if reset_splits else load_splits(splits_path)
    splits = assign_splits(folder_by_image, existing, val_fraction=val_fraction, seed=seed)
    write_splits_csv(splits_path, splits)

    counts = {s: sum(1 for v in splits.values() if v == s) for s in FOLDER_SPLITS}
    print("\nDataset preparation complete!")
    print(f"Images written: {converted} converted, {reused} up to date, {skipped} skipped")
    print(f"Splits:         train={counts['train']}, val={counts['val']}, test={counts['test']}")
    print(f"Official data:  {images_dir} & {gt_csv}")
    print(f"Splits file:    {splits_path}")
    return gt_csv, splits_path


def main():
    parser = argparse.ArgumentParser(
        description="Convert raw train/test folders to official images/ + gt.csv and splits.csv."
    )
    parser.add_argument("--raw-dir", type=Path, default=None,
                        help="Folder containing raw train/ and test/ subfolders (default: RAW_DATASET_DIR).")
    parser.add_argument("--out-dir", type=Path, default=None,
                        help="Output folder for images/ and gt.csv (default: DATASET_DIR).")
    parser.add_argument("--splits-csv", type=Path, default=None,
                        help="Where to write splits.csv (default: repo root splits.csv).")
    parser.add_argument("--val-fraction", type=float, default=0.0,
                        help="Optional fraction of train/ images assigned to val (default: 0.0).")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for the train/val split.")
    parser.add_argument("--overwrite", action="store_true",
                        help="Re-encode images even if already present in images/.")
    parser.add_argument("--reset-splits", action="store_true",
                        help="Ignore existing splits.csv and re-draw train/val assignments.")
    args = parser.parse_args()
    prepare_dataset(
        raw_dir=args.raw_dir,
        out_dir=args.out_dir,
        splits_path=args.splits_csv,
        val_fraction=args.val_fraction,
        seed=args.seed,
        overwrite=args.overwrite,
        reset_splits=args.reset_splits,
    )


if __name__ == "__main__":
    main()
