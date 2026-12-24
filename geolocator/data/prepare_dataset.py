"""Convert raw split folders (train/, test/, including nested subfolders) into
the official course dataset format and generate/update the committed splits.csv file.

Official format (per Final Instructions.pdf) + extended metadata file:
    dataset/
      images/          # .jpg / .png with EXIF rotation baked in
      gt.csv           # image_name,Latitude,Longitude
      gt_extended.csv  # image_name,Latitude,Longitude,phone_type,hour,GPSImgDirection,GPSProcessingMethod,FNumber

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
from datetime import datetime
from pathlib import Path

from PIL import Image, ImageOps
from PIL.ExifTags import Base, GPS, IFD
from pillow_heif import register_heif_opener

from geolocator import config

register_heif_opener()

SUPPORTED_FORMATS = {".jpg", ".jpeg", ".png", ".heic", ".heif"}
FOLDER_SPLITS = ("train", "val", "test")
JPEG_QUALITY = 95
GT_COLUMNS = ["image_name", "Latitude", "Longitude"]
GT_EXTENDED_COLUMNS = [
    "image_name",
    "Latitude",
    "Longitude",
    "phone_type",
    "hour",
    "GPSImgDirection",
    "GPSProcessingMethod",
    "FNumber",
]


# ==================== EXIF GPS & metadata extraction ====================

def _safe_get_ifd(exif, ifd_tag):
    try:
        return exif.get_ifd(ifd_tag) or {}
    except Exception:
        return {}


def _clean_exif_text(value):
    """Convert an EXIF string/bytes tag to a stripped str without NUL padding."""
    if value is None:
        return ""
    if isinstance(value, bytes):
        value = value.decode("utf-8", errors="ignore")
    return str(value).replace("\x00", "").strip()


def _decode_gps_processing_method(value):
    """Decode EXIF GPSProcessingMethod (tag 0x001B), stripping its 8-byte charset header."""
    if value is None:
        return ""
    if isinstance(value, bytes):
        if value.startswith(b"ASCII\x00\x00\x00"):
            text = value[8:].decode("ascii", errors="ignore")
        elif value.startswith(b"UNICODE\x00"):
            payload = value[8:]
            encoding = "utf-16" if payload.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-16-le"
            text = payload.decode(encoding, errors="ignore")
        elif value.startswith(b"JIS\x00\x00\x00\x00\x00"):
            text = value[8:].decode("shift_jis", errors="ignore")
        elif value.startswith(b"\x00" * 8):
            text = value[8:].decode("utf-8", errors="ignore")
        else:
            text = value.decode("utf-8", errors="ignore")
    else:
        text = str(value)
        if text.startswith("ASCII\x00\x00\x00"):
            text = text[8:]
    return text.replace("\x00", "").strip()


def _to_finite_float(value):
    """Convert an EXIF numeric/rational tag to a finite float, or '' if missing/invalid."""
    if value is None:
        return ""
    try:
        if isinstance(value, tuple) and len(value) == 2:
            result = float(value[0]) / float(value[1])
        else:
            result = float(value)
    except (TypeError, ValueError, ZeroDivisionError):
        return ""
    return result if math.isfinite(result) else ""


def _extract_phone_type(exif):
    """Combine EXIF Make + Model (avoiding duplicate brand prefixes), or '' if absent."""
    make = _clean_exif_text(exif.get(Base.Make))
    model = _clean_exif_text(exif.get(Base.Model))
    if make and model:
        if model.lower().startswith(make.lower()):
            return model
        return f"{make} {model}"
    return model or make


def _extract_hour(exif, exif_ifd):
    """Extract local capture time ('HH:MM:SS') from EXIF DateTime tags, or '' if absent."""
    candidates = (
        exif_ifd.get(Base.DateTimeOriginal),
        exif_ifd.get(Base.DateTimeDigitized),
        exif.get(Base.DateTime),
        exif.get(Base.DateTimeOriginal),
        exif.get(Base.DateTimeDigitized),
    )
    for raw in candidates:
        text = _clean_exif_text(raw)
        if not text:
            continue
        base = text[:19].strip()
        for fmt in ("%Y:%m:%d %H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S"):
            try:
                return datetime.strptime(base, fmt).strftime("%H:%M:%S")
            except ValueError:
                continue
    return ""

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
    gps = _safe_get_ifd(exif, IFD.GPSInfo)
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


def extract_exif_metadata(image):
    """Extract extra EXIF columns (phone_type, hour, GPSImgDirection, GPSProcessingMethod, FNumber)."""
    exif = image.getexif()
    exif_ifd = _safe_get_ifd(exif, IFD.Exif)
    gps_ifd = _safe_get_ifd(exif, IFD.GPSInfo)

    f_number = exif_ifd.get(Base.FNumber)
    if f_number is None:
        f_number = exif.get(Base.FNumber)

    return {
        "phone_type": _extract_phone_type(exif),
        "hour": _extract_hour(exif, exif_ifd),
        "GPSImgDirection": _to_finite_float(gps_ifd.get(GPS.GPSImgDirection)),
        "GPSProcessingMethod": _decode_gps_processing_method(gps_ifd.get(GPS.GPSProcessingMethod)),
        "FNumber": _to_finite_float(f_number),
    }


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
    """Convert raw train/test folders -> official images/ + gt.csv + gt_extended.csv and update splits.csv."""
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
    gt_extended_csv = out_dir / "gt_extended.csv"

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

                meta = extract_exif_metadata(image)
                out_name = _unique_output_name(src_path, folder_split, used_names)
                dest_path = images_dir / out_name
                if overwrite or not dest_path.is_file() or dest_path.stat().st_mtime < src_path.stat().st_mtime:
                    _save_normalized_image(image, dest_path)
                    converted += 1
                else:
                    reused += 1

                used_names.add(out_name)
                gt_rows.append((
                    out_name,
                    coords[0],
                    coords[1],
                    meta["phone_type"],
                    meta["hour"],
                    meta["GPSImgDirection"],
                    meta["GPSProcessingMethod"],
                    meta["FNumber"],
                ))
                folder_by_image[out_name] = folder_split
        except Exception as e:
            print(f"Error: {rel_path.as_posix()}: {e}")
            skipped += 1

    gt_rows.sort(key=lambda row: row[0])
    with gt_csv.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(GT_COLUMNS)
        writer.writerows(row[:3] for row in gt_rows)

    with gt_extended_csv.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(GT_EXTENDED_COLUMNS)
        writer.writerows(gt_rows)

    existing = {} if reset_splits else load_splits(splits_path)
    splits = assign_splits(folder_by_image, existing, val_fraction=val_fraction, seed=seed)
    write_splits_csv(splits_path, splits)

    counts = {s: sum(1 for v in splits.values() if v == s) for s in FOLDER_SPLITS}
    print("\nDataset preparation complete!")
    print(f"Images written: {converted} converted, {reused} up to date, {skipped} skipped")
    print(f"Splits:         train={counts['train']}, val={counts['val']}, test={counts['test']}")
    print(f"Official data:  {images_dir} & {gt_csv}")
    print(f"Extended GT:    {gt_extended_csv}")
    print(f"Splits file:    {splits_path}")
    return gt_csv, splits_path


def main():
    parser = argparse.ArgumentParser(
        description="Convert raw train/test folders to official images/ + gt.csv + gt_extended.csv and splits.csv."
    )
    parser.add_argument("--raw-dir", type=Path, default=None,
                        help="Folder containing raw train/ and test/ subfolders (default: RAW_DATASET_DIR).")
    parser.add_argument("--out-dir", type=Path, default=None,
                        help="Output folder for images/, gt.csv, and gt_extended.csv (default: DATASET_DIR).")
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
