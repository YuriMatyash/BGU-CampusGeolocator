import csv
from pathlib import Path

from PIL import Image
from PIL.ExifTags import IFD, GPS

try:
    from pillow_heif import register_heif_opener
except ImportError:
    register_heif_opener = None

if register_heif_opener is not None:
    register_heif_opener()

# Configuration
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_ROOT / "dataset/test"
OUTPUT_CSV = DATASET_DIR / "coordinates.csv"

SUPPORTED_FORMATS = {".jpg", ".jpeg", ".png", ".heic", ".heif"}


def to_decimal(coordinate, direction):
    """Convert GPS coordinates to decimal degrees."""
    degrees, minutes, seconds = map(float, coordinate)
    decimal = degrees + minutes / 60 + seconds / 3600

    if direction in ("S", "W"):
        decimal = -decimal

    return decimal


def extract_gps(image_path):
    """Extract longitude (X) and latitude (Y) from an image."""
    if image_path.suffix.lower() in {".heic", ".heif"} and register_heif_opener is None:
        raise ImportError("Install pillow-heif to read HEIC/HEIF images.")

    with Image.open(image_path) as image:
        gps = image.getexif().get_ifd(IFD.GPSInfo)

        if not gps:
            return None

        latitude = to_decimal(gps[GPS.GPSLatitude], gps[GPS.GPSLatitudeRef])
        longitude = to_decimal(gps[GPS.GPSLongitude], gps[GPS.GPSLongitudeRef])

        return longitude, latitude


def main():
    if not DATASET_DIR.is_dir():
        raise FileNotFoundError(DATASET_DIR)

    successful = 0
    skipped = 0

    with OUTPUT_CSV.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["image_name", "X", "Y"])

        for image_path in sorted(DATASET_DIR.iterdir()):
            if not image_path.is_file():
                continue

            if image_path.suffix.lower() not in SUPPORTED_FORMATS:
                continue

            try:
                coordinates = extract_gps(image_path)

                if coordinates is None:
                    print(f"No GPS data: {image_path.relative_to(DATASET_DIR)}")
                    skipped += 1
                    continue

                x, y = coordinates
                writer.writerow([image_path.name, x, y])
                successful += 1

            except Exception as e:
                print(f"Error: {image_path.relative_to(DATASET_DIR)}: {e}")
                skipped += 1

    print("\nExtraction complete!")
    print(f"Total images: {successful}")
    print(f"Skipped:      {skipped}")
    print(f"CSV saved to: {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
