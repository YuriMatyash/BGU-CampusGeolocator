import csv
from pathlib import Path
from PIL import Image
from PIL.ExifTags import IFD, GPS
from pillow_heif import register_heif_opener

register_heif_opener()

# Configuration
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_ROOT / "datasets"
OUTPUT_CSV = DATASET_DIR / "coordinates.csv"

SUPPORTED_FORMATS = {".jpg", ".jpeg", ".png", ".heic", ".heif"}

SPLITS = {
    "train": 1,
    "test": 0
}


def to_decimal(coordinate, direction):
    """Convert GPS coordinates to decimal degrees."""
    degrees, minutes, seconds = map(float, coordinate)

    decimal = degrees + minutes / 60 + seconds / 3600

    if direction in ("S", "W"):
        decimal = -decimal

    return decimal


def extract_gps(image_path):
    """Extract longitude and latitude from an image."""
    with Image.open(image_path) as image:
        exif = image.getexif()
        gps = exif.get_ifd(IFD.GPSInfo)

        if not gps:
            return None

        latitude = to_decimal(
            gps[GPS.GPSLatitude],
            gps[GPS.GPSLatitudeRef]
        )

        longitude = to_decimal(
            gps[GPS.GPSLongitude],
            gps[GPS.GPSLongitudeRef]
        )

        return longitude, latitude


def main():
    successful = {"train": 0, "test": 0}
    skipped = 0

    # Make sure both dataset directories exist
    for split in SPLITS:
        if not (DATASET_DIR / split).is_dir():
            raise FileNotFoundError(DATASET_DIR / split)

    # Opening with "w" regenerates the CSV every time
    with OUTPUT_CSV.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)

        writer.writerow(["image_name", "X", "Y", "train"])

        for split, train_label in SPLITS.items():
            image_dir = DATASET_DIR / split

            for image_path in sorted(image_dir.iterdir()):

                if not image_path.is_file():
                    continue

                if image_path.suffix.lower() not in SUPPORTED_FORMATS:
                    continue

                try:
                    coordinates = extract_gps(image_path)

                    if coordinates is None:
                        print(f"No GPS data: {split}/{image_path.name}")
                        skipped += 1
                        continue

                    x, y = coordinates

                    writer.writerow([
                        image_path.name,
                        x,
                        y,
                        train_label
                    ])

                    successful[split] += 1

                except Exception as e:
                    print(f"Error: {split}/{image_path.name}: {e}")
                    skipped += 1

    print("\nExtraction complete!")
    print(f"Train images: {successful['train']}")
    print(f"Test images:  {successful['test']}")
    print(f"Total images: {sum(successful.values())}")
    print(f"Skipped:      {skipped}")
    print(f"CSV saved to: {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
