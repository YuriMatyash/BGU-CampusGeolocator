"""Sync the dataset from a public Google Drive folder to a local folder.

Only new or changed files are downloaded, so it is cheap to run before every
training run.
- If the Drive folder already uses the official course layout (`gt.csv` + `images/`),
  files sync directly into `DATASET_DIR` (`./dataset`).
- If the Drive folder still holds raw `train/` & `test/` subfolders, files sync
  into `RAW_DATASET_DIR` (`./raw_dataset`) so `prepare_dataset` can build a
  clean official `./dataset` without folder collisions.

Usage:
    python -m geolocator.data.update_data            # sync
    python -m geolocator.data.update_data --dry-run  # only show what would change
    python -m geolocator.data.update_data --prune    # also delete files removed from Drive

Requires DATASET_DRIVE_URL and GOOGLE_API_KEY (see .env.example / README).
"""
import argparse
import hashlib
import json
import re
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

from geolocator import config

API_URL = "https://www.googleapis.com/drive/v3/files"
FOLDER_MIME = "application/vnd.google-apps.folder"
MANIFEST_NAME = ".drive_manifest.json"  # remembers what was downloaded
TIMEOUT = 60


class DriveSyncError(RuntimeError):
    pass


class DriveRateLimitError(DriveSyncError):
    pass


# ==================== Drive API ====================

def parse_folder_id(url_or_id):
    """Accept a full Drive folder URL, an ?id= URL, or a bare folder ID."""
    match = re.search(r"/folders/([\w-]+)", url_or_id) or re.search(r"[?&]id=([\w-]+)", url_or_id)
    if match:
        return match.group(1)
    if re.fullmatch(r"[\w-]{10,}", url_or_id):
        return url_or_id
    raise DriveSyncError(f"Could not find a folder ID in DATASET_DRIVE_URL: {url_or_id!r}")


def _api_get(session, url, api_key, **params):
    params.update(key=api_key, supportsAllDrives="true")
    response = session.get(url, params=params, timeout=TIMEOUT, stream=params.get("alt") == "media")
    if response.status_code in (403, 404):
        body = response.text[:400]
        if "<title>Sorry...</title>" in body or "automated queries" in body.lower():
            raise DriveRateLimitError(
                "Google Drive temporarily rate-limited automated downloads (HTTP 403 'Sorry...'). "
                "Wait a bit before re-running update_data, or download remaining files in your browser."
            )
        raise DriveSyncError(
            f"Drive API returned {response.status_code}: {body[:300]}\n"
            "Check that the folder is shared as 'Anyone with the link', and that "
            "GOOGLE_API_KEY is valid with the Google Drive API enabled."
        )
    response.raise_for_status()
    return response


def resolve_dataset_folder_id(session, folder_id, api_key):
    """If `folder_id` is a parent project folder containing only a `dataset/` subfolder
    (and no top-level `images/`, `gt.csv`, `train/`, or `test/`), step into it."""
    data = _api_get(
        session, API_URL, api_key,
        q=f"'{folder_id}' in parents and trashed = false",
        fields="files(id, name, mimeType)",
        pageSize=200,
        includeItemsFromAllDrives="true",
    ).json()
    items = data.get("files", [])
    names = {item["name"].lower() for item in items}
    if names & {"images", "gt.csv", "gt_extended.csv", "train", "test"}:
        return folder_id
    for item in items:
        if item["mimeType"] == FOLDER_MIME and item["name"].lower() in ("dataset", "datasets"):
            print(f"Found '{item['name']}/' subfolder inside Drive folder; syncing it.")
            return item["id"]
    return folder_id


def list_remote_files(session, folder_id, api_key, prefix=""):
    """Recursively list files under a folder -> {relative_path: file_info}."""
    files = {}
    page_token = None
    while True:
        data = _api_get(
            session, API_URL, api_key,
            q=f"'{folder_id}' in parents and trashed = false",
            fields="nextPageToken, files(id, name, mimeType, size, md5Checksum)",
            pageSize=1000,
            includeItemsFromAllDrives="true",
            pageToken=page_token,
        ).json()

        for item in data.get("files", []):
            rel_path = f"{prefix}{item['name']}"
            if item["mimeType"] == FOLDER_MIME:
                files.update(list_remote_files(session, item["id"], api_key, prefix=rel_path + "/"))
            elif item["mimeType"].startswith("application/vnd.google-apps."):
                print(f"Skipping Google Docs file (not downloadable): {rel_path}")
            elif rel_path in files:
                print(f"Warning: duplicate name on Drive, keeping first: {rel_path}")
            else:
                files[rel_path] = item

        page_token = data.get("nextPageToken")
        if not page_token:
            return files


def download_file(session, file_info, destination, api_key, stop_event=None):
    if stop_event is not None and stop_event.is_set():
        return False
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = destination.with_name(destination.name + ".part")
    response = _api_get(session, f"{API_URL}/{file_info['id']}", api_key, alt="media")
    with tmp_path.open("wb") as file:
        for chunk in response.iter_content(chunk_size=1 << 20):
            file.write(chunk)
    tmp_path.replace(destination)  # atomic: never leaves half-written images
    return True


# ==================== Local state ====================

def md5_of(path):
    digest = hashlib.md5()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_manifest(dataset_dir):
    path = Path(dataset_dir) / MANIFEST_NAME
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def save_manifest(dataset_dir, manifest):
    path = Path(dataset_dir) / MANIFEST_NAME
    path.write_text(json.dumps(manifest, indent=1, sort_keys=True), encoding="utf-8")


def sanitize_rel_path(rel_path):
    """Replace characters forbidden on Windows (e.g. ':' in '13:00pm') with '_'."""
    parts = [re.sub(r'[<>:"\\|?*]', "_", part).rstrip(" .") for part in rel_path.split("/")]
    return "/".join(parts)


def is_up_to_date(local_path, remote, manifest_md5):
    if not local_path.is_file():
        return False
    if remote.get("size") and local_path.stat().st_size != int(remote["size"]):
        return False
    remote_md5 = remote.get("md5Checksum")
    if not remote_md5:
        return True  # no checksum available; same size is the best we can do
    if manifest_md5 == remote_md5:
        return True
    return md5_of(local_path) == remote_md5  # first run on files copied by hand


# ==================== Main entry point ====================

def update_data(dataset_dir=None, drive_url=None, api_key=None,
                prune=False, dry_run=False, workers=2):
    """Sync the Drive folder locally. Returns a summary dict."""
    drive_url = drive_url or config.DATASET_DRIVE_URL
    api_key = api_key or config.GOOGLE_API_KEY
    if not drive_url:
        raise DriveSyncError("DATASET_DRIVE_URL is not set (see .env.example).")
    if not api_key:
        raise DriveSyncError("GOOGLE_API_KEY is not set (see README).")

    with requests.Session() as session:
        print("Listing Drive folder ...")
        folder_id = resolve_dataset_folder_id(session, parse_folder_id(drive_url), api_key)
        remote = list_remote_files(session, folder_id, api_key)
        print(f"Found {len(remote)} files on Drive.")

        official_remote = "gt.csv" in remote or "gt_extended.csv" in remote
        target_dir = Path(dataset_dir or (config.DATASET_DIR if official_remote else config.RAW_DATASET_DIR))
        target_dir.mkdir(parents=True, exist_ok=True)
        manifest = load_manifest(target_dir)

        local_paths = {rel: target_dir / sanitize_rel_path(rel) for rel in remote}
        to_download = [
            rel for rel, info in remote.items()
            if not is_up_to_date(local_paths[rel], info, manifest.get(rel))
        ]
        for rel in remote:
            if rel not in to_download:
                manifest[rel] = remote[rel].get("md5Checksum", "")

        removed = sorted(set(manifest) - set(remote))
        summary = {
            "remote": len(remote),
            "downloaded": 0,
            "failed": 0,
            "up_to_date": len(remote) - len(to_download),
            "removed": 0,
            "target_dir": str(target_dir),
            "official_remote": official_remote,
        }

        if dry_run:
            print(f"[dry run] target={target_dir}, would download {len(to_download)} files")
            for rel in to_download:
                print(f"  + {rel}")
            if prune:
                for rel in removed:
                    print(f"  - {rel}")
            return summary

        if to_download:
            print(f"Downloading {len(to_download)} files to {target_dir} ...")
        stop_event = threading.Event()
        rate_limit_msg = None
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(download_file, session, remote[rel], local_paths[rel], api_key, stop_event): rel
                for rel in to_download
            }
            for i, future in enumerate(as_completed(futures), 1):
                rel = futures[future]
                try:
                    did_download = future.result()
                    if did_download:
                        manifest[rel] = remote[rel].get("md5Checksum", "")
                        summary["downloaded"] += 1
                        print(f"  [{i}/{len(to_download)}] {rel}")
                    else:
                        summary["failed"] += 1
                except DriveRateLimitError as e:
                    summary["failed"] += 1
                    if not stop_event.is_set():
                        stop_event.set()
                        rate_limit_msg = str(e)
                except Exception as e:  # keep going; report at the end
                    summary["failed"] += 1
                    print(f"  [{i}/{len(to_download)}] FAILED {rel}: {e}")

    if rate_limit_msg:
        print(f"Stopped remaining downloads: {rate_limit_msg}")

    if prune:
        for rel in removed:
            (target_dir / sanitize_rel_path(rel)).unlink(missing_ok=True)
            manifest.pop(rel, None)
            summary["removed"] += 1
    save_manifest(target_dir, manifest)

    print(
        f"Sync done: {summary['downloaded']} downloaded, {summary['up_to_date']} up to date, "
        f"{summary['failed']} failed, {summary['removed']} removed."
    )
    if removed and not prune:
        print(f"{len(removed)} local files no longer exist on Drive (use --prune to delete).")
    return summary


def main():
    parser = argparse.ArgumentParser(description="Sync the dataset from Google Drive.")
    parser.add_argument("--dataset-dir", type=Path, default=None,
                        help="Override target folder (default: ./dataset if official, else ./raw_dataset).")
    parser.add_argument("--prune", action="store_true", help="Delete local files removed from Drive.")
    parser.add_argument("--dry-run", action="store_true", help="Only show what would change.")
    parser.add_argument("--workers", type=int, default=2, help="Parallel downloads (default: 2 to avoid rate limits).")
    args = parser.parse_args()
    try:
        update_data(args.dataset_dir, prune=args.prune, dry_run=args.dry_run, workers=args.workers)
    except DriveSyncError as e:
        raise SystemExit(f"Error: {e}")


if __name__ == "__main__":
    main()
