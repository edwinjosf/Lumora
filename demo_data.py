"""Demo data for the dashboard: the model and the keeper scenes in one file.

The full project data (data/raw, data/processed, models/) is not in git. When
it isn't on the machine running app.py (Streamlit Community Cloud, or a fresh
clone), the dashboard downloads this pack once from the repo's GitHub release,
checks it against DEMO_SHA256 and unpacks it into demo_data/.

Build a new pack with scripts/build_demo_data.py (see CONTRIBUTING.md).
"""
import hashlib
import json
import os
import shutil
import tempfile
import urllib.request
import zipfile

DEMO_DIR = "demo_data"
DEMO_URL = os.environ.get(
    "LUMORA_DEMO_URL",
    "https://github.com/edwinjosf/Lumora/releases/download/demo-data-v1/lumora-demo-data-v1.zip",
)
DEMO_SHA256 = "d6378aa139fd7378c8d1a8af7103dcee8e10ceda68bf8a2a0e4e3e716ef75f59"
DEMO_SIZE_MB = 54


class DemoDataError(Exception):
    """The demo data could not be downloaded or unpacked; the message is for the user."""


def load_manifest(demo_dir=DEMO_DIR):
    with open(os.path.join(demo_dir, "manifest.json")) as f:
        return json.load(f)


def ensure_demo_data(demo_dir=DEMO_DIR, url=DEMO_URL, sha256=DEMO_SHA256):
    """Return the demo manifest, downloading and unpacking the pack first if needed."""
    if os.path.exists(os.path.join(demo_dir, "manifest.json")):
        return load_manifest(demo_dir)

    parent = os.path.dirname(os.path.abspath(demo_dir))
    work = tempfile.mkdtemp(prefix=".demo_download_", dir=parent)
    try:
        zip_path = os.path.join(work, "pack.zip")
        digest = hashlib.sha256()
        try:
            with urllib.request.urlopen(url, timeout=120) as resp, open(zip_path, "wb") as out:
                for chunk in iter(lambda: resp.read(1 << 20), b""):
                    digest.update(chunk)
                    out.write(chunk)
        except OSError as e:
            raise DemoDataError(f"Could not download the demo data from {url} ({e}).")
        if digest.hexdigest() != sha256:
            raise DemoDataError("The downloaded demo data did not match its expected checksum, "
                                "so it was not used.")

        unpacked = os.path.join(work, "unpacked")
        with zipfile.ZipFile(zip_path) as zf:
            for name in zf.namelist():
                if name.startswith("/") or ".." in name.split("/"):
                    raise DemoDataError(f"Unexpected file name in the demo data: {name}")
            zf.extractall(unpacked)
        if os.path.isdir(demo_dir):
            shutil.rmtree(demo_dir)  # an earlier, incomplete unpack (no manifest)
        os.replace(unpacked, demo_dir)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return load_manifest(demo_dir)
