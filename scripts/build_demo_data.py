"""Build the dashboard's demo data pack (model + keeper scenes) for a GitHub release.

    python scripts/build_demo_data.py            # writes dist/lumora-demo-data-v1.zip

Each scene is the raw download (B2..B12 + SCL, uint16) with stronger lossless
compression. The dashboard applies the same cloud mask and scaling as
preprocess_pipeline.py, and this script checks that this reproduces the
preprocessed scene exactly before adding it. The zip is built
deterministically, so the same inputs always give the same checksum.
"""
import argparse
import csv
import hashlib
import io
import json
import os
import sys
import zipfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import rasterio

from lumora_core import BAND_NAMES, SCENES_CSV, keeper_scenes, mask_and_scale

RAW_DIR = "data/raw"
PREPROCESSED_DIR = "data/processed/preprocessed"
MODEL_PATH = "models/rf_baseline.pkl"
DEFAULT_SCENE = "S2_20251212"
FIXED_TIME = (1980, 1, 1, 0, 0, 0)

PACK_README = """Lumora dashboard demo data ({version})

manifest.json      scene list and the dashboard's default scene
rf_baseline.pkl    the Random Forest model from the Lumora repository (scikit-learn 1.9.0)
scenes/*.tif       Sentinel-2 L2A scenes over the study area: bands B2-B12 and the
                   Scene Classification Layer (SCL), uint16 surface reflectance x 10000,
                   10 m grid in UTM zone 37S (EPSG:32737)

Contains modified Copernicus Sentinel data ({years}), accessed through Google Earth Engine.
Code and model: MIT License, see https://github.com/edwinjosf/Lumora
"""


def scene_bytes(scene_name):
    """The raw scene re-encoded with stronger lossless compression, after checking
    that masking and scaling it reproduces the preprocessed scene exactly."""
    with rasterio.open(f"{RAW_DIR}/{scene_name}.tif") as src:
        raw, profile, descriptions = src.read(), src.profile, src.descriptions
    if tuple(descriptions) != BAND_NAMES + ("SCL",):
        sys.exit(f"{scene_name}: unexpected band names {descriptions}")
    with rasterio.open(f"{PREPROCESSED_DIR}/{scene_name}.tif") as src:
        preprocessed = src.read()
    if not np.array_equal(mask_and_scale(raw)[0], preprocessed, equal_nan=True):
        sys.exit(f"{scene_name}: masking the raw file does not reproduce the preprocessed scene")

    profile.update(compress="deflate", predictor=2, zlevel=9)
    with rasterio.MemoryFile() as mem:
        with mem.open(**profile) as dst:
            dst.write(raw)
            dst.descriptions = descriptions
        return mem.read()


def add_file(zf, name, data):
    info = zipfile.ZipInfo(name, date_time=FIXED_TIME)
    info.external_attr = 0o644 << 16
    info.compress_type = zipfile.ZIP_STORED  # the GeoTIFFs are already compressed
    zf.writestr(info, data)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--version", default="v1", help="pack version, used in the file name (default v1)")
    parser.add_argument("--out-dir", default="dist", help="where to write the zip (default dist/)")
    args = parser.parse_args()

    scenes = keeper_scenes()
    with open(SCENES_CSV, newline="") as f:
        info = {r["scene_name"]: r for r in csv.DictReader(f)}
    manifest = {
        "version": args.version,
        "default_scene": DEFAULT_SCENE,
        "model": "rf_baseline.pkl",
        "scenes": [{"name": s, "date": info[s]["date"], "masked_pct": float(info[s]["masked_pct"])}
                   for s in scenes],
    }
    years = sorted({s["date"][:4] for s in manifest["scenes"]})
    year_text = years[0] if len(years) == 1 else f"{years[0]}-{years[-1]}"

    os.makedirs(args.out_dir, exist_ok=True)
    zip_path = os.path.join(args.out_dir, f"lumora-demo-data-{args.version}.zip")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        add_file(zf, "README.txt", PACK_README.format(version=args.version, years=year_text).encode())
        add_file(zf, "manifest.json", (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode())
        with open(MODEL_PATH, "rb") as f:
            add_file(zf, "rf_baseline.pkl", f.read())
        for s in scenes:
            add_file(zf, f"scenes/{s}.tif", scene_bytes(s))
            print(f"  added {s}")
    with open(zip_path, "wb") as f:
        f.write(buf.getvalue())

    digest = hashlib.sha256(buf.getvalue()).hexdigest()
    print(f"\nWrote {zip_path}: {len(scenes)} scenes, {len(buf.getvalue()) / 1e6:.1f} MB")
    print(f"SHA-256: {digest}")
    print(f"\nNext: attach it to a GitHub release tagged demo-data-{args.version}, then set DEMO_URL "
          f"and DEMO_SHA256 in demo_data.py to match.")


if __name__ == "__main__":
    main()
