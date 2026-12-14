"""Fetch Sentinel-2 scenes for the AOI from Google Earth Engine.

By default each scene marked 'pending' in data/candidate_scenes.csv is
downloaded straight into data/raw/<scene_name>.tif (11 bands: B2..B12 + SCL,
uint16, on the fixed 10 m UTM 37S grid below), ready for batch_preprocess.py.

    python scripts/batch_export.py                    # all pending scenes -> data/raw/
    python scripts/batch_export.py S2_20251212        # named scenes, pending or not
    python scripts/batch_export.py --drive            # old route: Drive export tasks
                                                      # (then download to data/raw/ by hand)
"""
import argparse
import csv
import math
import os
import sys
from datetime import datetime, timedelta

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import rasterio
from rasterio.warp import transform as transform_coords

CSV_PATH = "data/candidate_scenes.csv"
RAW_DIR = "data/raw"
COLLECTION = "COPERNICUS/S2_SR_HARMONIZED"
EXPORT_BANDS = ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12", "SCL"]
CRS = "EPSG:32737"
SCALE = 10  # metres


def aoi_grid(bounds, crs=CRS, res=SCALE):
    """The pixel grid covering the AOI: its lon/lat edges projected to `crs`
    and snapped outward to whole `res` pixels. For the Lumora AOI this is the
    grid of every existing raw scene (origin 538470 E, 9317110 N; 603 x 599)."""
    west, south, east, north = bounds
    t = np.linspace(0.0, 1.0, 101)
    lons = np.concatenate([west + (east - west) * t, np.full_like(t, east),
                           east - (east - west) * t, np.full_like(t, west)])
    lats = np.concatenate([np.full_like(t, south), south + (north - south) * t,
                           np.full_like(t, north), north - (north - south) * t])
    xs, ys = transform_coords("EPSG:4326", crs, lons.tolist(), lats.tolist())
    x0 = math.floor(min(xs) / res) * res
    x1 = math.ceil(max(xs) / res) * res
    y0 = math.floor(min(ys) / res) * res
    y1 = math.ceil(max(ys) / res) * res
    return {"x0": x0, "y_top": y1, "width": int((x1 - x0) // res), "height": int((y1 - y0) // res)}


def scene_image(ee, aoi_ee, date):
    """The scene used for a date: first image of the collection on that day."""
    next_day = (datetime.strptime(date, "%Y-%m-%d") + timedelta(days=1)).strftime("%Y-%m-%d")
    image = ee.ImageCollection(COLLECTION).filterBounds(aoi_ee).filterDate(date, next_day).first()
    return image.select(EXPORT_BANDS[:-1]).addBands(image.select("SCL").toUint16())


def download_scene(ee, image, grid, out_path):
    """Download one scene on `grid` with computePixels and write it in the
    same GeoTIFF layout as the Drive exports (tiled, LZW, band names)."""
    request = {
        "expression": image,
        "fileFormat": "GEO_TIFF",
        "grid": {
            "dimensions": {"width": grid["width"], "height": grid["height"]},
            "affineTransform": {"scaleX": SCALE, "shearX": 0, "translateX": grid["x0"],
                                "shearY": 0, "scaleY": -SCALE, "translateY": grid["y_top"]},
            "crsCode": CRS,
        },
    }
    payload = ee.data.computePixels(request)
    with rasterio.MemoryFile(payload) as mem, mem.open() as src:
        data = src.read()
        profile = src.profile
    if data.shape != (len(EXPORT_BANDS), grid["height"], grid["width"]):
        raise RuntimeError(f"unexpected array shape {data.shape}")

    profile.update(driver="GTiff", dtype="uint16", nodata=None, compress="lzw",
                   tiled=True, blockxsize=256, blockysize=256, interleave="pixel")
    tmp_path = out_path + ".part"
    with rasterio.open(tmp_path, "w", **profile) as dst:
        dst.write(data.astype(np.uint16))
        dst.descriptions = tuple(EXPORT_BANDS)
    os.replace(tmp_path, out_path)


def start_drive_export(ee, image, aoi_ee, scene_name):
    task = ee.batch.Export.image.toDrive(
        image=image, description=scene_name, folder="Lumora",
        region=aoi_ee, scale=SCALE, crs=CRS,
    )
    task.start()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scenes", nargs="*", help="scene names to fetch (default: every pending scene)")
    parser.add_argument("--drive", action="store_true", help="start Google Drive export tasks instead of downloading")
    parser.add_argument("--out-dir", default=RAW_DIR, help=f"where downloads go (default: {RAW_DIR})")
    parser.add_argument("--overwrite", action="store_true", help="download even if the file already exists")
    args = parser.parse_args()

    import ee
    from config import AOI_BOUNDS, GEE_PROJECT_ID
    ee.Initialize(project=GEE_PROJECT_ID)
    aoi_ee = ee.Geometry.Rectangle(AOI_BOUNDS)

    with open(CSV_PATH, newline="") as f:
        rows = list(csv.DictReader(f))
    if args.scenes:
        by_name = {r["scene_name"]: r for r in rows}
        missing = [s for s in args.scenes if s not in by_name]
        if missing:
            sys.exit(f"Not in {CSV_PATH}: {', '.join(missing)}")
        todo = [by_name[s] for s in args.scenes]
    else:
        todo = [r for r in rows if r["status"] == "pending"]
    print(f"{len(todo)} scene(s) to {'export to Drive' if args.drive else 'download'}\n")

    grid = aoi_grid(AOI_BOUNDS)
    os.makedirs(args.out_dir, exist_ok=True)
    for r in todo:
        scene_name, date = r["scene_name"], r["date"]
        image = scene_image(ee, aoi_ee, date)
        if args.drive:
            start_drive_export(ee, image, aoi_ee, scene_name)
            print(f"Started Drive export: {scene_name} ({date})")
            continue
        out_path = os.path.join(args.out_dir, f"{scene_name}.tif")
        if os.path.exists(out_path) and not args.overwrite:
            print(f"Skipping {scene_name}: {out_path} already exists")
            continue
        download_scene(ee, image, grid, out_path)
        print(f"Downloaded {scene_name} ({date}) -> {out_path}")

    if args.drive:
        print("\nExports started. Download them from the Lumora folder in Google Drive into data/raw/.")
    else:
        print("\nDone. Next: python scripts/batch_preprocess.py")


if __name__ == "__main__":
    main()
