"""List Sentinel-2 scenes over the AOI, least cloud over the AOI first.

For each scene, Earth Engine works out the share of the AOI hidden by cloud
or shadow, using the same Scene Classification classes that
preprocess_pipeline.py masks, so it predicts batch_preprocess.py's keep /
discard result before anything is downloaded. Tile-wide cloud cover is a
poor guide: the tile is about 110 km across and the AOI about 6 km.
Everything comes back in one request. Replaces the old
list_candidate_scenes / list_more_candidates / list_by_month scripts:

    python scripts/list_candidate_scenes.py                         # everything since 2025-01-01
    python scripts/list_candidate_scenes.py --new-only --limit 20   # skip dates already in the CSV
    python scripts/list_candidate_scenes.py --months 2,4,6 --per-month 15
    python scripts/list_candidate_scenes.py --new-only --max-aoi-cloud 20 --add
        # --add appends the listed dates to data/candidate_scenes.csv as 'pending',
        # ready for batch_export.py
"""
import argparse
import csv
import os
import sys
from collections import defaultdict
from datetime import date, datetime, timezone

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from batch_export import CRS, SCALE, aoi_grid
from lumora_core import SCL_MASK_CLASSES

CSV_PATH = "data/candidate_scenes.csv"
CSV_FIELDS = ["scene_name", "date", "tile_cloud_pct", "status", "masked_pct", "decision"]
COLLECTION = "COPERNICUS/S2_SR_HARMONIZED"
MIN_COVERAGE = 99.0  # % of the AOI an image must cover to count as a full scene


def fetch_scenes(ee, aoi_ee, start, end, aoi_pixels):
    """One request for every image over the AOI. Returns a list of
    (date 'YYYY-MM-DD', tile cloud %, AOI cloud/shadow %, AOI coverage %, product id),
    least AOI cloud first. AOI cloud is None if the image has no data over the AOI."""
    masked = list(SCL_MASK_CLASSES)

    def add_aoi_stats(img):
        bad = img.select("SCL").remap(masked, [1] * len(masked), 0).rename("bad")
        stats = bad.reduceRegion(ee.Reducer.mean().combine(ee.Reducer.count(), sharedInputs=True),
                                 aoi_ee, scale=SCALE, crs=CRS, maxPixels=1e9)
        return img.set({"aoi_bad": stats.get("bad_mean"), "aoi_count": stats.get("bad_count")})

    collection = ee.ImageCollection(COLLECTION).filterBounds(aoi_ee).filterDate(start, end).map(add_aoi_stats)
    columns = ["system:time_start", "CLOUDY_PIXEL_PERCENTAGE", "aoi_bad", "aoi_count", "PRODUCT_ID"]
    rows = collection.reduceColumns(ee.Reducer.toList(len(columns)), columns).get("list").getInfo()
    scenes = [(datetime.fromtimestamp(t / 1000, tz=timezone.utc).strftime("%Y-%m-%d"), float(tile),
               None if bad is None else 100 * bad, 100 * (count or 0) / aoi_pixels, pid)
              for t, tile, bad, count, pid in rows]
    return sorted(scenes, key=lambda s: (s[2] is None, s[2] or 0, s[0]))


def describe(scene):
    d, tile, aoi, cover, pid = scene
    aoi_text = "no data" if aoi is None else f"{aoi:5.1f}%"
    partial = f" | covers only {cover:.0f}% of AOI" if cover < MIN_COVERAGE else ""
    return f"{d} | AOI cloud: {aoi_text} | tile cloud: {tile:5.1f}%{partial} | {pid}"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--start", default="2025-01-01", help="first date (default 2025-01-01)")
    parser.add_argument("--end", default=date.today().isoformat(), help="end date, exclusive (default today)")
    parser.add_argument("--months", help="only these months, e.g. 2,4,6")
    parser.add_argument("--max-aoi-cloud", type=float,
                        help="only full-coverage scenes with at most this %% of the AOI under cloud or "
                             "shadow (batch_preprocess.py discards scenes above 20)")
    parser.add_argument("--max-cloud", type=float, help="only scenes with tile cloud cover at or below this %%")
    parser.add_argument("--new-only", action="store_true", help=f"skip dates already in {CSV_PATH}")
    parser.add_argument("--limit", type=int, help="show at most this many scenes")
    parser.add_argument("--per-month", type=int, help="show at most this many scenes per year-month, grouped by month")
    parser.add_argument("--add", action="store_true", help=f"append the listed dates to {CSV_PATH} as pending")
    args = parser.parse_args()

    import ee
    from config import AOI_BOUNDS, GEE_PROJECT_ID
    ee.Initialize(project=GEE_PROJECT_ID)
    aoi_ee = ee.Geometry.Rectangle(AOI_BOUNDS)

    grid = aoi_grid(AOI_BOUNDS)
    scenes = fetch_scenes(ee, aoi_ee, args.start, args.end, grid["width"] * grid["height"])
    print(f"Found {len(scenes)} scenes from {args.start} to {args.end}\n")

    known = set()
    if os.path.exists(CSV_PATH):
        with open(CSV_PATH, newline="") as f:
            known = {r["date"] for r in csv.DictReader(f)}

    months = {int(m) for m in args.months.split(",")} if args.months else None
    picked = [s for s in scenes
              if (months is None or int(s[0][5:7]) in months)
              and (args.max_cloud is None or s[1] <= args.max_cloud)
              and (args.max_aoi_cloud is None
                   or (s[2] is not None and s[2] <= args.max_aoi_cloud and s[3] >= MIN_COVERAGE))
              and not (args.new_only and s[0] in known)]

    if args.per_month:
        groups = defaultdict(list)
        for s in picked:
            groups[s[0][:7]].append(s)
        picked = []
        for month in sorted(groups):
            print(f"--- {month} ---")
            for scene in groups[month][:args.per_month]:
                print("  " + describe(scene))
                picked.append(scene)
    else:
        picked = picked[:args.limit] if args.limit else picked
        for scene in picked:
            print(describe(scene))
    print(f"\nListed {len(picked)} scenes")

    if args.add:
        # One row per date, added in date order: the listing with the least AOI cloud.
        new_rows, seen = [], set(known)
        for d, tile, _, _, _ in sorted(picked, key=lambda s: s[0]):
            if d in seen:
                continue
            seen.add(d)
            new_rows.append({"scene_name": f"S2_{d.replace('-', '')}", "date": d,
                             "tile_cloud_pct": round(tile, 2), "status": "pending",
                             "masked_pct": "", "decision": ""})
        write_header = not os.path.exists(CSV_PATH)
        with open(CSV_PATH, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
            if write_header:
                writer.writeheader()
            writer.writerows(new_rows)
        print(f"Added {len(new_rows)} pending scenes to {CSV_PATH}. Next: python scripts/batch_export.py")


if __name__ == "__main__":
    main()
