"""List Sentinel-2 scenes over the AOI, lowest tile cloud cover first.

Fetches the whole list from Earth Engine in one request. Replaces the old
list_candidate_scenes / list_more_candidates / list_by_month scripts:

    python scripts/list_candidate_scenes.py                         # everything since 2025-01-01
    python scripts/list_candidate_scenes.py --new-only --limit 20   # skip dates already in the CSV
    python scripts/list_candidate_scenes.py --months 2,4,6 --per-month 15
    python scripts/list_candidate_scenes.py --new-only --max-cloud 10 --add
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

CSV_PATH = "data/candidate_scenes.csv"
CSV_FIELDS = ["scene_name", "date", "tile_cloud_pct", "status", "masked_pct", "decision"]
COLLECTION = "COPERNICUS/S2_SR_HARMONIZED"


def fetch_scenes(ee, aoi_ee, start, end):
    """[(date 'YYYY-MM-DD', tile cloud %, product id)] for every image, one request."""
    collection = ee.ImageCollection(COLLECTION).filterBounds(aoi_ee).filterDate(start, end)
    columns = ["system:time_start", "CLOUDY_PIXEL_PERCENTAGE", "PRODUCT_ID"]
    rows = collection.reduceColumns(ee.Reducer.toList(len(columns)), columns).get("list").getInfo()
    scenes = [(datetime.fromtimestamp(t / 1000, tz=timezone.utc).strftime("%Y-%m-%d"), float(cloud), pid)
              for t, cloud, pid in rows]
    return sorted(scenes, key=lambda s: (s[1], s[0]))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--start", default="2025-01-01", help="first date (default 2025-01-01)")
    parser.add_argument("--end", default=date.today().isoformat(), help="end date, exclusive (default today)")
    parser.add_argument("--months", help="only these months, e.g. 2,4,6")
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

    scenes = fetch_scenes(ee, aoi_ee, args.start, args.end)
    print(f"Found {len(scenes)} scenes from {args.start} to {args.end}\n")

    known = set()
    if os.path.exists(CSV_PATH):
        with open(CSV_PATH, newline="") as f:
            known = {r["date"] for r in csv.DictReader(f)}

    months = {int(m) for m in args.months.split(",")} if args.months else None
    picked = [s for s in scenes
              if (months is None or int(s[0][5:7]) in months)
              and (args.max_cloud is None or s[1] <= args.max_cloud)
              and not (args.new_only and s[0] in known)]

    if args.per_month:
        groups = defaultdict(list)
        for s in picked:
            groups[s[0][:7]].append(s)
        picked = []
        for month in sorted(groups):
            print(f"--- {month} ---")
            for d, cloud, pid in groups[month][:args.per_month]:
                print(f"  {d} | tile cloud: {cloud:.2f}% | {pid}")
                picked.append((d, cloud, pid))
    else:
        picked = picked[:args.limit] if args.limit else picked
        for d, cloud, pid in picked:
            print(f"{d} | tile cloud: {cloud:.2f}% | {pid}")
    print(f"\nListed {len(picked)} scenes")

    if args.add:
        # One row per date: the lowest-cloud listing of that date.
        new_rows, seen = [], set(known)
        for d, cloud, _ in picked:
            if d in seen:
                continue
            seen.add(d)
            new_rows.append({"scene_name": f"S2_{d.replace('-', '')}", "date": d,
                             "tile_cloud_pct": round(cloud, 2), "status": "pending",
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
