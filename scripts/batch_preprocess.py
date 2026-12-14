import csv
import os
import shutil

from preprocess_pipeline import preprocess_scene

csv_path = "data/candidate_scenes.csv"
raw_dir = "data/raw"
output_dir = "data/processed"
DISCARD_THRESHOLD = 20.0

with open(csv_path, newline='') as f:
    rows = list(csv.DictReader(f))

updated_rows = []

for r in rows:
    scene_name = r['scene_name']
    raw_path = f"{raw_dir}/{scene_name}.tif"

    if r['status'] == 'processed':
        updated_rows.append(r)
        continue

    if not os.path.exists(raw_path):
        print(f"Skipping {scene_name}: raw file not found yet")
        updated_rows.append(r)
        continue

    print(f"\nProcessing {scene_name}...")
    result = preprocess_scene(raw_path, output_dir, scene_name)
    masked_pct = result['percent_masked']

    r['status'] = 'processed'
    r['masked_pct'] = masked_pct

    if masked_pct > DISCARD_THRESHOLD:
        r['decision'] = 'discard'
        print(f"  -> DISCARD ({masked_pct}% > {DISCARD_THRESHOLD}% threshold), removing raw + processed files")

        discard_dir = f"{raw_dir}/discarded"
        os.makedirs(discard_dir, exist_ok=True)
        shutil.move(raw_path, f"{discard_dir}/{scene_name}.tif")

        for sf in ['preprocessed', 'ndvi', 'ndwi', 'ndre', 'evi']:
            f_path = f"{output_dir}/{sf}/{scene_name}.tif"
            if os.path.exists(f_path):
                os.remove(f_path)
    else:
        r['decision'] = 'keep'
        print(f"  -> KEEP ({masked_pct}% <= {DISCARD_THRESHOLD}% threshold)")

    updated_rows.append(r)

fieldnames = ['scene_name', 'date', 'tile_cloud_pct', 'status', 'masked_pct', 'decision']
with open(csv_path, 'w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(updated_rows)

print("\nDone. CSV updated.")