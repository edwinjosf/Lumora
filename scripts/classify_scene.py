"""Write a classified map (GeoTIFF) for one or more preprocessed scenes.

    python scripts/classify_scene.py                 # S2_20251212 (the dashboard default)
    python scripts/classify_scene.py S2_20250109     # one or more named scenes
    python scripts/classify_scene.py --all           # every keeper scene
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import joblib
import numpy as np
import rasterio

from lumora_core import INT_TO_CLASS, NODATA_CLASS, classify

DEFAULT_SCENE = "S2_20251212"
KEEPER_SCENES = [
    "S2_20250109", "S2_20250315", "S2_20250524", "S2_20251120",
    "S2_20251205", "S2_20251212", "S2_20260404",
]
MODEL_PATH = "models/rf_baseline.pkl"
OUT_DIR = "data/processed/classified"


def classify_and_write(scene_name, model):
    base_path = f"data/processed/preprocessed/{scene_name}.tif"
    evi_path = f"data/processed/evi/{scene_name}.tif"
    out_path = f"{OUT_DIR}/{scene_name}_classified.tif"

    with rasterio.open(base_path) as src:
        bands = src.read()  # shape: (10, H, W)
        profile = src.profile
    with rasterio.open(evi_path) as src:
        evi = src.read(1)

    classified = classify(model, bands, evi)

    out_profile = profile.copy()
    out_profile.update({'count': 1, 'dtype': 'uint8', 'nodata': NODATA_CLASS})
    with rasterio.open(out_path, 'w', **out_profile) as dst:
        dst.write(classified, 1)
        dst.write_colormap(1, {
            0: (194, 143, 79, 255),   # bare_soil - brown
            1: (34, 139, 34, 255),    # healthy - green
            2: (255, 165, 0, 255),    # stressed - orange
            NODATA_CLASS: (0, 0, 0, 0),  # nodata - transparent
        })

    valid = classified != NODATA_CLASS
    print(f"{scene_name}: {valid.sum()} of {classified.size} pixels classified "
          f"({100 * valid.mean():.2f}%), the rest are cloud or shadow")
    counts = np.bincount(classified[valid], minlength=len(INT_TO_CLASS))
    for code, count in enumerate(counts):
        print(f"  {INT_TO_CLASS[code]}: {count} pixels ({100 * count / max(valid.sum(), 1):.2f}%)")
    print(f"  wrote {out_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scenes", nargs="*", help=f"scene names (default: {DEFAULT_SCENE})")
    parser.add_argument("--all", action="store_true", help="classify every keeper scene")
    args = parser.parse_args()
    scenes = KEEPER_SCENES if args.all else (args.scenes or [DEFAULT_SCENE])

    os.makedirs(OUT_DIR, exist_ok=True)
    model = joblib.load(MODEL_PATH)
    for scene_name in scenes:
        classify_and_write(scene_name, model)


if __name__ == "__main__":
    main()
