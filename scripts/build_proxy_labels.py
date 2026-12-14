import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import rasterio
import pandas as pd

# The 7 scenes the current model was trained on. Kept as a fixed list, in this
# order, because the random sampling depends on it: re-running reproduces
# the existing labels exactly. Scenes added to data/candidate_scenes.csv later
# (from 2026-12-14) are not included until the model is retrained.
KEEPER_SCENES = [
    "S2_20250109", "S2_20251212", "S2_20250524",
    "S2_20250315", "S2_20251205", "S2_20260404", "S2_20251120",
]
CLASS_ORDER = ["healthy", "stressed", "bare_soil", "water"]

POINTS_PER_CLASS_PER_SCENE = 300
MIN_PIXEL_SPACING = 3  # pixels; avoids picking near-duplicate neighbours
RNG_SEED = 42

OUT_DIR = "data/processed/proxy_labels"
ALL_PATH = os.path.join(OUT_DIR, "proxy_labels_all_scenes.csv")
FINAL_PATH = os.path.join(OUT_DIR, "proxy_labels_final.csv")


def load_index(scene_name, index_name):
    path = f"data/processed/{index_name}/{scene_name}.tif"
    with rasterio.open(path) as src:
        arr = src.read(1)
        transform = src.transform
        nodata = src.nodata
    return arr, transform, nodata


def classify_pixels(ndvi, ndre, ndwi, valid_mask):
    """Proxy class per pixel from index thresholds; "" where no class applies."""
    proxy = np.full(ndvi.shape, "", dtype=object)
    water = (ndwi > 0.3) & valid_mask
    bare = (ndvi < 0.2) & valid_mask & ~water
    healthy = (ndvi > 0.6) & (ndre > 0.3) & valid_mask & ~water & ~bare
    stressed_mid = (ndvi >= 0.3) & (ndvi <= 0.6) & valid_mask & ~water & ~bare
    stressed_edge = (ndvi > 0.6) & (ndre < 0.3) & valid_mask & ~water & ~bare
    stressed = stressed_mid | stressed_edge

    proxy[water] = "water"
    proxy[bare] = "bare_soil"
    proxy[healthy] = "healthy"
    proxy[stressed] = "stressed"
    return proxy


def spaced_sample(candidate_rows, candidate_cols, n, spacing, rng, shape):
    """Visit candidates in a random order and keep one unless an already kept
    point lies within (spacing - 1) pixels of it in both row and column.

    A grid of blocked pixels replaces comparing each candidate with every kept
    point; the picks and the random draws are the same as before.
    """
    blocked = np.zeros(shape, dtype=bool)
    reach = spacing - 1
    chosen_r, chosen_c = [], []
    order = rng.permutation(len(candidate_rows))
    for idx in order:
        r, c = int(candidate_rows[idx]), int(candidate_cols[idx])
        if not blocked[r, c]:
            chosen_r.append(r)
            chosen_c.append(c)
            blocked[max(r - reach, 0):r + reach + 1, max(c - reach, 0):c + reach + 1] = True
        if len(chosen_r) >= n:
            break
    return np.array(chosen_r, dtype=np.int64), np.array(chosen_c, dtype=np.int64)


def process_scene(scene_name, rng):
    ndvi, transform, nodata = load_index(scene_name, "ndvi")
    ndre, _, _ = load_index(scene_name, "ndre")
    ndwi, _, _ = load_index(scene_name, "ndwi")

    valid_mask = ~np.isnan(ndvi) & ~np.isnan(ndre) & ~np.isnan(ndwi)
    if nodata is not None:
        valid_mask &= (ndvi != nodata)

    proxy = classify_pixels(ndvi, ndre, ndwi, valid_mask)

    frames = []
    for cls in CLASS_ORDER:
        cand_r, cand_c = np.where(proxy == cls)
        if len(cand_r) == 0:
            print(f"  {scene_name}: no pixels found for class '{cls}' — skipping")
            continue
        sel_r, sel_c = spaced_sample(cand_r, cand_c, POINTS_PER_CLASS_PER_SCENE,
                                     MIN_PIXEL_SPACING, rng, ndvi.shape)
        # Pixel-centre coordinates in the scene CRS (UTM 37S). The columns are
        # named lat/lon for historical reasons but hold northing/easting (m).
        xs, ys = rasterio.transform.xy(transform, sel_r, sel_c)
        frames.append(pd.DataFrame({
            "scene_name": scene_name, "row": sel_r, "col": sel_c,
            "lat": np.asarray(ys, dtype=np.float64), "lon": np.asarray(xs, dtype=np.float64),
            "ndvi": ndvi[sel_r, sel_c], "ndre": ndre[sel_r, sel_c], "ndwi": ndwi[sel_r, sel_c],
            "proxy_class": cls,
        }))
        print(f"  {scene_name}: {cls} -> {len(sel_r)} points sampled ({len(cand_r)} candidates)")
    return frames


def final_labels(df):
    """The cleaned set used for training (see Progress.md, proxy labels):
    drop water (only 15 points, too few to train on) and bare-soil points with
    negative NDVI (a small wet-soil/pond feature at the AOI edge)."""
    keep = (df["proxy_class"] != "water") & ~((df["proxy_class"] == "bare_soil") & (df["ndvi"] < 0))
    return df[keep]


def main():
    rng = np.random.default_rng(RNG_SEED)
    frames = []
    for scene_name in KEEPER_SCENES:
        print(f"Processing {scene_name}...")
        frames.extend(process_scene(scene_name, rng))

    df = pd.concat(frames, ignore_index=True)
    os.makedirs(OUT_DIR, exist_ok=True)
    df.to_csv(ALL_PATH, index=False)
    print(f"\nSaved {len(df)} total points to {ALL_PATH}")
    print(df["proxy_class"].value_counts())

    final = final_labels(df)
    final.to_csv(FINAL_PATH, index=False)
    print(f"\nSaved {len(final)} cleaned points to {FINAL_PATH} "
          f"(dropped {len(df) - len(final)}: water and negative-NDVI bare soil)")


if __name__ == "__main__":
    main()
