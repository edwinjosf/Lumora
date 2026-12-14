import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import rasterio
import pandas as pd

PROXY_LABELS_PATH = "data/processed/proxy_labels/proxy_labels_final.csv"
OUTPUT_PATH = "data/processed/training_data/labelled_dataset.csv"

BAND_NAMES = ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12"]

# spatial blocking config
N_BLOCKS_PER_SIDE = 10          # 10x10 grid over the AOI -> 100 blocks total
TRAIN_FRAC = 0.70
VAL_FRAC = 0.15
# TEST_FRAC is the remainder (0.15)
RNG_SEED = 42


def load_preprocessed_stack(scene_name):
    path = f"data/processed/preprocessed/{scene_name}.tif"
    with rasterio.open(path) as src:
        stack = src.read()  # shape: (bands, H, W)
    return stack


def load_evi(scene_name):
    path = f"data/processed/evi/{scene_name}.tif"
    with rasterio.open(path) as src:
        evi = src.read(1)
    return evi


def build_dataset():
    points = pd.read_csv(PROXY_LABELS_PATH)
    print(f"Loaded {len(points)} labelled points across {points['scene_name'].nunique()} scenes")

    frames = []
    for scene_name, group in points.groupby("scene_name"):
        print(f"Extracting bands for {scene_name} ({len(group)} points)...")
        stack = load_preprocessed_stack(scene_name)
        evi = load_evi(scene_name)

        r = group["row"].to_numpy(dtype=np.int64)
        c = group["col"].to_numpy(dtype=np.int64)
        out = group[["scene_name", "row", "col", "lat", "lon", "proxy_class",
                     "ndvi", "ndre", "ndwi"]].copy()
        out["evi"] = evi[r, c]
        band_values = stack[:, r, c]  # shape: (bands, points)
        for band_name, values in zip(BAND_NAMES, band_values):
            out[band_name] = values
        frames.append(out)

    return pd.concat(frames, ignore_index=True)


def assign_spatial_blocks(df):
    """Assign each point to a spatial grid block based on lat/lon, so that
    train/val/test splits are done by whole blocks rather than individual
    points -- prevents nearby pixels leaking across splits."""
    lat_min, lat_max = df["lat"].min(), df["lat"].max()
    lon_min, lon_max = df["lon"].min(), df["lon"].max()

    lat_edges = np.linspace(lat_min, lat_max, N_BLOCKS_PER_SIDE + 1)
    lon_edges = np.linspace(lon_min, lon_max, N_BLOCKS_PER_SIDE + 1)

    lat_bin = np.clip(np.digitize(df["lat"], lat_edges) - 1, 0, N_BLOCKS_PER_SIDE - 1)
    lon_bin = np.clip(np.digitize(df["lon"], lon_edges) - 1, 0, N_BLOCKS_PER_SIDE - 1)

    df = df.copy()
    df["block_id"] = lat_bin * N_BLOCKS_PER_SIDE + lon_bin
    return df


def spatial_train_val_test_split(df, rng):
    df = assign_spatial_blocks(df)
    blocks = df["block_id"].unique()
    rng.shuffle(blocks)

    n_blocks = len(blocks)
    n_train = int(n_blocks * TRAIN_FRAC)
    n_val = int(n_blocks * VAL_FRAC)

    train_blocks = set(blocks[:n_train])
    val_blocks = set(blocks[n_train:n_train + n_val])
    test_blocks = set(blocks[n_train + n_val:])

    def label_split(block_id):
        if block_id in train_blocks:
            return "train"
        elif block_id in val_blocks:
            return "val"
        else:
            return "test"

    df["split"] = df["block_id"].apply(label_split)
    return df


def main():
    df = build_dataset()

    print("\nClass balance (full dataset):")
    print(df["proxy_class"].value_counts())

    rng = np.random.default_rng(RNG_SEED)
    df = spatial_train_val_test_split(df, rng)

    print(f"\nSpatial blocking: {N_BLOCKS_PER_SIDE * N_BLOCKS_PER_SIDE} total blocks")
    print("\nSplit sizes:")
    print(df["split"].value_counts())
    print("\nClass balance by split:")
    print(df.groupby(["split", "proxy_class"]).size().unstack(fill_value=0))

    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)
    print(f"\nSaved final labelled dataset to {OUTPUT_PATH} ({len(df)} rows)")


if __name__ == "__main__":
    main()
