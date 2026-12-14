import os
import sys

import numpy as np
import rasterio

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lumora_core import BAND_NAMES, compute_indices, mask_and_scale

INDEX_NAMES = ("ndvi", "ndwi", "ndre", "evi")


def preprocess_scene(scene_path, output_dir, scene_name):
    """
    Full preprocessing pipeline: cloud mask, normalize, compute indices.
    Outputs organized as: output_dir/preprocessed/, output_dir/ndvi/, etc.

    Args:
        scene_path: path to raw .tif (11 bands: B2-B12 + SCL)
        output_dir: base directory to save outputs (e.g. 'data/processed')
        scene_name: identifier used in output filenames (e.g. 'S2_20250109')

    Returns:
        dict with paths to all saved outputs
    """
    for sf in ("preprocessed",) + INDEX_NAMES:
        os.makedirs(f"{output_dir}/{sf}", exist_ok=True)

    with rasterio.open(scene_path) as src:
        data = src.read()
        profile = src.profile

    reflectance, cloud_mask = mask_and_scale(data)

    out_profile = profile.copy()
    out_profile.update({'count': len(BAND_NAMES), 'dtype': 'float32', 'nodata': np.nan})
    paths = {'base': f"{output_dir}/preprocessed/{scene_name}.tif"}
    with rasterio.open(paths['base'], 'w', **out_profile) as dst:
        dst.write(reflectance)
        dst.descriptions = BAND_NAMES

    indices = compute_indices(reflectance)
    idx_profile = profile.copy()
    idx_profile.update({'count': 1, 'dtype': 'float32', 'nodata': np.nan})
    for name in INDEX_NAMES:
        paths[name] = f"{output_dir}/{name}/{scene_name}.tif"
        with rasterio.open(paths[name], 'w', **idx_profile) as dst:
            dst.write(indices[name], 1)

    percent_masked = round(100 * cloud_mask.sum() / cloud_mask.size, 2)

    print(f"Processed {scene_name}: {percent_masked}% masked")
    for name in INDEX_NAMES:
        print(f"  {name.upper() + ' mean:':<11}{np.nanmean(indices[name]):.4f}")

    paths['percent_masked'] = percent_masked
    return paths
