"""Shared definitions for the Lumora crop-stress pipeline and dashboard.

The scripts and app.py import from here so the band order, the index formulas
and the class codes and colours are defined in one place.
"""
import csv
import os
import warnings

import numpy as np

# Sentinel-2 bands kept for the model, in the order the model was trained on.
BAND_NAMES = ("B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12")
# Approximate central wavelength of each band (nm).
BAND_WAVELENGTHS_NM = (492, 560, 665, 704, 740, 783, 833, 865, 1610, 2190)
# Model features: the 10 bands, then EVI.
FEATURE_NAMES = BAND_NAMES + ("evi",)

# Scene Classification Layer values treated as no data:
# 3 cloud shadow, 8 cloud (medium probability), 9 cloud (high probability), 10 thin cirrus.
SCL_MASK_CLASSES = (3, 8, 9, 10)
# Sentinel-2 L2A digital numbers -> surface reflectance (0-1).
REFLECTANCE_SCALE = 10000.0

# Class codes written to classified rasters. These match sorted(class names),
# which is the order the training scripts used for the confusion matrix.
CLASS_TO_INT = {"bare_soil": 0, "healthy": 1, "stressed": 2}
INT_TO_CLASS = {v: k for k, v in CLASS_TO_INT.items()}
CLASS_LABELS = {"bare_soil": "Bare soil", "healthy": "Healthy", "stressed": "Stressed"}
NODATA_CLASS = 255

SCENES_CSV = "data/candidate_scenes.csv"
PREPROCESSED_DIR = "data/processed/preprocessed"


def keeper_scenes(csv_path=SCENES_CSV, preprocessed_dir=PREPROCESSED_DIR):
    """Scenes marked 'keep' in the scene list that have a preprocessed file,
    oldest first. This grows as new scenes are added; the scenes the model was
    trained on are fixed separately (build_proxy_labels.KEEPER_SCENES)."""
    with open(csv_path, newline="") as f:
        names = [r["scene_name"] for r in csv.DictReader(f) if r["decision"] == "keep"]
    return sorted(n for n in names if os.path.exists(os.path.join(preprocessed_dir, f"{n}.tif")))


# Dashboard map colours (the original scheme): healthy green, stressed orange,
# bare soil brown.
CLASS_COLORS_HEX = {"healthy": "#228b22", "stressed": "#ff8c00", "bare_soil": "#8b5a2b"}


def hex_to_rgba(hex_color, alpha=255):
    h = hex_color.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4)) + (alpha,)


CLASS_COLORS_RGBA = {CLASS_TO_INT[c]: hex_to_rgba(h) for c, h in CLASS_COLORS_HEX.items()}


def band(stack, name):
    """Return one band of a (10, H, W) or (10,) reflectance array by name."""
    return stack[BAND_NAMES.index(name)]


# Index formulas. Kept exactly as preprocess_pipeline.py has always computed
# them (float32 arithmetic, no special handling of zero denominators), so the
# saved index rasters and the training data do not change.
def ndvi(stack):
    nir, red = band(stack, "B8"), band(stack, "B4")
    return (nir - red) / (nir + red)


def ndwi(stack):
    green, nir = band(stack, "B3"), band(stack, "B8")
    return (green - nir) / (green + nir)


def ndre(stack):
    nir_narrow, red_edge = band(stack, "B8A"), band(stack, "B5")
    return (nir_narrow - red_edge) / (nir_narrow + red_edge)


def evi(stack):
    nir, red, blue = band(stack, "B8"), band(stack, "B4"), band(stack, "B2")
    return np.clip(2.5 * (nir - red) / (nir + 6 * red - 7.5 * blue + 1), -1, 2.5)


INDEX_FUNCTIONS = {"ndvi": ndvi, "ndwi": ndwi, "ndre": ndre, "evi": evi}


def compute_indices(stack):
    """All four indices for a (10, H, W) reflectance stack, as float32 arrays."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return {name: f(stack).astype(np.float32) for name, f in INDEX_FUNCTIONS.items()}


def mask_and_scale(raw):
    """Raw 11-band export (B2..B12 + SCL, uint16) -> (reflectance, cloud_mask).

    reflectance is float32 (10, H, W) in 0-1 with cloud/shadow pixels set to NaN.
    """
    cloud_mask = np.isin(raw[-1], SCL_MASK_CLASSES)
    reflectance = raw[:-1].astype(np.float32)
    reflectance[:, cloud_mask] = np.nan
    reflectance /= REFLECTANCE_SCALE
    return reflectance, cloud_mask


def classify(model, stack, evi_arr=None):
    """Classify every pixel of a (10, H, W) reflectance stack.

    Returns a uint8 (H, W) array of class codes (CLASS_TO_INT). Pixels with any
    missing band (cloud or shadow mask) or with all bands zero get NODATA_CLASS
    instead of a prediction.
    """
    trained_on = getattr(model, "feature_names_in_", None)
    if trained_on is not None and tuple(trained_on) != FEATURE_NAMES:
        raise ValueError(f"Model expects features {list(trained_on)}, not {list(FEATURE_NAMES)}")
    if evi_arr is None:
        with np.errstate(divide="ignore", invalid="ignore"):
            evi_arr = evi(stack).astype(np.float32)
    n_bands, h, w = stack.shape
    features = np.empty((h * w, n_bands + 1), dtype=np.float32)
    features[:, :n_bands] = stack.reshape(n_bands, -1).T
    features[:, n_bands] = evi_arr.ravel()

    valid = ~np.isnan(features).any(axis=1) & (features[:, :n_bands] != 0).any(axis=1)
    out = np.full(h * w, NODATA_CLASS, dtype=np.uint8)
    if valid.any():
        # Same as model.predict (classes_[argmax(proba)]), without building an
        # array of class-name strings for every pixel.
        codes = np.array([CLASS_TO_INT[c] for c in model.classes_], dtype=np.uint8)
        with warnings.catch_warnings():
            # The feature order was checked above; a plain array avoids
            # building a 360,000-row DataFrame just to carry column names.
            warnings.filterwarnings("ignore", message="X does not have valid feature names")
            proba = model.predict_proba(features[valid])
        out[valid] = codes[proba.argmax(axis=1)]
    return out.reshape(h, w)
