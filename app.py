"""
Lumora Dashboard - classified map + summary stats + spectral signature
+ file upload + date selector for keeper scenes
Run with: streamlit run app.py
"""
import base64
import io
import os

import folium
import joblib
import numpy as np
import plotly.graph_objects as go
import rasterio
import streamlit as st
from PIL import Image
from rasterio.errors import RasterioIOError
from rasterio.transform import rowcol
from rasterio.warp import transform as transform_coords
from rasterio.warp import transform_bounds
from streamlit_folium import st_folium

from lumora_core import (BAND_NAMES, BAND_WAVELENGTHS_NM, CLASS_COLORS_HEX,
                         CLASS_COLORS_RGBA, CLASS_LABELS, INT_TO_CLASS,
                         NODATA_CLASS, PREPROCESSED_DIR, classify,
                         keeper_scenes, ndvi)

st.set_page_config(page_title="Lumora - Crop Stress Dashboard", layout="wide")

MODEL_PATH = "models/rf_baseline.pkl"
DEFAULT_SCENE = "S2_20251212"
# Every scene marked 'keep' in data/candidate_scenes.csv, so scenes added with
# the download scripts appear here without code changes.
AVAILABLE_SCENES = keeper_scenes()
NO_SCENE = "(none)"
CLASS_ORDER = ("healthy", "stressed", "bare_soil")  # legend and summary order
SWIR_START = BAND_NAMES.index("B11")  # the spectrum line breaks between B8A (865 nm) and B11 (1610 nm)


class SceneError(Exception):
    """A scene that can't be shown; the message is meant for the user."""


@st.cache_resource(show_spinner=False)
def load_model(path=MODEL_PATH):
    return joblib.load(path)


def overlay_data_url(classes):
    """Class codes -> transparent-background PNG data URL for the map overlay."""
    lut = np.zeros((256, 4), dtype=np.uint8)  # unlisted codes (incl. no data) stay transparent
    for code, rgba in CLASS_COLORS_RGBA.items():
        lut[code] = rgba
    buf = io.BytesIO()
    Image.fromarray(lut[classes], mode="RGBA").save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def prepare_scene(src):
    """Read a preprocessed scene (10 named bands, reflectance 0-1) from an open
    rasterio dataset, classify it, and return everything the page needs."""
    descriptions = src.descriptions or ()
    missing = [b for b in BAND_NAMES if b not in descriptions]
    if missing:
        raise SceneError(f"The file is missing band names {', '.join(missing)}. "
                         "Was it run through preprocess_pipeline.py?")
    if src.crs is None:
        raise SceneError("The file has no coordinate reference system, so it can't be placed on the map.")

    stack = src.read([descriptions.index(b) + 1 for b in BAND_NAMES], out_dtype="float32")
    if np.isnan(stack).all():
        raise SceneError("The file has no valid pixels.")
    if np.nanmedian(stack) > 2:
        raise SceneError("The values look like raw Sentinel-2 numbers (0-10000), not reflectance (0-1). "
                         "Run the scene through preprocess_pipeline.py first.")

    classes = classify(load_model(), stack)
    counts = np.bincount(classes.ravel(), minlength=256)
    return {
        "classes": classes,
        "bands": stack,
        "crs": src.crs.to_string(),
        "transform": src.transform,
        "bounds": transform_bounds(src.crs, "EPSG:4326", *src.bounds),  # west, south, east, north
        "overlay": overlay_data_url(classes),
        "counts": {INT_TO_CLASS[code]: int(counts[code]) for code in INT_TO_CLASS},
        "nodata": int(counts[NODATA_CLASS]),
    }


@st.cache_data(max_entries=8, show_spinner=False)  # each cached scene holds ~16 MB
def load_keeper_scene(scene_name):
    path = os.path.join(PREPROCESSED_DIR, f"{scene_name}.tif")
    try:
        with rasterio.open(path) as src:
            return prepare_scene(src)
    except RasterioIOError:
        raise SceneError(f"Scene data not found at {path}.")


@st.cache_data(max_entries=3, show_spinner=False)
def load_uploaded_scene(file_bytes):
    try:
        with rasterio.MemoryFile(file_bytes) as mem, mem.open() as src:
            return prepare_scene(src)
    except RasterioIOError:
        raise SceneError("The file could not be read as a GeoTIFF.")


def pixel_at(scene, lat, lon):
    """(row, col) of the scene pixel under a clicked lat/lon, or None if outside."""
    xs, ys = transform_coords("EPSG:4326", scene["crs"], [lon], [lat])
    row, col = rowcol(scene["transform"], xs[0], ys[0])
    height, width = scene["classes"].shape
    if 0 <= row < height and 0 <= col < width:
        return int(row), int(col)
    return None


def legend_html():
    swatch = "display:inline-block;width:14px;height:14px;border-radius:3px;margin-right:7px;vertical-align:-2px;"
    rows = "".join(
        f'<div><span style="{swatch}background:{CLASS_COLORS_HEX[c]}"></span>{CLASS_LABELS[c]}</div>'
        for c in CLASS_ORDER)
    rows += (f'<div><span style="{swatch}box-sizing:border-box;border:1.5px dashed #6b7280"></span>'
             'No data (cloud or shadow)</div>')
    return ('<div style="position:fixed;top:84px;left:10px;z-index:1000;'
            'background:rgba(255,255,255,0.92);color:#1f2937;padding:8px 11px;border-radius:6px;'
            'box-shadow:0 1px 4px rgba(0,0,0,0.3);font:13px/1.55 system-ui,-apple-system,sans-serif">'
            f'<div style="font-weight:600;margin-bottom:2px">Predicted class</div>{rows}</div>')


def spectrum_figure(values, color):
    """Reflectance by wavelength, with no line across the 865-1610 nm range
    where no bands are used."""
    def split(seq):
        return list(seq[:SWIR_START]) + [None] + list(seq[SWIR_START:])

    fig = go.Figure(go.Scatter(
        x=split(BAND_WAVELENGTHS_NM),
        y=split([float(v) for v in values]),
        text=split(BAND_NAMES),
        mode="lines+markers",
        connectgaps=False,
        line=dict(color=color, width=2),
        marker=dict(color=color, size=8),
        hovertemplate="%{text} (%{x} nm): %{y:.4f}<extra></extra>",
    ))
    fig.update_layout(
        xaxis_title="Wavelength (nm)",
        yaxis_title="Surface reflectance (0–1)",
        yaxis_rangemode="tozero",
        height=350,
        margin=dict(t=20),
    )
    return fig


st.title("Lumora — Crop Stress Detection Dashboard")
st.caption("Sentinel-2 based crop-stress classification, Zanzibar AOI")
st.divider()

uploaded_file = st.file_uploader(
    "Run prediction on a new preprocessed scene (.tif with B2-B12 + description tags)",
    type=["tif", "tiff"],
)

scene, scene_label = None, None
if uploaded_file is not None:
    try:
        with st.spinner("Classifying uploaded scene..."):
            scene = load_uploaded_scene(uploaded_file.getvalue())
        scene_label = f"{uploaded_file.name} (uploaded)"
        st.success(f"Classified {uploaded_file.name} — showing results below.")
    except SceneError as e:
        st.error(f"{e} Showing a keeper scene instead.")

st.divider()
st.subheader("Or select a keeper scene")
selected_scene = st.selectbox(
    "Choose a date to classify",
    options=[NO_SCENE] + AVAILABLE_SCENES,
    index=0,
    disabled=scene is not None,
    help="Remove the uploaded file to choose a keeper scene." if scene is not None else None,
)

if scene is None:
    scene_name = DEFAULT_SCENE if selected_scene == NO_SCENE else selected_scene
    try:
        with st.spinner(f"Classifying {scene_name}..."):
            scene = load_keeper_scene(scene_name)
    except SceneError as e:
        st.error(str(e))
        st.stop()
    if selected_scene == NO_SCENE:
        scene_label = f"{scene_name} (default)"
    else:
        scene_label = f"{scene_name} (from keeper scenes)"
        st.success(f"Showing {scene_name}")

st.divider()
west, south, east, north = scene["bounds"]

col_map, col_stats = st.columns([2, 1])

with col_map:
    st.subheader("Classified Map")
    m = folium.Map(location=[(south + north) / 2, (west + east) / 2], zoom_start=14, tiles=None)
    folium.TileLayer("CartoDB positron", name="Street Map").add_to(m)
    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        attr="Esri, Maxar, Earthstar Geographics",
        name="Satellite",
    ).add_to(m)
    folium.raster_layers.ImageOverlay(
        image=scene["overlay"],
        bounds=[[south, west], [north, east]],
        opacity=0.75,
        name="Classified crop stress",
    ).add_to(m)
    folium.LayerControl().add_to(m)
    m.get_root().html.add_child(folium.Element(legend_html()))

    # Only clicks come back to Python, so panning and zooming don't rerun the page.
    map_data = st_folium(m, key="map", height=550, use_container_width=True,
                         returned_objects=["last_clicked"], pixelated=True)

with col_stats:
    st.subheader("Summary Statistics")
    total = sum(scene["counts"].values())
    for cls in CLASS_ORDER:
        pct = 100 * scene["counts"][cls] / total if total > 0 else 0
        st.metric(CLASS_LABELS[cls], f"{pct:.2f}%")

    st.divider()
    nodata_pct = 100 * scene["nodata"] / (total + scene["nodata"])
    st.caption(f"Scene: {scene_label} · Total valid pixels: {total:,} · "
               f"Cloud or shadow (no data): {nodata_pct:.1f}% of the area")

st.divider()
st.subheader("Spectral Signature")

clicked = (map_data or {}).get("last_clicked")
if clicked:
    click_lat, click_lon = clicked["lat"], clicked["lng"]
    pixel = pixel_at(scene, click_lat, click_lon)
    if pixel is None:
        st.info("Clicked point is outside the scene — try another point.")
    elif scene["classes"][pixel] == NODATA_CLASS:
        st.info("Clicked pixel is cloud or shadow (no data) — try another point.")
    else:
        cls = INT_TO_CLASS[int(scene["classes"][pixel])]
        values = scene["bands"][:, pixel[0], pixel[1]]
        c1, c2, _ = st.columns([1, 1, 2])
        c1.metric("Predicted class", CLASS_LABELS[cls])
        c2.metric("NDVI", f"{float(ndvi(values)):.2f}")
        st.plotly_chart(spectrum_figure(values, CLASS_COLORS_HEX[cls]))
        st.caption(f"Clicked: {click_lat:.5f}, {click_lon:.5f}. The line breaks between "
                   "865 nm and 1610 nm because no bands are used in that range.")
else:
    st.info("Click a point on the map above to see its spectral signature.")
