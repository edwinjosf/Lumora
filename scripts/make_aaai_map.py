"""Regenerate the classified map at print size for the AAAI camera-ready (all text >= 7pt)."""
import os
import numpy as np
import rasterio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch, Rectangle

SCENE = "S2_20251212"
IN_PATH = f"data/processed/classified/{SCENE}_classified.tif"
OUT_PATH = f"docs/Lumora_ClassifiedMap_{SCENE}_aaai.jpg"
NODATA = 255

COLUMN_WIDTH_IN = 3.3   # AAAI single-column width, so fonts print at true size
FONT_PT = 8             # above the 7pt minimum

# Light / mid / dark so the classes stay distinct in grayscale
COLORS = {
    0: ("Bare soil", "#DEC496"),
    1: ("Healthy",   "#1B5E20"),
    2: ("Stressed",  "#E67814"),
}


def pixel_size_m(src):
    """Pixel width in metres, whether the raster is projected or in degrees."""
    xres = abs(src.transform.a)
    if src.crs and src.crs.is_geographic:
        lat = (src.bounds.top + src.bounds.bottom) / 2
        return xres * 111_320 * np.cos(np.radians(lat))
    return xres


def main():
    with rasterio.open(IN_PATH) as src:
        arr = src.read(1)
        px_m = pixel_size_m(src)

    data = np.ma.masked_equal(arr, NODATA)
    cmap = ListedColormap([COLORS[k][1] for k in sorted(COLORS)])
    cmap.set_bad("white")
    norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5], cmap.N)

    plt.rcParams.update({"font.size": FONT_PT, "font.family": "serif"})
    h, w = arr.shape
    legend_room_in = 0.35
    fig_h = COLUMN_WIDTH_IN * h / w + legend_room_in
    fig, ax = plt.subplots(figsize=(COLUMN_WIDTH_IN, fig_h))
    ax.imshow(data, cmap=cmap, norm=norm, interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])

    # 1 km scale bar, bottom-left
    bar_px = 1000 / px_m
    x0, y0 = w * 0.05, h * 0.92
    ax.add_patch(Rectangle((x0, y0), bar_px, h * 0.015, color="black"))
    ax.text(x0 + bar_px / 2, y0 - h * 0.01, "1 km", ha="center", va="bottom",
            bbox=dict(facecolor="white", edgecolor="none", pad=1))

    # North arrow, top-right
    ax.annotate("N", xy=(w * 0.93, h * 0.05), xytext=(w * 0.93, h * 0.16),
                ha="center", va="center", fontweight="bold",
                arrowprops=dict(arrowstyle="-|>", color="black", lw=1),
                bbox=dict(facecolor="white", edgecolor="none", pad=1))

    # Legend below the map, so it covers no data
    handles = [Patch(facecolor=c, edgecolor="black", linewidth=0.4, label=label)
               for label, c in (COLORS[k] for k in sorted(COLORS))]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False,
               handlelength=1.2, columnspacing=1.0)

    fig.subplots_adjust(left=0.01, right=0.99, top=0.995,
                        bottom=legend_room_in / fig_h)
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    fig.savefig(OUT_PATH, dpi=300, facecolor="white", pil_kwargs={"quality": 95})
    print(f"Wrote {OUT_PATH} (pixel size {px_m:.1f} m, scale bar {bar_px:.0f} px)")


if __name__ == "__main__":
    main()