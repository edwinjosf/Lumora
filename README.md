# Lumora — crop-stress mapping from Sentinel-2

Lumora classifies Sentinel-2 satellite images of a 6 × 6 km study area in
Zanzibar, Tanzania, into **healthy vegetation**, **stressed vegetation** and
**bare soil** at 10 m resolution. The repository holds the full processing
pipeline (scene search and download, cloud masking, spectral indices,
labelling, Random Forest and CNN models) and an interactive dashboard.

[![Open the dashboard in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://lumora-crop.streamlit.app)

**Live demo: [lumora-crop.streamlit.app](https://lumora-crop.streamlit.app)**,
no sign-in needed. If nobody has used it for a while the app goes to sleep:
press the button on the page to wake it, then allow about a minute for the
first load.

![Lumora dashboard: classified map with legend and the share of each class](docs/dashboard_screenshots/dashboard_demo.jpg)

## Using the dashboard

1. **Pick a date.** There are 14 Sentinel-2 images from January 2025 to
   November 2026, each with less than 20% of the area under cloud.
2. **Read the map and the summary.** Each 10 m pixel is coloured by its
   predicted class. Cloud and shadow are left blank and are not counted in
   the percentages.
3. **Click anywhere on the map** to see that pixel's predicted class, NDVI
   and reflectance spectrum.

Under **Try your own scene** you can upload a Sentinel-2 GeoTIFF, or download
a sample there to see how it works.

### Run it on your own computer

```bash
git clone https://github.com/edwinjosf/Lumora.git
cd Lumora
pip install -r requirements.txt
streamlit run app.py
```

The first start downloads the demo data (about 54 MB: the trained model and
the 14 scenes) from this repository's releases and keeps it in `demo_data/`
for later runs.

## What's in the repository

| Path | Contents |
|---|---|
| `app.py` | the dashboard |
| `lumora_core.py` | band order, index formulas, class codes and colours, and the classifier, shared by the scripts and the dashboard |
| `demo_data.py` | fetches the demo data when the full project data isn't present |
| `scripts/` | the pipeline: scene search and download, preprocessing, labelling, training, evaluation |
| `data/aoi/` | study area boundary |
| `data/candidate_scenes.csv` | every Sentinel-2 date checked, with its cloud cover and keep/discard decision |
| `docs/` | validation report, maps and figures |
| `Progress.md` | project log |

The satellite data (`data/raw/`, `data/processed/`) and the trained models
(`models/`) are not stored in git.

## Running the pipeline

The pipeline needs the conda environment and a Google Earth Engine project:

```bash
conda env create -f environment-pipeline.yml
conda activate hsi
cp config.example.py config.py   # then set GEE_PROJECT_ID in config.py
```

Run the scripts from the repository root, in this order:

1. `scripts/list_candidate_scenes.py`: find Sentinel-2 dates with little cloud over the study area
2. `scripts/batch_export.py`: download them into `data/raw/`
3. `scripts/batch_preprocess.py`: mask cloud and shadow, scale to reflectance, compute NDVI, NDWI, NDRE and EVI, and discard scenes more than 20% masked
4. `scripts/build_proxy_labels.py`, then `scripts/build_training_dataset.py`: labelled points and a spatially blocked train / validation / test split
5. `scripts/train_baseline_rf.py`, `scripts/train_cnn.py`: the models
6. `scripts/classify_scene.py`: classified maps as GeoTIFFs

[CONTRIBUTING.md](CONTRIBUTING.md) has the details.

## Scope

Lumora uses Sentinel-2, a multispectral sensor (10 of its bands are used).
The original plan also covered flood monitoring and EnMAP hyperspectral
imagery: flood monitoring was dropped to focus on agriculture, and EnMAP had
no usable coverage of this study area.

## Data and credits

Contains modified Copernicus Sentinel data (2025–2026), accessed through
Google Earth Engine. Dashboard basemaps © CARTO, © OpenStreetMap contributors
and Esri.

## Licence

MIT. See [LICENSE](LICENSE).
