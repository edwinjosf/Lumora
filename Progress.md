# Lumora — Progress Log

Running log of milestones for the Lumora project.

---

## Week 1-2: Environment & AOI Setup

- Environment set up (`hsi`, Python 3.11), all core packages verified
- Registered on all four data portals; GEE pipeline verified end-to-end
- AOI finalized: south-central Unguja, 6x6 km, validated for cropland
- First Sentinel-2 scene downloaded and verified (Jan 2025, <7% cloud)

## Week 3-4: Preprocessing Pipeline & Scene Collection

- Built full preprocessing pipeline: cloud masking (SCL-based),
  normalization, NDVI/NDWI/NDRE/EVI computation — refactored into a
  reusable `preprocess_scene()` function
- Verified outputs visually (matplotlib previews) — real field
  boundaries, roads, and cloud patterns confirmed
- Ran the Sentinel-2 candidate hunt: 56 scenes evaluated across
  Jan 2025 - Aug 2026, only 7 passed the 20% AOI-masked threshold
  (~87.5% discard rate)
- **Key finding:** tile-level cloud % (Sentinel-2 metadata) does not
  reliably predict AOI-level cloud % — every candidate had to be
  downloaded and actually masked to know if it was usable
- **Key finding:** zero keeper scenes in Feb/Jun/Jul/Aug/Sep/Oct —
  points to a wet/cloudy season pattern for this AOI, not bad luck
- EnMAP evaluated via DLR EOC STAC API — only 2 scenes exist over this
  AOI, both ~100% cloud cover. Dropped from the pipeline
- Infrastructure hardening: centralized `config.py`/`config.example.py`,
  fixed script import paths, automated Drive sync via rclone,
  self-cleaning discard logic, scene log spreadsheet sync

## Week 5: Proxy Labelling & Training Data Prep

Field ground truth visits aren't currently possible, so training data
prep proceeded using a literature-threshold proxy-labelling approach
instead of waiting on field access.

- Defined 4 classes via NDVI/NDRE/NDWI thresholds (binary stress, no
  severity grading): `healthy`, `stressed`, `bare_soil`, `water`
- Built `build_proxy_labels.py` — sampled up to 300 points/class/scene
  across all 7 keeper scenes, min 3px spacing to reduce spatial
  autocorrelation
- Raw output: 6,315 points. `water` returned only 15 total (AOI has
  minimal open water) — dropped, too few to train/validate on
- Found 26 `bare_soil` points with anomalous negative NDVI, several
  recurring at the same coordinates across multiple scene dates —
  identified as a real small wet-soil/pond feature at the AOI edge, not
  a bug. Dropped for label cleanliness
- Final proxy-labelled set: 6,274 points (healthy 2,100 / stressed 2,100
  / bare_soil 2,074)
- Built `build_training_dataset.py` — joins raw 10 bands + EVI to each
  point, spatial-block train/val/test split (not random, per roadmap)
- First split attempt (6×6 grid, 36 blocks) produced class-imbalanced
  splits (test set 53% healthy vs. 33% expected) — a few spatially
  homogeneous blocks skewed random block assignment. Fixed by increasing
  to a 10×10 grid (100 blocks); rerun came back balanced
- **Output:** `data/processed/training_data/labelled_dataset.csv` —
  6,274 rows, ~72/14/14 train/val/test split
- Training data prep (roadmap Week 5 deliverable) is functionally
  complete. **Caveat:** labels are proxy/literature-derived, not
  field-verified — flagged in master file and to be mentioned in Friday
  report. Real ground truth still the goal once field access resumes;
  will replace/supplement proxy labels through the same pipeline when
  available

## Week 6-8: Baseline Modelling, Validation & Deep Learning

- Built `train_baseline_rf.py` — trained Random Forest on two feature
  sets: `full_with_indices` (includes ndvi/ndre/ndwi, val accuracy
  1.0000 — label leakage, kept only as a sanity check) and
  `leakage_safe` (10 raw bands + evi only, val accuracy 0.9929)
- Tuned `leakage_safe` model via GridSearchCV (PredefinedSplit
  respecting the spatial-block split). Best params: `max_depth=None,
  min_samples_leaf=1, n_estimators=100`
- **Test-set result:** accuracy 0.9865, Cohen's Kappa 0.9797. Only
  confusion is healthy↔stressed (12 pixels total) — expected, given
  `stressed` includes a red-edge-only boundary case. `bare_soil`
  perfectly separated
- Feature importance: EVI (0.295) and B4/red band (0.281) dominate —
  consistent with chlorophyll absorption and vegetation vigor
- Built `classify_scene.py` — applied model to full scene `S2_20251212`
  (0% masked): 74.59% healthy, 22.81% stressed, 2.61% bare_soil.
  Visually checked in QGIS
- **Finding (corrected 2026-08-18):** the `stressed` class forms a
  dense, structured grid-pattern cluster in the southern AOI. Initially
  logged as a settlement/built-up labelling limitation requiring a
  land-cover mask fix. On closer QGIS inspection with the satellite
  basemap alone (classified layer off), no structures or roads are
  present — the area is farmland, with the grid pattern coming from
  field boundaries or irrigation divisions. This is a genuine stressed-
  cropland cluster, not a labelling artifact. No mask fix needed; see
  Week 9-10 entry below for the correction and its downstream effects
- Added leave-one-block-out spatial CV (100 folds) to
  `train_baseline_rf.py`: mean accuracy 0.9903 (std 0.0141), mean Kappa
  0.9761 — close to the single-split test result, confirming the
  original split wasn't leaking adjacent-pixel information
- Added Producer's/User's Accuracy per class, confirming the same
  healthy↔stressed asymmetry in standard remote-sensing terms
- Built `train_cnn.py` — 1D CNN in PyTorch (same 11 leakage-safe
  features as RF): Conv1d(64)→ReLU→Conv1d(128)→ReLU→GlobalAvgPool→
  FC(64)→FC(3), Adam lr=1e-3, batch 64, early stopping on val loss.
  Training ran cleanly, early stopping at epoch 71 (best at epoch 61)
- **CNN test-set result:** accuracy 0.9876, Kappa 0.9814 — essentially
  at parity with RF (~0.1 point better). Expected given only 11 input
  features rather than the 200+ band hyperspectral input the CNN
  architecture is really designed for
- Wrote up full validation report (`docs/validation_report.md`):
  hyperparameters, test metrics, confusion matrix, Producer's/User's
  Accuracy, spatial CV, feature importance, error analysis, RF-vs-CNN
  comparison, proxy-labelling caveat
- Module 2 (flood detection) deferred per the roadmap's own official
  End-Wk-8 fallback ("drop flood, go deep on agriculture only") — not
  a missed deliverable
- **All four Weeks 6-8 roadmap rows now complete:** RF baseline, 1D
  CNN, flood detection (deferred per roadmap), model validation

## Week 9-10: Dashboard, Publication Maps & Visualization

- Built `app.py`, a Streamlit dashboard: Folium map with street/
  satellite basemap toggle, classified-scene raster overlay, live
  summary statistics (%healthy/%stressed/%bare_soil), spectral
  signature plot for clicked pixels (reads directly from the
  preprocessed 10-band raster), file upload for classifying a new
  preprocessed scene on the fly, and a date selector to classify-and-
  view any of the 7 keeper scenes on demand
- No module selector needed (flood dropped per Weeks 3-4 scope
  decision) — dashboard is agriculture-only by design
- Fixed three real bugs during the build: an unconditional default-
  scene reload was silently overwriting upload/date-selector results;
  the spectral signature panel was hardcoded to always read December's
  data regardless of which scene was displayed; the RF model's string
  class-label output needed mapping to the same integer codes
  `classify_scene.py` uses before the dashboard's colormap/stats logic
  could read it
- Built the publication-quality classified map in QGIS: 220×220mm
  square layout (matches the AOI's square footprint), north arrow,
  scale bar, manually-curated legend (3 classes only — auto-sync
  legend initially pulled in every loaded layer and unused palette
  indices, cleaned up), coordinate grid with decimal-degree labels on
  all 4 sides, and a data source attribution line (added after an
  initial review caught it was missing). Exported at 300 DPI as PNG
  and PDF to `docs/`
- Built `scripts/make_ndvi_animation.py`: renders all 7 keeper scenes'
  NDVI with a fixed color scale (so color is comparable across frames)
  and a burned-in date label (since the 7 scenes are unevenly spaced
  in time — gaps of 2-8 months, reflecting the known discard rate),
  stitched into `docs/ndvi_timeseries.gif`. Hit and fixed two bugs:
  the deprecated `matplotlib.cm.get_cmap()` API (replaced with
  `plt.colormaps[name]`), and unreliable per-frame GIF timing via
  `imageio.mimsave` (frames played far faster than the specified
  duration regardless of value — switched to PIL's `save_all`, which
  uses an unambiguous milliseconds unit and worked correctly)
- Captured dashboard screenshots to `docs/dashboard_screenshots/`:
  default view, spectral signature in use, date selector in use, file
  upload success state
- **Correction (2026-08-18):** re-examined the "settlement limitation"
  finding from Week 6-8 while planning a second publication map meant
  to illustrate it. Visual check in QGIS (satellite basemap only, no
  structures or roads visible in the grid-pattern area) showed it's
  farmland, not settlement. The planned second publication map (originally meant to show the
  settlement overlap) was not built, since its premise no longer
  holds — a different second map (e.g. static NDVI snapshot, or a
  zoomed figure on this cluster if its cause gets investigated later)
  remains a lower-priority open item
- **Roadmap Weeks 9-10 functionally complete** (dashboard, publication
  map, NDVI animation, screenshot documentation).
## 2026-12-14: Dashboard fixes and pipeline clean-up

- **Bug found and fixed: the dashboard counted cloud pixels as Stressed.**
  Cloud and shadow pixels are stored as missing values (NaN); the dashboard
  only treated all-zero pixels as no data, and the Random Forest returns a
  class even for missing values. On the 5 keeper scenes with cloud this
  raised the Stressed share, e.g. S2_20251205 showed 40.1% Stressed instead
  of 25.2%, S2_20250109 27.5% instead of 13.6%. The default scene
  (S2_20251212) has no cloud, so its numbers are unchanged. Training,
  evaluation and the saved classified map were not affected:
  `classify_scene.py` already masked these pixels.
- Dashboard: an upload that can't be used now shows a message and falls back
  to a keeper scene (it used to crash); the spectrum is read from the scene
  on screen, including uploads; map legend added; the spectrum panel shows
  the clicked pixel's predicted class and NDVI, and its line no longer joins
  865 nm to
  1610 nm, where no bands are used.
- New `lumora_core.py` holds the band order, index formulas, class codes and
  colours, and the classifier, so the scripts and the dashboard can't drift
  apart.
- Data download: `batch_export.py` now downloads scenes straight into
  `data/raw/` on the same 10 m grid (checked pixel-identical against the
  existing Drive exports); `--drive` keeps the old route.
  `list_candidate_scenes.py` lists scenes in one request instead of three
  per scene, and replaces `list_more_candidates.py` and `list_by_month.py`.
- `build_proxy_labels.py` now also writes `proxy_labels_final.csv` (the
  water / negative-NDVI bare-soil drop from Week 5 was a manual step).
- Checked: re-running preprocessing, labelling, dataset building and
  classification reproduces every existing output file exactly.
- **7 more keeper scenes (2026-12-14):** 4, 11 and 14 Jan, 3 Jun, 2 Aug,
  5 Nov and 30 Nov 2026, now in the dashboard's date list (14 dates in
  all). Two are new since the August check; the other five had been
  skipped because the shortlist went by cloud cover over the whole
  Sentinel-2 tile (about 110 km across) rather than the 6 km study area
  (e.g. 11 Jan 2026: tile 61% cloudy, study area 5.7%).
  `list_candidate_scenes.py --max-aoi-cloud` now filters by cloud over the
  study area. June and August 2026 are the first usable dry-season scenes.
  The model was **not** retrained: these scenes are classified by the
  existing model, and the training set is still the original 7 scenes.
  2 Aug 2026 has a brighter blue band than any other date (possibly haze)
  and the highest Stressed share (40%), so read it with some caution.
- **Public demo prep (2026-12-14):** the dashboard now runs without the
  project data: `demo_data.py` downloads a 54 MB pack (model + 14 scenes,
  built by `scripts/build_demo_data.py`) from a GitHub release and checks
  its checksum. A fresh clone with only `requirements.txt` installed gave
  the same numbers on all 14 dates as the full local data. Dates show as
  "30 Nov 2026", the date picker opens on 12 Dec 2025, uploads moved under
  "Try your own scene" with a sample scene to download, and raw exports
  (with the SCL band) can be uploaded too. README rewritten for visitors
  (Sentinel-2 is multispectral; flood monitoring and EnMAP noted as out of
  scope).
