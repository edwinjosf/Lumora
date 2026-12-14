# Contributing to Lumora

---

## Workflow

1. Branch from `dev`, not `main` (create `dev` first if it doesn't exist yet)
2. Name branches: `feature/your-feature` or `fix/your-fix`
3. One experiment or pipeline stage per notebook where possible
4. Update `Progress.md` after any meaningful milestone
5. Open a PR into `dev` when ready (even solo, this keeps history clean)

---

## Adding a Notebook or Script

- Reusable logic goes in `scripts/`, not buried in a notebook
- Exploratory/one-off work stays in `notebooks/`
- Save any quantitative results to `results/` as a `.json` file
- Update `Progress.md`

---

## Environment Changes

### Update the environment
```bash
conda env update -f environment-pipeline.yml --prune
```

### Export the lockfile after any change
```bash
conda env export --no-builds > environment.lock.yml
```

### Commit both files together
```bash
git add environment-pipeline.yml environment.lock.yml
git commit -m "chore: update environment dependencies"
```

---

## Google Earth Engine Setup

### Project config
Scripts read your GEE project ID from `config.py`, which is gitignored (each
person's project ID stays local, never committed).

1. Copy the template: `cp config.example.py config.py`
2. Open `config.py` and set `GEE_PROJECT_ID` to your own GEE project ID
3. Never commit `config.py`

### Getting new scenes
The scripts run in this order:

```bash
python scripts/list_candidate_scenes.py --new-only --max-aoi-cloud 20 --add   # list dates, add them as 'pending'
python scripts/batch_export.py       # download pending scenes straight into data/raw/
python scripts/batch_preprocess.py   # cloud-mask, scale, compute indices; discard scenes >20% masked
python scripts/classify_scene.py --all   # optional: write classified maps for every keeper scene
```

New keeper scenes appear in the dashboard's date list automatically. They are
not used for training until `KEEPER_SCENES` in `build_proxy_labels.py` is
changed and the model is retrained.

`batch_export.py` downloads each scene on the fixed 10 m grid used by every
existing scene (UTM 37S, 603 x 599 pixels), so no Drive step is needed.

### The dashboard's demo data
When the full data isn't on the machine running `app.py` (for example on
Streamlit Community Cloud), the dashboard downloads a demo pack (the model
plus every keeper scene) from the GitHub release named in `demo_data.py` and
checks it against `DEMO_SHA256`. After adding scenes or retraining:

```bash
python scripts/build_demo_data.py --version v2   # writes dist/lumora-demo-data-v2.zip
```

Attach that zip to a new GitHub release tagged `demo-data-v2`, then update
`DEMO_URL`, `DEMO_SHA256` and `DEMO_SIZE_MB` in `demo_data.py` to match. The
build is deterministic: the same inputs give the same checksum.

### Deploying the dashboard
The live app, https://lumora-crop.streamlit.app, runs on Streamlit Community
Cloud: repository `edwinjosf/Lumora`, branch `main`, main file `app.py`,
Python 3.12. Pushing to `main` updates it. It installs `requirements.txt`,
which pins scikit-learn to the version the model was saved with.

Don't add an `environment.yml` at the top of the repository: Streamlit Cloud
would use it instead of `requirements.txt` and try to build the whole pipeline
environment, which stalls the deploy. That is why the conda file is called
`environment-pipeline.yml`.

#### Old route: Drive export
`python scripts/batch_export.py --drive` still starts Google Drive export tasks
(to a `Lumora` folder). To sync those down to `data/raw/` with `rclone`:

**One-time setup:**
```bash
brew install rclone
rclone config
```
Follow the prompts: new remote → name it `gdrive` → storage type `drive` →
leave client_id/secret blank → scope `1` (full access) → auto config `y`
(authorizes via browser) → not a team drive.

**Every time you export new scenes:**
```bash
rclone copy gdrive:Lumora data/raw/ --include "S2_*.tif" -P
```

---

## Commit Convention

Every commit message follows this format:

type: short description in present tense

| Type | When to use |
|------|-------------|
| `feat` | Adding something new (pipeline stage, model, script) |
| `fix` | Fixing something broken |
| `docs` | README, CONTRIBUTING, Progress.md |
| `results` | Logging experiment/validation outcomes |
| `refactor` | Restructuring code, no behavior change |
| `chore` | Environment, .gitignore, tooling, data folder setup |

---

## Platform Notes

### Mac (Apple Silicon)
Conda environment: `hsi`, Python 3.11. Run scripts from the terminal with
`conda activate hsi` rather than an IDE's Run button, to avoid interpreter
mismatches.

### CRS Reminders
- AOI shapefiles: EPSG:4326 (WGS84 lat/lon)
- Downloaded Sentinel-2 scenes: EPSG:32737 (UTM Zone 37S) — reproject anything
  before combining layers that don't match.

