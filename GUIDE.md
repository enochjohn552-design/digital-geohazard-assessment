# Orumba North Gully Erosion Susceptibility Workflow
### Complete Guide — From Raw Data to Final Results

This guide walks you from an empty folder to a finished, validated susceptibility map. Follow the phases in order. Each phase has a **checkpoint** — don't move to the next phase until your checkpoint passes.

---

## PHASE 0 — Verify Your Setup

Open Anaconda Prompt and run:

```bash
conda --version
python --version
```

Then create the project environment (skip if you already made `geoscience` earlier):

```bash
conda env create -f environment.yml
conda activate geoscience
```

**Checkpoint:** `python -c "import rasterio, geopandas, numpy, matplotlib, sklearn; print('All good')"` prints `All good`.

---

## PHASE 1 — Project Folder Structure

Run this once (creates everything automatically):

```bash
python 00_setup_project.py
```

This creates:

```
orumba_gully_workflow/
├── data/
│   ├── boundary/        ← LGA boundary polygon goes here
│   ├── raw/
│   │   ├── dem/          ← SRTM tile(s)
│   │   ├── sentinel2/    ← Band rasters
│   │   ├── rainfall/     ← CHIRPS tifs
│   │   ├── soil/         ← Soil shapefile/raster
│   │   └── osm/          ← Roads & streams
│   └── processed/        ← Script outputs land here automatically
├── training/             ← LULC training polygons go here
├── outputs/
│   ├── maps/
│   └── tables/
└── scripts/               ← the 01–05 scripts
```

---

## PHASE 2 — Get the Study Area Boundary

**Option A (fastest, recommended):**
1. Go to https://gadm.org/download_country.html
2. Country: Nigeria → Download the "Geopackage" format (contains all admin levels)
3. Open in QGIS: `Layer → Add Layer → Add Vector Layer` → pick the level-2 layer (LGAs)
4. Use **Select Features** or `Select by Expression`: `"NAME_2" = 'Orumba North'`
5. Right-click layer → Export → Save Selected Features As → save as
   `data/boundary/orumba_north_boundary.gpkg`

**Option B (if GADM naming doesn't match):**
- Use QuickOSM plugin in QGIS (see Phase 6) to query `admin_level=8` boundaries and find Orumba North manually, or digitize by tracing against Google Satellite using Figure 1 in Odunuga et al. (2019) as reference.

**Checkpoint:** Opening `orumba_north_boundary.gpkg` in QGIS shows a single polygon roughly matching the shape in Odunuga et al. (2019), Figure 1.

---

## PHASE 3 — Download the SRTM DEM

**Easiest option — OpenTopography (no tile-naming guesswork):**
1. Go to https://portal.opentopography.org/raster?opentopoID=OTSRTM.082015.4326.1
2. Under "Select Area", enter the bounding box:
   - North: `6.30`  South: `5.95`  East: `7.20`  West: `6.95`
   *(this generously covers Orumba North with margin)*
3. Output format: GeoTIFF → Submit
4. Download → save as `data/raw/dem/srtm_orumba.tif`

**Alternative — USGS EarthExplorer** (requires free account):
https://earthexplorer.usgs.gov → search "Orumba North, Nigeria" → Data Sets → Digital Elevation → SRTM → SRTM 1 Arc-Second Global → Results → Download GeoTIFF.

**Checkpoint:** `gdalinfo data/raw/dem/srtm_orumba.tif` runs without error and shows resolution ≈ 30m.

---

## PHASE 4 — Download Sentinel-2 Imagery

1. Go to https://browser.dataspace.copernicus.eu (free Copernicus Data Space account)
2. Draw a box around the same bounding coordinates as Phase 3
3. Search: Sentinel-2, Level-2A, cloud cover < 10%, date range **March–May** (dry-to-wet transition — best for distinguishing bare/vegetated land)
4. Pick the clearest scene → Download → select bands: **B02, B03, B04, B08, B11, B12**
5. Save all band files into `data/raw/sentinel2/`

**Checkpoint:** You have 6 `.jp2` or `.tif` files in `data/raw/sentinel2/`, one per band, all same date.

---

## PHASE 5 — Download Rainfall Data (CHIRPS)

**Easiest option — Climate Engine (no huge downloads):**
1. Go to https://climateengine.org → free account
2. Draw/upload your boundary → Dataset: CHIRPS Precipitation → Time range: 2015–2024, annual mean
3. Export as GeoTIFF → save as `data/raw/rainfall/chirps_mean_annual.tif`

**Alternative — direct CHIRPS download** (more manual):
https://data.chc.ucsb.edu/products/CHIRPS-2.0/africa_monthly/tifs/ — download ~10 years of monthly tifs and we'll average them in Script 03.

**Checkpoint:** One rainfall raster (or a folder of monthly rasters) sits in `data/raw/rainfall/`.

---

## PHASE 6 — Soil Data + Roads/Streams (OSM)

**Soil data:**
1. Go to https://soilgrids.org (ISRIC) → use the "Get Data" tool or WCS for: Sand, Silt, Clay, Organic Carbon (0–30cm depth) over your bounding box
2. Save rasters to `data/raw/soil/`

*(SoilGrids is more modern/precise than the old FAO DSMW used in the literature — we'll note this as an improvement in our Discussion section.)*

**Roads & Streams (OSM via QGIS):**
1. In QGIS: `Plugins → Manage and Install Plugins` → search **QuickOSM** → Install
2. Open QuickOSM panel → Key: `highway`, Value: *(blank = all roads)* → Area: type "Orumba North, Nigeria" → Run
3. Repeat with Key: `waterway` for streams
4. Export each result layer to `data/raw/osm/roads.gpkg` and `data/raw/osm/streams.gpkg`

**Checkpoint:** You can see roads and streams over your boundary in QGIS, roughly matching Odunuga et al. (2019) Figure 3 drainage pattern.

---

## PHASE 7 — Digitize LULC Training Polygons

The Random Forest LULC classifier needs labelled examples. In QGIS:

1. Load your Sentinel-2 true-colour composite (B04, B03, B02) as background
2. Create a new GeoPackage layer: `training/training_points.gpkg` with one integer field `class_id`
3. Digitize **10–15 small polygons per class**, using class codes:
   - `1` = Built-up
   - `2` = Forest
   - `3` = Cropland / light vegetation
   - `4` = Bare ground / gully scar
   - `5` = Water body
4. Save edits.

**Checkpoint:** `training_points.gpkg` has at least 50 polygons total spread across all 5 classes.

---

## PHASE 8 — Run the Scripts (In Order)

```bash
cd orumba_gully_workflow
python scripts/01_terrain_analysis.py
python scripts/02_lulc_ndvi.py
python scripts/03_soil_rainfall.py
python scripts/04_weighted_overlay.py
python scripts/05_validate_export.py
```

Each script prints progress and saves outputs to `data/processed/` and `outputs/`. Read the comments in each file — they explain every step.

**If a script errors:** copy the full error message and bring it back to me — I'll help debug it. Don't skip a failing step; each stage depends on the previous one's output.

---

## PHASE 9 — What To Bring Back To Me

Once all 5 scripts run successfully, send me:

1. **`outputs/tables/class_area_summary.csv`** — area (km²) and % per susceptibility class
2. **`outputs/tables/lulc_accuracy.txt`** — classification accuracy & Kappa coefficient
3. **`outputs/tables/validation_results.csv`** — GESI values at the known gully sites
4. **`outputs/maps/gesi_susceptibility_map.png`** — the final map image
5. Any other printed terminal output you find interesting (min/max/mean slope, NDVI range, etc.)

With these in hand, we write a **genuine, defensible Results section** — not invented numbers.

---

## Troubleshooting Notes

- **richdem won't install on Windows:** Not used in these scripts — we compute slope/curvature with pure NumPy (Horn's method), which is reliable everywhere.
- **CRS mismatches ("layers don't overlap"):** Every script reprojects to `EPSG:32632` (UTM 32N) automatically — make sure your boundary file isn't in a totally different CRS like EPSG:4326 without a defined projection.
- **Sentinel-2 bands are different resolutions** (10m vs 20m): Script 02 resamples everything to 10m automatically.
