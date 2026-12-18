"""
03_soil_rainfall.py
----------------------
STAGE 3 of the gully erosion susceptibility workflow.

What this script does:
  1. Loads soil texture rasters (sand, silt, clay, organic carbon from
     SoilGrids) OR a soil polygon shapefile with K-factor attributes
  2. Computes the Williams (1995) K-factor formula if using SoilGrids
     raw texture data, OR rasterizes pre-assigned K values if using
     a polygon soil map
  3. Reclassifies erodibility into 5 susceptibility classes
  4. Loads and averages rainfall data (handles either a single mean
     raster or a folder of monthly rasters)
  5. Reclassifies rainfall into susceptibility classes

Run after Phase 5 and Phase 6 of GUIDE.md are complete.

NOTE: This script supports TWO soil data options - edit SOIL_MODE
below to match what you downloaded.
"""

import os
import glob
import numpy as np
import rasterio
from rasterio.warp import reproject, Resampling
from rasterio.features import rasterize
import geopandas as gpd

# ── CONFIG ────────────────────────────────────────────────────────────────
SOIL_MODE = "soilgrids"  # "soilgrids" or "polygon"
SOIL_DIR = "data/raw/soil"
RAINFALL_DIR = "data/raw/rainfall"
DEM_REF_PATH = "data/processed/dem.tif"
OUT_DIR = "data/processed"

os.makedirs(OUT_DIR, exist_ok=True)


def load_band_on_reference_grid(path, ref_meta):
    with rasterio.open(path) as src:
        dest = np.zeros((ref_meta["height"], ref_meta["width"]), dtype="float32")
        reproject(
            source=rasterio.band(src, 1),
            destination=dest,
            src_transform=src.transform,
            src_crs=src.crs,
            dst_transform=ref_meta["transform"],
            dst_crs=ref_meta["crs"],
            resampling=Resampling.bilinear,
        )
    return dest


# ── Williams (1995) K-factor formula ────────────────────────────────────
def williams_k_factor(sand, silt, clay, orgc):
    """
    sand, silt, clay given as % (0-100), orgc as % organic carbon.
    Returns K factor in ton.ha.hr / (MJ.mm), per Williams (1995),
    as applied by Ayadiuno et al. (2025).
    """
    f_sand = 0.2 + 0.3 * np.exp(-0.256 * sand * (1 - silt / 100))
    f_clay = (silt / (clay + silt)) ** 0.3
    f_orgc = 1 - (0.0256 * orgc) / (orgc + np.exp(3.72 - 2.95 * orgc))
    f_silt = 1 - (0.7 * (1 - sand / 100)) / (
        (1 - sand / 100) + np.exp(-5.51 + 22.9 * (1 - sand / 100))
    )
    k = f_sand * f_clay * f_orgc * f_silt * 0.1317
    return k


def process_soil_soilgrids(ref_meta):
    print("Step 1: Computing soil erodibility (K factor) from SoilGrids...")

    sand = load_band_on_reference_grid(
        glob.glob(os.path.join(SOIL_DIR, "*sand*.tif"))[0], ref_meta
    )
    silt = load_band_on_reference_grid(
        glob.glob(os.path.join(SOIL_DIR, "*silt*.tif"))[0], ref_meta
    )
    clay = load_band_on_reference_grid(
        glob.glob(os.path.join(SOIL_DIR, "*clay*.tif"))[0], ref_meta
    )
    orgc = load_band_on_reference_grid(
        glob.glob(os.path.join(SOIL_DIR, "*organic*.tif"))[0], ref_meta
    )

    # SoilGrids values often come in g/kg or g/100g *10 - check your download's
    # units and divide here if needed. Assuming already in % for this script.
    k_factor = williams_k_factor(sand, silt, clay, orgc)

    out_path = os.path.join(OUT_DIR, "soil_k.tif")
    p = ref_meta.copy()
    p.update(dtype="float32", count=1, nodata=-9999)
    with rasterio.open(out_path, "w", **p) as dst:
        dst.write(k_factor.astype("float32"), 1)
    print(f"   Saved: {out_path}")
    print(f"   K-factor range: {np.nanmin(k_factor):.4f} - {np.nanmax(k_factor):.4f}")

    return k_factor


def process_soil_polygon(ref_meta):
    print("Step 1: Rasterizing soil K-factor from polygon shapefile...")
    soil_path = glob.glob(os.path.join(SOIL_DIR, "*.gpkg")) + glob.glob(
        os.path.join(SOIL_DIR, "*.shp")
    )
    soil = gpd.read_file(soil_path[0]).to_crs(ref_meta["crs"])

    if "K_factor" not in soil.columns:
        raise ValueError(
            "Your soil polygon layer needs a 'K_factor' column. "
            "Assign K values per soil class first (see Table in "
            "Ayadiuno et al. 2025): Gleysols=0.02509, "
            "Dystric Fluvisols/Durisols=0.02515, "
            "Dystric Nitosols/Acrisols=0.02525"
        )

    shapes = [(geom, val) for geom, val in zip(soil.geometry, soil["K_factor"])]
    k_raster = rasterize(
        shapes, out_shape=(ref_meta["height"], ref_meta["width"]),
        transform=ref_meta["transform"], fill=0, dtype="float32"
    )

    out_path = os.path.join(OUT_DIR, "soil_k.tif")
    p = ref_meta.copy()
    p.update(dtype="float32", count=1, nodata=-9999)
    with rasterio.open(out_path, "w", **p) as dst:
        dst.write(k_raster, 1)
    print(f"   Saved: {out_path}")
    return k_raster


def reclassify_soil(k_factor, ref_meta):
    print("Step 2: Reclassifying soil erodibility into 5 classes...")
    valid = k_factor[k_factor > 0]
    breaks = np.quantile(valid, [0.2, 0.4, 0.6, 0.8]) if len(valid) > 0 else [0, 0, 0, 0]

    classes = np.ones_like(k_factor)
    classes[k_factor >= breaks[0]] = 2
    classes[k_factor >= breaks[1]] = 3
    classes[k_factor >= breaks[2]] = 4
    classes[k_factor >= breaks[3]] = 5

    out_path = os.path.join(OUT_DIR, "soil_reclass.tif")
    p = ref_meta.copy()
    p.update(dtype="float32", count=1, nodata=-9999)
    with rasterio.open(out_path, "w", **p) as dst:
        dst.write(classes.astype("float32"), 1)
    print(f"   Saved: {out_path}")


def process_rainfall(ref_meta):
    print("Step 3: Processing rainfall data...")

    rainfall_files = glob.glob(os.path.join(RAINFALL_DIR, "*.tif"))
    if not rainfall_files:
        raise FileNotFoundError(f"No .tif files found in {RAINFALL_DIR}")

    if len(rainfall_files) == 1:
        mean_rain = load_band_on_reference_grid(rainfall_files[0], ref_meta)
        print(f"   Using single rainfall raster: {os.path.basename(rainfall_files[0])}")
    else:
        print(f"   Averaging {len(rainfall_files)} monthly rasters...")
        stack = np.stack(
            [load_band_on_reference_grid(f, ref_meta) for f in rainfall_files]
        )
        mean_rain = np.mean(stack, axis=0)

    out_path = os.path.join(OUT_DIR, "rainfall_mean.tif")
    p = ref_meta.copy()
    p.update(dtype="float32", count=1, nodata=-9999)
    with rasterio.open(out_path, "w", **p) as dst:
        dst.write(mean_rain.astype("float32"), 1)
    print(f"   Saved: {out_path}")
    print(f"   Mean annual rainfall: {np.nanmean(mean_rain):.0f} mm "
          f"(literature value: ~1,800-1,870 mm)")

    # Reclassify into 4 classes per Joshua et al. (2025) breakpoints
    classes = np.ones_like(mean_rain)
    classes[mean_rain >= 1384] = 2
    classes[mean_rain >= 1408] = 3
    classes[mean_rain >= 1447] = 4

    out_path2 = os.path.join(OUT_DIR, "rainfall_reclass.tif")
    with rasterio.open(out_path2, "w", **p) as dst:
        dst.write(classes.astype("float32"), 1)
    print(f"   Saved: {out_path2}")


if __name__ == "__main__":
    with rasterio.open(DEM_REF_PATH) as ref:
        ref_meta = ref.meta.copy()

    if SOIL_MODE == "soilgrids":
        k_factor = process_soil_soilgrids(ref_meta)
    else:
        k_factor = process_soil_polygon(ref_meta)

    reclassify_soil(k_factor, ref_meta)
    process_rainfall(ref_meta)
    print("\nStage 3 complete. Outputs in data/processed/")
