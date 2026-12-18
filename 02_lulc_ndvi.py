"""
02_lulc_ndvi.py
-----------------
STAGE 2 of the gully erosion susceptibility workflow.

What this script does:
  1. Loads Sentinel-2 bands (resamples all to 10m if needed)
  2. Computes NDVI from Red (B04) and NIR (B08) bands
  3. Reclassifies NDVI into 4 vegetation density classes
  4. Trains a Random Forest classifier on your digitized training
     polygons (Phase 7 of GUIDE.md) and classifies the full scene
     into 5 LULC classes
  5. Reports classification accuracy and Kappa coefficient
  6. Saves NDVI, NDVI-reclass, and LULC rasters to data/processed/

Run after Phase 4 (Sentinel-2 download) and Phase 7 (training
polygons) of GUIDE.md are complete.
"""

import os
import numpy as np
import rasterio
from rasterio.warp import reproject, Resampling, calculate_default_transform
import geopandas as gpd
from rasterio.features import rasterize
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, cohen_kappa_score, classification_report

# ── CONFIG ────────────────────────────────────────────────────────────────
S2_DIR = "data/raw/sentinel2"
TRAINING_PATH = "training/training_points.gpkg"
DEM_REF_PATH = "data/processed/dem.tif"   # used as the reference grid
OUT_DIR = "data/processed"
TARGET_CRS = "EPSG:32632"

BAND_FILES = {
    "B02": None, "B03": None, "B04": None,
    "B08": None, "B11": None, "B12": None,
}

os.makedirs(OUT_DIR, exist_ok=True)


def find_band_files():
    """Auto-detect band files in the Sentinel-2 raw folder by name match."""
    for fname in os.listdir(S2_DIR):
        for band in BAND_FILES:
            if band in fname and (fname.endswith(".tif") or fname.endswith(".jp2")):
                BAND_FILES[band] = os.path.join(S2_DIR, fname)
    missing = [b for b, p in BAND_FILES.items() if p is None]
    if missing:
        raise FileNotFoundError(
            f"Could not auto-find these bands in {S2_DIR}: {missing}\n"
            "Rename your downloaded band files to include 'B02','B03', etc."
        )
    print("Found bands:", {k: os.path.basename(v) for k, v in BAND_FILES.items()})


def load_band_on_reference_grid(path, ref_meta):
    """Read a band and resample/reproject it onto the reference (DEM) grid."""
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


def compute_ndvi(ref_meta):
    print("Step 1: Computing NDVI...")
    red = load_band_on_reference_grid(BAND_FILES["B04"], ref_meta)
    nir = load_band_on_reference_grid(BAND_FILES["B08"], ref_meta)

    ndvi = (nir - red) / (nir + red + 1e-10)
    ndvi = np.clip(ndvi, -1, 1)

    out_path = os.path.join(OUT_DIR, "ndvi.tif")
    p = ref_meta.copy()
    p.update(dtype="float32", count=1, nodata=-9999)
    with rasterio.open(out_path, "w", **p) as dst:
        dst.write(ndvi.astype("float32"), 1)
    print(f"   Saved: {out_path}")
    print(f"   NDVI range: {ndvi.min():.2f} to {ndvi.max():.2f}, mean: {ndvi.mean():.2f}")

    # Reclassify into 4 classes: non-veg < bare/sparse < moderate < well-vegetated
    classes = np.ones_like(ndvi)
    classes[(ndvi >= 0.1) & (ndvi < 0.3)] = 2
    classes[(ndvi >= 0.3) & (ndvi < 0.5)] = 3
    classes[ndvi >= 0.5] = 4

    out_path2 = os.path.join(OUT_DIR, "ndvi_reclass.tif")
    with rasterio.open(out_path2, "w", **p) as dst:
        dst.write(classes.astype("float32"), 1)
    print(f"   Saved: {out_path2}")

    return ndvi


def classify_lulc(ref_meta):
    print("Step 2: Training Random Forest LULC classifier...")

    bands = []
    for b in ["B02", "B03", "B04", "B08", "B11", "B12"]:
        bands.append(load_band_on_reference_grid(BAND_FILES[b], ref_meta))
    stack = np.stack(bands, axis=-1)  # shape: (rows, cols, 6)

    rows, cols, n_bands = stack.shape

    # Rasterize training polygons to the same grid
    training = gpd.read_file(TRAINING_PATH).to_crs(ref_meta["crs"])
    shapes = [(geom, val) for geom, val in zip(training.geometry, training["class_id"])]
    label_raster = rasterize(
        shapes, out_shape=(rows, cols), transform=ref_meta["transform"], fill=0
    )

    # Build training samples
    mask_ = label_raster > 0
    X = stack[mask_]
    y = label_raster[mask_]

    print(f"   Training samples: {len(y)} pixels across {len(np.unique(y))} classes")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )

    clf = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    kappa = cohen_kappa_score(y_test, y_pred)

    print(f"   Overall Accuracy: {acc:.3f}")
    print(f"   Kappa coefficient: {kappa:.3f}")
    report = classification_report(y_test, y_pred)
    print(report)

    # Save accuracy report
    acc_path = os.path.join("outputs", "tables", "lulc_accuracy.txt")
    os.makedirs(os.path.dirname(acc_path), exist_ok=True)
    with open(acc_path, "w") as f:
        f.write(f"Overall Accuracy: {acc:.3f}\n")
        f.write(f"Kappa coefficient: {kappa:.3f}\n\n")
        f.write(report)
    print(f"   Saved: {acc_path}")

    # Classify the full image
    flat_stack = stack.reshape(-1, n_bands)
    valid = ~np.isnan(flat_stack).any(axis=1)
    predictions = np.zeros(flat_stack.shape[0], dtype="uint8")
    predictions[valid] = clf.predict(flat_stack[valid])
    lulc_map = predictions.reshape(rows, cols)

    out_path = os.path.join(OUT_DIR, "lulc.tif")
    p = ref_meta.copy()
    p.update(dtype="uint8", count=1, nodata=0)
    with rasterio.open(out_path, "w", **p) as dst:
        dst.write(lulc_map, 1)
    print(f"   Saved: {out_path}")

    # LULC class meaning: 1=Built-up 2=Forest 3=Cropland 4=Bare/Gully 5=Water
    # Susceptibility reclass: bare/built-up = high risk, forest = low risk
    lulc_susceptibility = {1: 4, 2: 1, 3: 3, 4: 5, 5: 2}
    lulc_reclass = np.zeros_like(lulc_map, dtype="float32")
    for cls, score in lulc_susceptibility.items():
        lulc_reclass[lulc_map == cls] = score

    out_path2 = os.path.join(OUT_DIR, "lulc_reclass.tif")
    p2 = ref_meta.copy()
    p2.update(dtype="float32", count=1, nodata=-9999)
    with rasterio.open(out_path2, "w", **p2) as dst:
        dst.write(lulc_reclass, 1)
    print(f"   Saved: {out_path2}")

    for cls in range(1, 6):
        pct = (lulc_map == cls).sum() / (lulc_map.size) * 100
        print(f"   LULC class {cls}: {pct:.1f}% of area")


if __name__ == "__main__":
    find_band_files()
    with rasterio.open(DEM_REF_PATH) as ref:
        ref_meta = ref.meta.copy()
    compute_ndvi(ref_meta)
    classify_lulc(ref_meta)
    print("\nStage 2 complete. Outputs in data/processed/ and outputs/tables/")
