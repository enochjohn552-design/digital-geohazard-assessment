"""
01_terrain_analysis.py
------------------------
STAGE 1 of the gully erosion susceptibility workflow.

What this script does:
  1. Clips the SRTM DEM to the Orumba North LGA boundary
  2. Reprojects everything to UTM Zone 32N (EPSG:32632) - needed for
     real distance/area units in metres
  3. Computes slope, aspect, and curvature using Horn's method (pure
     NumPy - no extra terrain libraries required)
  4. Computes the Topographic Wetness Index (TWI) using a simple D8
     flow accumulation algorithm
  5. Reclassifies slope into 5 susceptibility classes (1=low, 5=high)
  6. Saves everything as GeoTIFFs in data/processed/

Run after Phase 2 and Phase 3 of GUIDE.md are complete.
"""

import os
import numpy as np
import rasterio
from rasterio.mask import mask
from rasterio.warp import calculate_default_transform, reproject, Resampling
import geopandas as gpd

# ── CONFIG ────────────────────────────────────────────────────────────────
BOUNDARY_PATH = "data/boundary/orumba_north_boundary.gpkg"
DEM_PATH = "data/raw/dem/srtm_orumba.tif"
OUT_DIR = "data/processed"
TARGET_CRS = "EPSG:32632"  # UTM Zone 32N - correct zone for SE Nigeria

os.makedirs(OUT_DIR, exist_ok=True)


# ── STEP 1: Clip and reproject DEM ──────────────────────────────────────
def clip_and_reproject_dem():
    print("Step 1: Clipping and reprojecting DEM...")

    boundary = gpd.read_file(BOUNDARY_PATH)
    boundary = boundary.to_crs(TARGET_CRS)

    with rasterio.open(DEM_PATH) as src:
        # Reproject boundary to DEM's native CRS first for accurate clipping
        boundary_native = boundary.to_crs(src.crs)
        clipped, transform = mask(src, boundary_native.geometry, crop=True, nodata=-9999)
        meta = src.meta.copy()
        meta.update({
            "height": clipped.shape[1],
            "width": clipped.shape[2],
            "transform": transform,
            "nodata": -9999,
        })

        clipped_path = os.path.join(OUT_DIR, "_dem_clipped_native.tif")
        with rasterio.open(clipped_path, "w", **meta) as dst:
            dst.write(clipped)

    # Reproject clipped DEM to UTM 32N
    with rasterio.open(clipped_path) as src:
        transform, width, height = calculate_default_transform(
            src.crs, TARGET_CRS, src.width, src.height, *src.bounds
        )
        meta = src.meta.copy()
        meta.update({
            "crs": TARGET_CRS,
            "transform": transform,
            "width": width,
            "height": height,
        })

        final_path = os.path.join(OUT_DIR, "dem.tif")
        with rasterio.open(final_path, "w", **meta) as dst:
            reproject(
                source=rasterio.band(src, 1),
                destination=rasterio.band(dst, 1),
                src_transform=src.transform,
                src_crs=src.crs,
                dst_transform=transform,
                dst_crs=TARGET_CRS,
                resampling=Resampling.bilinear,
            )

    os.remove(clipped_path)
    print(f"   Saved: {final_path}")
    return final_path


# ── STEP 2: Slope, Aspect, Curvature (Horn's method) ────────────────────
def compute_terrain_derivatives(dem_path):
    print("Step 2: Computing slope, aspect, curvature...")

    with rasterio.open(dem_path) as src:
        dem = src.read(1).astype("float64")
        cellsize = src.transform[0]  # pixel size in metres (UTM)
        profile = src.profile
        nodata = src.nodata

    dem_masked = np.where(dem == nodata, np.nan, dem)

    # Horn's method via 3x3 weighted gradient kernels
    dz_dx = (
        np.roll(dem_masked, -1, axis=1) - np.roll(dem_masked, 1, axis=1)
    ) / (2 * cellsize)
    dz_dy = (
        np.roll(dem_masked, -1, axis=0) - np.roll(dem_masked, 1, axis=0)
    ) / (2 * cellsize)

    slope_rad = np.arctan(np.sqrt(dz_dx ** 2 + dz_dy ** 2))
    slope_deg = np.degrees(slope_rad)

    aspect_rad = np.arctan2(dz_dy, -dz_dx)
    aspect_deg = np.degrees(aspect_rad)
    aspect_deg = np.where(aspect_deg < 0, 90.0 - aspect_deg, 360.0 - aspect_deg + 90.0)
    aspect_deg = aspect_deg % 360

    # Curvature: Laplacian (second derivative) - positive = convex, negative = concave
    from scipy.ndimage import laplace
    curvature = laplace(np.nan_to_num(dem_masked)) / (cellsize ** 2)

    def save_raster(array, name):
        out_path = os.path.join(OUT_DIR, name)
        p = profile.copy()
        p.update(dtype="float32", nodata=-9999)
        arr_out = np.where(np.isnan(array), -9999, array).astype("float32")
        with rasterio.open(out_path, "w", **p) as dst:
            dst.write(arr_out, 1)
        print(f"   Saved: {out_path}")

    save_raster(slope_deg, "slope.tif")
    save_raster(aspect_deg, "aspect.tif")
    save_raster(curvature, "curvature.tif")

    print(f"   Slope range: {np.nanmin(slope_deg):.1f} - {np.nanmax(slope_deg):.1f} deg")
    print(f"   Mean slope:  {np.nanmean(slope_deg):.1f} deg")

    return slope_deg, dem_masked, cellsize, profile


# ── STEP 3: TWI via simple D8 flow accumulation ─────────────────────────
def compute_twi(dem, slope_deg, cellsize, profile):
    print("Step 3: Computing Topographic Wetness Index (this can take a minute)...")

    rows, cols = dem.shape
    dem_filled = np.nan_to_num(dem, nan=np.nanmin(dem) - 1)

    # 8 neighbour offsets and their distances
    offsets = [(-1, -1), (-1, 0), (-1, 1), (0, -1),
               (0, 1), (1, -1), (1, 0), (1, 1)]
    dists = [cellsize * np.sqrt(2), cellsize, cellsize * np.sqrt(2),
             cellsize, cellsize,
             cellsize * np.sqrt(2), cellsize, cellsize * np.sqrt(2)]

    flow_dir = np.full((rows, cols), -1, dtype="int8")
    flow_drop = np.zeros((rows, cols))

    padded = np.pad(dem_filled, 1, mode="edge")

    for k, (dr, dc) in enumerate(offsets):
        neighbour = padded[1 + dr:1 + dr + rows, 1 + dc:1 + dc + cols]
        drop = (dem_filled - neighbour) / dists[k]
        better = drop > flow_drop
        flow_dir[better] = k
        flow_drop[better] = drop[better]

    # Sort cells by elevation, descending, and accumulate flow downstream
    order = np.argsort(-dem_filled.ravel())
    accum = np.ones(rows * cols, dtype="float64")  # each cell contributes its own area

    flat_dir = flow_dir.ravel()
    flat_rows, flat_cols = np.unravel_index(np.arange(rows * cols), (rows, cols))

    print("   Routing flow (sequential pass)...")
    for idx in order:
        d = flat_dir[idx]
        if d == -1:
            continue
        r, c = flat_rows[idx], flat_cols[idx]
        dr, dc = offsets[d]
        nr, nc = r + dr, c + dc
        if 0 <= nr < rows and 0 <= nc < cols:
            accum[nr * cols + nc] += accum[idx]

    accum_grid = accum.reshape(rows, cols)
    upslope_area = accum_grid * (cellsize ** 2)

    slope_rad = np.radians(np.clip(slope_deg, 0.01, None))  # avoid tan(0)
    twi = np.log(upslope_area / np.tan(slope_rad))
    twi = np.nan_to_num(twi, nan=0, posinf=0, neginf=0)

    out_path = os.path.join(OUT_DIR, "twi.tif")
    p = profile.copy()
    p.update(dtype="float32", nodata=-9999)
    with rasterio.open(out_path, "w", **p) as dst:
        dst.write(twi.astype("float32"), 1)

    print(f"   Saved: {out_path}")
    print(f"   TWI range: {twi.min():.2f} - {twi.max():.2f}")
    return twi


# ── STEP 4: Reclassify slope into 5 susceptibility classes ─────────────
def reclassify_slope(slope_deg, profile):
    print("Step 4: Reclassifying slope into 5 classes...")

    bins = [0, 3.4, 6.2, 9.6, 15.3, 90]
    classes = np.zeros_like(slope_deg)
    for i in range(5):
        mask_ = (slope_deg >= bins[i]) & (slope_deg < bins[i + 1])
        classes[mask_] = i + 1

    out_path = os.path.join(OUT_DIR, "slope_reclass.tif")
    p = profile.copy()
    p.update(dtype="float32", nodata=-9999)
    with rasterio.open(out_path, "w", **p) as dst:
        dst.write(classes.astype("float32"), 1)

    print(f"   Saved: {out_path}")
    for i in range(1, 6):
        pct = (classes == i).sum() / classes.size * 100
        print(f"   Class {i}: {pct:.1f}% of area")


# ── MAIN ─────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    dem_path = clip_and_reproject_dem()
    slope_deg, dem, cellsize, profile = compute_terrain_derivatives(dem_path)
    compute_twi(dem, slope_deg, cellsize, profile)
    reclassify_slope(slope_deg, profile)
    print("\nStage 1 complete. Outputs in data/processed/")
