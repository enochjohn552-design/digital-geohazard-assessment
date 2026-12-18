"""
05_validate_export.py
------------------------
STAGE 5 (final) of the gully erosion susceptibility workflow.

What this script does:
  1. Samples the final GESI map at known, real gully erosion site
     coordinates (sourced from Ayadiuno et al. 2025, Table 3 - the
     points falling within Orumba North LGA)
  2. Reports what % of known gully sites fall in High/Very High
     susceptibility classes (this is your model's accuracy check)
  3. Exports a summary CSV and an interactive HTML map (Folium) that
     anyone can open in a browser - no GIS software needed

Run after Stage 4 completes successfully.
"""

import os
import numpy as np
import pandas as pd
import rasterio
import geopandas as gpd
from shapely.geometry import Point
import folium

PROC_DIR = "data/processed"
OUT_TABLES = "outputs/tables"
OUT_MAPS = "outputs/maps"

os.makedirs(OUT_TABLES, exist_ok=True)
os.makedirs(OUT_MAPS, exist_ok=True)

# Known gully sites within / near Orumba North LGA, from Ayadiuno et al.
# (2025), Table 3, and cross-referenced against Odunuga et al. (2019).
# Format: (name, latitude, longitude)
GULLY_SITES = [
    ("Akpu, Orumba North", 6.042, 7.217),
    ("Obuagu Ufuma", 6.071, 7.180),
    ("Ufuma Gully Head", 6.072, 7.185),
    ("Nanka (I)", 6.080, 7.059),
    ("Nanka (II)", 6.043, 7.076),
    ("Ekwulobia (II)", 6.031, 7.093),
    ("Eziabor (I) Oko", 6.032, 7.093),
    ("Eziabor (II) Oko", 6.038, 7.093),
    ("Ezioko Oko", 6.040, 7.074),
    ("Oko Polytechnic", 6.060, 7.102),
]

CLASS_LABELS = {1: "Very Low", 2: "Low", 3: "Moderate", 4: "High", 5: "Very High"}


def validate_against_gully_sites():
    print("Step 1: Validating GESI against known gully erosion sites...")

    gdf = gpd.GeoDataFrame(
        [{"name": n, "lat": la, "lon": lo} for n, la, lo in GULLY_SITES],
        geometry=[Point(lo, la) for _, la, lo in GULLY_SITES],
        crs="EPSG:4326",
    )

    with rasterio.open(os.path.join(PROC_DIR, "gesi.tif")) as gesi_src, \
         rasterio.open(os.path.join(PROC_DIR, "gesi_classified.tif")) as class_src:

        gdf_proj = gdf.to_crs(gesi_src.crs)
        coords = [(pt.x, pt.y) for pt in gdf_proj.geometry]

        gesi_vals = [v[0] for v in gesi_src.sample(coords)]
        class_vals = [v[0] for v in class_src.sample(coords)]

    gdf["GESI_score"] = gesi_vals
    gdf["Susceptibility_class"] = [int(c) if c > 0 else None for c in class_vals]
    gdf["Susceptibility_label"] = gdf["Susceptibility_class"].map(CLASS_LABELS)

    out_df = gdf.drop(columns="geometry")
    csv_path = os.path.join(OUT_TABLES, "validation_results.csv")
    out_df.to_csv(csv_path, index=False)
    print(f"   Saved: {csv_path}")
    print(out_df.to_string(index=False))

    # Accuracy summary
    high_or_vhigh = out_df["Susceptibility_class"].isin([4, 5]).sum()
    total = len(out_df)
    hit_rate = (high_or_vhigh / total) * 100 if total > 0 else 0

    print(f"\n   {high_or_vhigh}/{total} known gully sites "
          f"({hit_rate:.1f}%) fall within High or Very High susceptibility classes.")
    print("   (This is your key validation statistic for the Results section.)")

    summary_path = os.path.join(OUT_TABLES, "validation_summary.txt")
    with open(summary_path, "w") as f:
        f.write(f"Known gully sites tested: {total}\n")
        f.write(f"Sites in High/Very High class: {high_or_vhigh}\n")
        f.write(f"Hit rate: {hit_rate:.1f}%\n")
        f.write(f"Mean GESI score at gully sites: {np.nanmean(gesi_vals):.1f}\n")
    print(f"   Saved: {summary_path}")

    return gdf


def make_interactive_map(gdf):
    print("\nStep 2: Building interactive HTML map...")

    center_lat = gdf["lat"].mean()
    center_lon = gdf["lon"].mean()

    m = folium.Map(location=[center_lat, center_lon], zoom_start=12,
                    tiles="OpenStreetMap")

    color_map = {1: "blue", 2: "green", 3: "yellow", 4: "orange", 5: "red"}

    for _, row in gdf.iterrows():
        cls = row["Susceptibility_class"]
        color = color_map.get(cls, "gray")
        folium.CircleMarker(
            location=[row["lat"], row["lon"]],
            radius=8,
            color=color,
            fill=True,
            fill_color=color,
            fill_opacity=0.8,
            popup=f"{row['name']}<br>GESI: {row['GESI_score']:.1f}"
                  f"<br>Class: {row['Susceptibility_label']}",
        ).add_to(m)

    map_path = os.path.join(OUT_MAPS, "validation_interactive_map.html")
    m.save(map_path)
    print(f"   Saved: {map_path}  (open this directly in any web browser)")


if __name__ == "__main__":
    gdf = validate_against_gully_sites()
    make_interactive_map(gdf)
    print("\nStage 5 complete. ALL STAGES DONE.")
    print("\nBring these files back for the Results section:")
    print("  1. outputs/tables/class_area_summary.csv")
    print("  2. outputs/tables/lulc_accuracy.txt")
    print("  3. outputs/tables/validation_results.csv")
    print("  4. outputs/tables/validation_summary.txt")
    print("  5. outputs/maps/gesi_susceptibility_map.png")
