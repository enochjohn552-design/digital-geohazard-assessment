"""
00_setup_project.py
--------------------
Creates the full folder structure for the Orumba North gully erosion
susceptibility workflow. Run this once, before downloading any data.

Usage:
    python 00_setup_project.py
"""

import os

FOLDERS = [
    "orumba_gully_workflow/data/boundary",
    "orumba_gully_workflow/data/raw/dem",
    "orumba_gully_workflow/data/raw/sentinel2",
    "orumba_gully_workflow/data/raw/rainfall",
    "orumba_gully_workflow/data/raw/soil",
    "orumba_gully_workflow/data/raw/osm",
    "orumba_gully_workflow/data/processed",
    "orumba_gully_workflow/training",
    "orumba_gully_workflow/scripts",
    "orumba_gully_workflow/outputs/maps",
    "orumba_gully_workflow/outputs/tables",
]


def main():
    for folder in FOLDERS:
        os.makedirs(folder, exist_ok=True)
        print(f"  created: {folder}")

    print("\nProject structure ready.")
    print("Next: place your boundary file in data/boundary/,")
    print("      then follow Phase 3 onward in GUIDE.md")


if __name__ == "__main__":
    main()
