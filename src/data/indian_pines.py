"""Indian Pines (AVIRIS), water-absorption bands already removed."""
from __future__ import annotations

from .dataset import DatasetSpec, HSIData, load_scene

SPEC = DatasetSpec(
    name="indian_pines",
    cube_file="Indian_pines_corrected.mat", cube_key="indian_pines_corrected",
    gt_file="Indian_pines_gt.mat", gt_key="indian_pines_gt",
    shape=(145, 145, 200),
    class_names=("Alfalfa", "Corn-notill", "Corn-mintill", "Corn", "Grass-pasture",
                 "Grass-trees", "Grass-pasture-mowed", "Hay-windrowed", "Oats",
                 "Soybean-notill", "Soybean-mintill", "Soybean-clean", "Wheat", "Woods",
                 "Buildings-Grass-Trees-Drives", "Stone-Steel-Towers"),
    class_counts=(46, 1428, 830, 237, 483, 730, 28, 478, 20, 972, 2455, 593, 205, 1265, 386, 93),
    sensor="AVIRIS",
    false_color_bands=(50, 27, 17),
)


def load(root: str = "data/raw", strict: bool = True) -> HSIData:
    return load_scene(SPEC, root, strict)
