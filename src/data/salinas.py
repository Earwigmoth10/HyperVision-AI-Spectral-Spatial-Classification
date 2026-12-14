"""Salinas (AVIRIS), water-absorption bands already removed."""
from __future__ import annotations

from .dataset import DatasetSpec, HSIData, load_scene

SPEC = DatasetSpec(
    name="salinas",
    cube_file="Salinas_corrected.mat", cube_key="salinas_corrected",
    gt_file="Salinas_gt.mat", gt_key="salinas_gt",
    shape=(512, 217, 204),
    class_names=("Brocoli_green_weeds_1", "Brocoli_green_weeds_2", "Fallow",
                 "Fallow_rough_plow", "Fallow_smooth", "Stubble", "Celery", "Grapes_untrained",
                 "Soil_vinyard_develop", "Corn_senesced_green_weeds", "Lettuce_romaine_4wk",
                 "Lettuce_romaine_5wk", "Lettuce_romaine_6wk", "Lettuce_romaine_7wk",
                 "Vinyard_untrained", "Vinyard_vertical_trellis"),
    class_counts=(2009, 3726, 1976, 1394, 2678, 3959, 3579, 11271, 6203, 3278, 1068, 1927,
                  916, 1070, 7268, 1807),
    sensor="AVIRIS",
    pixel_size_m=3.7,
    false_color_bands=(50, 27, 17),
)


def load(root: str = "data/raw", strict: bool = True) -> HSIData:
    return load_scene(SPEC, root, strict)
