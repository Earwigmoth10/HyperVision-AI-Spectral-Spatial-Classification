"""Pavia University (ROSIS)."""
from __future__ import annotations

from .dataset import DatasetSpec, HSIData, load_scene

SPEC = DatasetSpec(
    name="pavia_university",
    cube_file="PaviaU.mat", cube_key="paviaU",
    gt_file="PaviaU_gt.mat", gt_key="paviaU_gt",
    # The source page describes a 610x610 scene with empty samples discarded; the
    # distributed MATLAB array is widely reported as 610x340. Verified on first load.
    shape=(610, 340, 103),
    class_names=("Asphalt", "Meadows", "Gravel", "Trees", "Painted metal sheets",
                 "Bare Soil", "Bitumen", "Self-Blocking Bricks", "Shadows"),
    class_counts=(6631, 18649, 2099, 3064, 1345, 5029, 1330, 3682, 947),
    sensor="ROSIS",
    pixel_size_m=1.3,
    false_color_bands=(60, 30, 10),
)


def load(root: str = "data/raw", strict: bool = True) -> HSIData:
    return load_scene(SPEC, root, strict)
