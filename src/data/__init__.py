"""src/data package."""

from . import indian_pines, pavia_university, salinas

DATASETS = {m.SPEC.name: m for m in (indian_pines, pavia_university, salinas)}


def load_dataset(name: str, root: str = "data/raw", strict: bool = True):
    """Load one of the supported scenes by name."""
    if name not in DATASETS:
        raise KeyError(f"Unknown dataset '{name}'. Choose from {sorted(DATASETS)}")
    return DATASETS[name].load(root, strict)
