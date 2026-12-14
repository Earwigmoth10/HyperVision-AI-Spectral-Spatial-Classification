"""Loading, validation, preprocessing and patches (synthetic data)."""
import numpy as np
import pytest
from scipy.io import savemat

from src.data.dataset import DatasetSpec, clean_invalid, load_scene, validate
from src.preprocessing.band_selection import PCAReducer, remove_bands
from src.preprocessing.normalization import BandStandardizer
from src.preprocessing.patch_extraction import PatchDataset, extract_patch, pad_cube


def _spec(cube, gt):
    counts = tuple(np.bincount(gt.ravel())[1:].tolist())
    return DatasetSpec("synthetic", "c.mat", "cube", "g.mat", "gt", cube.shape,
                       tuple("abcd"), counts, "none")


def test_load_and_verify(tmp_path, scene):
    cube, gt = scene
    savemat(tmp_path / "c.mat", {"cube": cube})
    savemat(tmp_path / "g.mat", {"gt": gt})
    data = load_scene(_spec(cube, gt), tmp_path)
    assert data.verified and data.cube.shape == (40, 40, 24) and data.gt.shape == (40, 40)


def test_verification_rejects_wrong_counts(tmp_path, scene):
    cube, gt = scene
    spec = _spec(cube, gt)
    gt = gt.copy()
    gt[0, 0] = 0
    savemat(tmp_path / "c.mat", {"cube": cube})
    savemat(tmp_path / "g.mat", {"gt": gt})
    with pytest.raises(ValueError, match="verification"):
        load_scene(spec, tmp_path)
    assert not load_scene(spec, tmp_path, strict=False).verified


def test_missing_file_message(tmp_path, scene):
    with pytest.raises(FileNotFoundError, match="data/README.md"):
        load_scene(_spec(*scene), tmp_path)


def test_validate_dimensions_and_labels(scene):
    cube, gt = scene
    assert validate(cube, gt, 4)["labelled_pixels"] == 1600
    with pytest.raises(ValueError):
        validate(cube, gt[:-1], 4)
    with pytest.raises(ValueError):
        validate(cube, gt, 3)
    with pytest.raises(ValueError):
        validate(cube[..., 0], gt, 4)


def test_invalid_values_are_repaired(scene):
    cube = scene[0].copy()
    cube[0, 0, 0], cube[1, 1, 1] = np.nan, np.inf
    assert validate(cube, scene[1], 4)["non_finite_values"] == 2
    assert np.isfinite(clean_invalid(cube)).all()


def test_standardizer_uses_only_training_data(scene):
    cube = scene[0]
    train = cube[:10].reshape(-1, 24)
    n = BandStandardizer().fit(train)
    z = n.transform(train)
    assert np.allclose(z.mean(0), 0, atol=1e-4) and np.allclose(z.std(0), 1, atol=1e-3)
    changed = cube.copy()
    changed[20:] *= 100
    assert np.allclose(BandStandardizer().fit(changed[:10].reshape(-1, 24)).mean, n.mean)
    assert np.allclose(BandStandardizer.from_state(n.state_dict()).transform(cube), n.transform(cube))


def test_band_removal_keeps_wavelengths_aligned(scene):
    cube, wl, keep = remove_bands(scene[0], [0, 5], np.arange(24) * 10)
    assert cube.shape[-1] == 22 and wl[0] == 10 and len(wl) == len(keep) == 22
    with pytest.raises(IndexError):
        remove_bands(scene[0], [24])


def test_pca_shapes_and_roundtrip(scene):
    cube = scene[0]
    pca = PCAReducer(3).fit(cube[:20].reshape(-1, 24))
    out = pca.transform(cube)
    assert out.shape == (40, 40, 3)
    assert np.allclose(PCAReducer.from_state(pca.state_dict()).transform(cube), out)


def test_patch_extraction(scene):
    cube = scene[0]
    padded = pad_cube(cube, 5)
    for r, c in ((0, 0), (17, 3), (39, 39)):
        patch = extract_patch(padded, r, c, 5)
        assert patch.shape == (5, 5, 24) and np.array_equal(patch[2, 2], cube[r, c])
    with pytest.raises(ValueError):
        pad_cube(cube, 4)


def test_augmentation_keeps_centre(scene):
    cube = scene[0]
    ds = PatchDataset(cube, cube[..., :1], np.array([[10, 10]]), np.array([0]), 5, augment=True)
    for _ in range(8):
        a, b, _ = ds[0]
        assert np.array_equal(a[:, 2, 2].numpy(), cube[10, 10]) and b.shape == (1, 5, 5)
