"""Metrics against hand values and scikit-learn; end-to-end run on synthetic data."""
import numpy as np
import pytest
from sklearn import metrics as sk

from conftest import synthetic_scene
from src.data.dataset import HSIData
from src.data.splits import TEST
from src.evaluation.evaluate import evaluate_checkpoint
from src.evaluation.metrics import compute_metrics
from src.inference.predict import classify_cube, load_checkpoint
from src.pipeline import prepare, run_baseline, run_deep

CFG = {"patch_size": 5, "split": {"train_fraction": 0.1, "val_fraction": 0.1,
                                  "block_size": 10, "search_trials": 10}}
TRAIN_CFG = {"epochs": 8, "batch_size": 32, "learning_rate": 0.003, "weight_decay": 0.0,
             "early_stopping_patience": 8, "scheduler_patience": 3, "scheduler_factor": 0.5,
             "augment": True, "loss": "cross_entropy", "label_smoothing": 0.1, "device": "cpu"}


def test_metrics_match_sklearn():
    rng = np.random.default_rng(0)
    y, p = rng.integers(0, 4, 500), rng.integers(0, 4, 500)
    m = compute_metrics(y, p, 4)
    assert m["overall_accuracy"] == pytest.approx(sk.accuracy_score(y, p))
    assert m["average_accuracy"] == pytest.approx(sk.balanced_accuracy_score(y, p))
    assert m["kappa"] == pytest.approx(sk.cohen_kappa_score(y, p))
    assert m["macro_f1"] == pytest.approx(sk.f1_score(y, p, average="macro"))
    assert np.array_equal(m["confusion_matrix"], sk.confusion_matrix(y, p))


def test_absent_class_is_null_not_zero():
    m = compute_metrics(np.array([0, 0, 1]), np.array([0, 1, 1]), 3)
    assert m["per_class_accuracy"][2] is None
    assert m["average_accuracy"] == pytest.approx(0.75)


@pytest.fixture
def data():
    cube, gt = synthetic_scene()
    return HSIData("synthetic", cube, gt, tuple("abcd"))


@pytest.mark.parametrize("protocol", ["pixel", "spatial"])
def test_train_save_reload_predict(tmp_path, data, protocol):
    (tmp_path / "logs").mkdir()
    prep = prepare(CFG, protocol, 0, data=data)
    result = run_deep(prep, "fusion", TRAIN_CFG, {"feature_dim": 16}, tmp_path, "t")
    model, ckpt = load_checkpoint(tmp_path / "checkpoints" / "t.pt")
    again = evaluate_checkpoint(model, ckpt, data)
    assert again["confusion_matrix"] == result["test"]["confusion_matrix"]
    classes, conf = classify_cube(model, ckpt, data.cube)
    assert classes.shape == data.gt.shape and classes.min() >= 1 and classes.max() <= 4
    assert ((conf > 0) & (conf <= 1)).all()
    assert (prep.split == TEST).sum() == sum(result["test"]["support"])


@pytest.mark.parametrize("name", ["svm", "random_forest", "knn"])
def test_baselines(tmp_path, data, name):
    prep = prepare(CFG, "pixel", 0, data=data)
    assert run_baseline(prep, name, tmp_path, "b")["test"]["overall_accuracy"] > 0.8
    assert prep.spectra(TEST, neighbourhood_mean=True)[0].shape[1] == 48
