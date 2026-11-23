import numpy as np

from adaptive_robot.config import FEATURE_NAMES, DataConfig
from adaptive_robot.data import generate_dataset, stratified_split


def test_generate_dataset_is_deterministic_and_normalized():
    cfg = DataConfig(samples_per_class=(40, 35), test_size=15)
    first = generate_dataset(cfg)
    second = generate_dataset(cfg)
    np.testing.assert_allclose(first.X, second.X)
    np.testing.assert_allclose(first.y, second.y)
    assert first.X.shape == (75, cfg.seq_len, len(FEATURE_NAMES))
    assert set(first.class_counts) == {0, 1}
    assert np.all((first.y >= 0) & (first.y <= 1))
    assert np.isfinite(first.X).all()


def test_stratified_split_honours_requested_support():
    dataset = generate_dataset(DataConfig(samples_per_class=(90, 80)))
    split = stratified_split(dataset, test_size=20, seed=7, test_counts=(11, 9))
    assert split.test.n_samples == 20
    assert split.test.class_counts == {0: 11, 1: 9}
    assert split.train.n_samples == 150
