"""Dataset generation and IO.

The original ``X_norm.npy`` / ``y_norm.npy`` referenced by ``legacy/train.py``
are not present in the shared research folder.  This module produces a
*deterministic synthetic stand-in* from the sensor/control variables described
in the paper (cross-track error, heading error, roughness, slip, LiDAR,
ultrasonic, IMU tilt and wheel RPM delta).  It is a reproduction harness, not
the original measurements; see ``docs/PAPER_RESULTS.md``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Sequence, Tuple

import numpy as np

from .config import DataConfig, FEATURE_NAMES


@dataclass(frozen=True)
class Dataset:
    X: np.ndarray        # (n, seq_len, n_features), normalized
    y: np.ndarray        # (n,), continuous target in [0, 1]
    labels: np.ndarray   # (n,), integer class labels
    feature_names: Tuple[str, ...] = FEATURE_NAMES

    @property
    def n_samples(self) -> int:
        return int(self.X.shape[0])

    @property
    def class_counts(self) -> Dict[int, int]:
        values, counts = np.unique(self.labels, return_counts=True)
        return {int(v): int(c) for v, c in zip(values, counts)}


@dataclass(frozen=True)
class SplitDataset:
    train: Dataset
    test: Dataset

    @property
    def X_train(self) -> np.ndarray:
        return self.train.X

    @property
    def X_test(self) -> np.ndarray:
        return self.test.X

    @property
    def y_train(self) -> np.ndarray:
        return self.train.y

    @property
    def y_test(self) -> np.ndarray:
        return self.test.y


def _truncated_normal(rng: np.random.Generator, mean: float, std: float, low: float, high: float) -> float:
    for _ in range(32):
        value = rng.normal(mean, std)
        if low <= value <= high:
            return float(value)
    return float(np.clip(mean, low, high))


def generate_dataset(config: DataConfig | None = None, seed: int | None = None) -> Dataset:
    """Generate a class-balanced sequence dataset with controllable overlap."""

    cfg = config or DataConfig()
    rng = np.random.default_rng(seed if seed is not None else cfg.seed)
    T = cfg.seq_len
    F = len(FEATURE_NAMES)
    n_per_class = cfg.samples_per_class
    X_parts, y_parts, label_parts = [], [], []

    for label, count in enumerate(n_per_class):
        mean = cfg.positive_mean if label == 1 else cfg.negative_mean
        xs = np.empty((count, T, F), dtype=float)
        ys = np.empty(count, dtype=float)
        for i in range(count):
            latent = _truncated_normal(rng, mean, cfg.latent_std, -2.0, 2.0)
            roughness = float(np.clip(rng.beta(2.0, 5.0) + 0.25 * abs(latent), 0.0, 1.0))
            slip = float(np.clip(0.35 * abs(latent) + 0.45 * roughness + rng.normal(0, 0.06), 0.0, 1.0))
            base_lidar = float(np.clip(2.4 - 0.75 * abs(latent) + rng.normal(0, 0.12), 0.25, 4.0))
            rpm_delta = float(np.clip(latent + rng.normal(0, 0.18), -2.0, 2.0))

            # Smooth temporal evolution, as in a short control window.
            drift = rng.normal(0, 0.15, size=T)
            path_error = 0.45 * latent + np.cumsum(drift) * 0.25
            heading_error = 0.55 * latent + drift * 0.8
            lidar = base_lidar + np.cumsum(rng.normal(0, 0.05, size=T))
            ultrasonic = 0.55 - 0.18 * roughness + rng.normal(0, 0.03, size=T)
            tilt = 0.10 * latent + 0.25 * roughness * np.sin(np.linspace(0, np.pi, T))
            xs[i] = np.column_stack([
                path_error,
                heading_error,
                np.full(T, roughness) + rng.normal(0, 0.015, size=T),
                np.full(T, slip) + rng.normal(0, 0.015, size=T),
                lidar,
                ultrasonic,
                tilt,
                np.full(T, rpm_delta) + rng.normal(0, 0.04, size=T),
            ])

            # Continuous control target physically grounded on heading error,
            # path error, roughness and slip rather than an abstract ungrounded polynomial.
            traction_damping = float(np.clip(1.0 - 0.35 * roughness - 0.25 * slip, 0.25, 1.0))
            steering_demand = (0.75 * heading_error[-1] + 0.25 * path_error[-1]) * traction_damping
            score = 2.0 * steering_demand + 0.30 * rpm_delta
            score += rng.normal(0, cfg.noise)
            ys[i] = float(np.clip(1.0 / (1.0 + np.exp(-score)), 0.0, 1.0))

        X_parts.append(xs)
        y_parts.append(ys)
        label_parts.append(np.full(count, label, dtype=int))

    X = np.concatenate(X_parts, axis=0)
    y = np.concatenate(y_parts)
    labels = np.concatenate(label_parts)

    # Normalize across samples/time using train-ready statistics.
    flat = X.reshape(-1, F)
    mean = flat.mean(axis=0)
    std = flat.std(axis=0)
    std[std < 1e-8] = 1.0
    X = (X - mean) / std
    perm = rng.permutation(len(X))
    return Dataset(X[perm], y[perm], labels[perm])


def stratified_split(
    dataset: Dataset,
    test_size: int | None = None,
    seed: int = 42,
    test_counts: Sequence[int] | None = None,
) -> SplitDataset:
    """Split while preserving the paper's per-class support counts.

    ``test_counts`` allows an exact match to the camera-ready classification
    table (83 samples of class 0 and 74 of class 1, 157 total).
    """

    cfg = DataConfig()
    n_test = int(test_size if test_size is not None else cfg.test_size)
    classes = sorted(dataset.class_counts)
    if test_counts is None:
        per_class_test = max(1, n_test // len(classes))
        remainder = n_test - per_class_test * len(classes)
        test_counts = tuple(
            per_class_test + (1 if i < remainder else 0) for i in range(len(classes))
        )
    if len(test_counts) != len(classes):
        raise ValueError("test_counts must contain one entry per class")

    rng = np.random.default_rng(seed)
    train_idx, test_idx = [], []
    for class_value, take in zip(classes, test_counts):
        idx = np.flatnonzero(dataset.labels == class_value)
        idx = rng.permutation(idx)
        if take > idx.size:
            raise ValueError(f"not enough samples of class {class_value} for {take} test rows")
        test_idx.extend(idx[:take].tolist())
        train_idx.extend(idx[take:].tolist())
    test_idx = np.array(sorted(test_idx), dtype=int)
    train_idx = np.array(sorted(train_idx), dtype=int)
    return SplitDataset(
        train=Dataset(dataset.X[train_idx], dataset.y[train_idx], dataset.labels[train_idx]),
        test=Dataset(dataset.X[test_idx], dataset.y[test_idx], dataset.labels[test_idx]),
    )


def save_dataset(path: Path | str, dataset: Dataset) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        X=dataset.X,
        y=dataset.y,
        labels=dataset.labels,
        feature_names=np.array(dataset.feature_names),
    )
    return path


def load_dataset(path: Path | str) -> Dataset:
    with np.load(Path(path)) as data:
        names = tuple(str(n) for n in data["feature_names"])
        return Dataset(data["X"], data["y"], data["labels"], names)


def save_legacy_npy(directory: Path | str, dataset: Dataset) -> Tuple[Path, Path, Path]:
    """Write the file names expected by ``legacy/train.py`` for direct comparison."""

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    x_path = directory / "X_norm.npy"
    y_path = directory / "y_norm.npy"
    labels_path = directory / "labels_norm.npy"
    np.save(x_path, dataset.X)
    np.save(y_path, dataset.y)
    np.save(labels_path, dataset.labels)
    return x_path, y_path, labels_path


def generate_closed_loop_dataset(
    config: Any | None = None,
    n_episodes: int = 20,
    seq_len: int = 8,
    seed: int = 42,
) -> Dataset:
    """Collect real closed-loop observation sequences from expert Pure Pursuit navigation."""
    from .sim.gym import TerrainGym
    from .baselines.classical import APurePursuitBaseline
    import collections

    from .config import SimConfig
    cfg = config if isinstance(config, SimConfig) else SimConfig()
    expert = APurePursuitBaseline(max_speed=cfg.max_speed)
    all_windows, all_targets, all_labels = [], [], []

    for family in ("flat", "hills", "rubble", "soil"):
        for ep in range(max(1, n_episodes // 4)):
            gym = TerrainGym(cfg, family=family)
            obs = gym.reset(seed=seed + ep * 100)
            done = False
            history = collections.deque(maxlen=seq_len)
            ep_steps = 0

            while not done and ep_steps < 300:
                features = obs[:8]
                history.append(features)
                action = expert.act(obs, {})
                obs, reward, term, trunc, info = gym.step(action)
                done = term or trunc
                ep_steps += 1

                if len(history) == seq_len:
                    window = np.array(history, dtype=float)
                    all_windows.append(window)
                    # Grounded target from expert action and actual dynamics:
                    # Steering command mapped to [0, 1] target centered at 0.50
                    expert_steer = float(action[1]) if action is not None else 0.0
                    target = float(np.clip(0.50 + 0.50 * expert_steer, 0.0, 1.0))
                    all_targets.append(target)
                    all_labels.append(1 if target >= 0.5 else 0)

    X = np.array(all_windows, dtype=float)
    y = np.array(all_targets, dtype=float)
    labels = np.array(all_labels, dtype=int)
    return Dataset(X, y, labels)
