"""Tests for the D-051 hazard-conditioned dataset generator.

All event data used here comes from real PEND-GDIS CSV rows copied verbatim
into a temporary CSV (a strided slice of the real file, never invented rows).
The class ``_ContractProbeField`` is an explicitly labelled unit-test double
used only to check the generator's monotonic mapping; it is not presented as
data or evidence about disasters or robots.
"""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import itertools
import json
from pathlib import Path

import numpy as np

from adaptive_robot.config import FEATURE_NAMES

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SCRIPT_PATH = _REPO_ROOT / "scripts" / "generate_hazard_dataset.py"
_REAL_CSV = _REPO_ROOT / "data" / "external" / "pend-gdis-1960-2018-disasterlocations.csv"


def _load_script():
    spec = importlib.util.spec_from_file_location("generate_hazard_dataset", _SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _hazard_field(csv_path: Path):
    # D-050 lands in parallel; keep the import local to this helper.
    from adaptive_robot.hazard import HazardField

    return HazardField.from_csv(csv_path)


def _real_csv_slice(tmp_path: Path, max_rows: int = 400, stride: int = 100) -> Path:
    """Copy a deterministic stride of REAL CSV rows into a small temp CSV."""
    assert _REAL_CSV.is_file(), f"missing real PEND-GDIS CSV: {_REAL_CSV}"
    with _REAL_CSV.open(newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        header = next(reader)
        rows = list(itertools.islice(reader, 0, max_rows * stride, stride))[:max_rows]
    assert rows, "real CSV contained no data rows"
    out = tmp_path / "pend_gdis_slice.csv"
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)
    return out


class _ProbeEvent:
    def __init__(self, hazard: float):
        self.hazard = hazard


class _ContractProbeField:
    """Unit-test double: cycles fixed hazards to probe monotonicity exactly.

    Not data. It exists only to verify that the generator maps higher hazard
    to higher roughness/slip and lower range readings without relying on the
    distribution of the real hazard field.
    """

    def __init__(self, hazards):
        self._hazards = tuple(float(h) for h in hazards)
        self._index = 0

    def sample_event(self, rng):
        hazard = self._hazards[self._index % len(self._hazards)]
        self._index += 1
        return _ProbeEvent(hazard)

    def describe(self):
        return {"kind": "unit_test_double", "hazards": list(self._hazards)}


def test_shapes_finite_and_feature_bounds(tmp_path):
    gen = _load_script()
    field = _hazard_field(_real_csv_slice(tmp_path))
    X, y = gen.generate_hazard_dataset(field, 64, 123)

    assert X.shape == (64, 8, 8)
    assert y.shape == (64,)
    assert X.dtype == np.float64 and y.dtype == np.float64
    assert np.isfinite(X).all()
    assert np.isfinite(y).all()
    assert np.all((y >= 0.0) & (y <= 1.0))

    index = {name: i for i, name in enumerate(FEATURE_NAMES)}
    for name, (low, high) in gen.FEATURE_BOUNDS.items():
        column = X[:, :, index[name]]
        assert np.all(column >= low) and np.all(column <= high), name


def test_deterministic_for_same_seed_and_seed_sensitive(tmp_path):
    gen = _load_script()
    csv_path = _real_csv_slice(tmp_path)

    first_field = _hazard_field(csv_path)
    second_field = _hazard_field(csv_path)
    third_field = _hazard_field(csv_path)
    X1, y1 = gen.generate_hazard_dataset(first_field, 80, 7)
    X2, y2 = gen.generate_hazard_dataset(second_field, 80, 7)
    X3, y3 = gen.generate_hazard_dataset(third_field, 80, 8)

    assert np.array_equal(X1, X2) and np.array_equal(y1, y2)
    assert not (np.array_equal(X1, X3) and np.array_equal(y1, y3))


def test_cli_writes_arrays_and_provenance_metadata(tmp_path):
    gen = _load_script()
    csv_path = _real_csv_slice(tmp_path)
    out_one = tmp_path / "out_one"
    out_two = tmp_path / "out_two"

    assert gen.main(
        ["--hazard-csv", str(csv_path), "--out-dir", str(out_one), "--samples", "48", "--seed", "11"]
    ) == 0
    assert gen.main(
        ["--hazard-csv", str(csv_path), "--out-dir", str(out_two), "--samples", "48", "--seed", "11"]
    ) == 0

    for name in ("X_norm.npy", "y_norm.npy", "dataset_metadata.json"):
        assert (out_one / name).is_file()
    # Deterministic reruns: array files are byte-identical.
    for name in ("X_norm.npy", "y_norm.npy"):
        assert (out_one / name).read_bytes() == (out_two / name).read_bytes()

    X = np.load(out_one / "X_norm.npy")
    y = np.load(out_one / "y_norm.npy")
    assert X.shape == (48, 8, 8) and y.shape == (48,)

    meta_one = json.loads((out_one / "dataset_metadata.json").read_text(encoding="utf-8"))
    meta_two = json.loads((out_two / "dataset_metadata.json").read_text(encoding="utf-8"))
    assert meta_one == meta_two

    assert meta_one["synthetic_sensor_windows"] is True
    assert meta_one["not_real_robot_data"] is True
    assert meta_one["source_csv"]["filename"] == csv_path.name
    assert meta_one["source_csv"]["sha256"] == hashlib.sha256(csv_path.read_bytes()).hexdigest()
    assert meta_one["seed"] == 11
    assert meta_one["samples"] == 48
    assert meta_one["shapes"] == {"X": [48, 8, 8], "y": [48]}
    assert meta_one["feature_order"] == list(FEATURE_NAMES)
    assert set(meta_one["feature_ranges"]) == set(FEATURE_NAMES)
    for name, bounds in meta_one["feature_ranges"].items():
        low, high = gen.FEATURE_BOUNDS[name]
        assert np.isfinite(bounds["min"]) and np.isfinite(bounds["max"])
        assert low <= bounds["min"] <= bounds["max"] <= high

    field = _hazard_field(csv_path)
    assert isinstance(meta_one["field_description"], dict)
    assert meta_one["field_description"]
    assert meta_one["field_description"] == gen._json_safe(field.describe())

    dist = meta_one["y_distribution"]
    assert 0.0 <= dist["min"] <= dist["max"] <= 1.0
    assert 0.0 <= dist["mean"] <= 1.0
    assert set(dist["quantiles"]) == {"0.00", "0.25", "0.50", "0.75", "1.00"}


def test_real_events_higher_hazard_raises_mean_roughness_and_slip(tmp_path):
    """Monotonicity on real disaster events, binned by the generated target."""
    gen = _load_script()
    field = _hazard_field(_real_csv_slice(tmp_path))
    X, y = gen.generate_hazard_dataset(field, 800, 202)

    assert np.unique(y).size > 1, "hazard field produced a single severity; cannot test monotonicity"
    low_cut, high_cut = np.quantile(y, [0.2, 0.8])
    low = y <= low_cut
    high = y >= high_cut
    assert low.any() and high.any()

    index = {name: i for i, name in enumerate(FEATURE_NAMES)}
    mean_roughness = X[:, :, index["roughness"]].mean(axis=1)
    mean_slip = X[:, :, index["slip"]].mean(axis=1)
    mean_lidar = X[:, :, index["lidar_min"]].mean(axis=1)
    mean_ultrasonic = X[:, :, index["ultrasonic"]].mean(axis=1)

    # Direction plus correlation is the claim; no fixed magnitude threshold is
    # used because the real hazard field may compress severity into a narrow
    # band. The exact ordering at h=0/0.5/1 is covered by the probe test below.
    assert mean_roughness[high].mean() > mean_roughness[low].mean()
    assert mean_slip[high].mean() > mean_slip[low].mean()
    assert mean_lidar[high].mean() < mean_lidar[low].mean()
    assert mean_ultrasonic[high].mean() < mean_ultrasonic[low].mean()
    assert np.corrcoef(y, mean_roughness)[0, 1] > 0.5
    assert np.corrcoef(y, mean_slip)[0, 1] > 0.5


def test_generator_maps_hazard_monotonically_contract_probe():
    """Exact ordering check with a labelled test double, not with data."""
    gen = _load_script()
    probe = _ContractProbeField([0.0, 0.5, 1.0])
    X, y = gen.generate_hazard_dataset(probe, 60, 5)

    index = {name: i for i, name in enumerate(FEATURE_NAMES)}
    groups = {}
    for hazard in (0.0, 0.5, 1.0):
        rows = X[y == hazard]
        assert rows.shape[0] == 20
        groups[hazard] = {
            "roughness": rows[:, :, index["roughness"]].mean(),
            "slip": rows[:, :, index["slip"]].mean(),
            "tilt": rows[:, :, index["imu_tilt"]].mean(),
            "lidar": rows[:, :, index["lidar_min"]].mean(),
            "ultrasonic": rows[:, :, index["ultrasonic"]].mean(),
        }

    for key in ("roughness", "slip", "tilt"):
        assert groups[0.0][key] < groups[0.5][key] < groups[1.0][key]
    for key in ("lidar", "ultrasonic"):
        assert groups[0.0][key] > groups[0.5][key] > groups[1.0][key]
