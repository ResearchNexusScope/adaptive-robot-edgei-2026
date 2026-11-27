"""Generate hazard-conditioned rover windows for ``legacy/train.py``.

PROVENANCE AND HONESTY
----------------------
This script writes the two array file names expected by ``legacy/train.py``:
``X_norm.npy`` and ``y_norm.npy``.

* ``y_norm.npy`` is derived from REAL PEND-GDIS disaster records. For every
  sample we draw one actual disaster event from ``HazardField.sample_event``;
  the target is that event's bounded hazard severity in [0, 1].
* ``X_norm.npy`` is SYNTHETIC. It contains 8-step windows of the repo's
  documented 8-feature rover contract (see ``config.FEATURE_NAMES``). The
  sensor values are generated from formulas conditioned on the real event's
  hazard severity. They are NOT real robot telemetry, NOT field measurements,
  and NOT experimental data. No robot platform was run to produce them.

The ``_norm`` suffix is kept only because the legacy loader hard-codes those
file names. Feature values are kept in their documented physical ranges
(roughness/slip in [0, 1], distances in metres, angles in radians) rather than
z-scored, so the hazard-to-severity mapping stays interpretable and bounded.

GENERATION FORMULAS (all randomness from one ``numpy`` Generator seeded by
``--seed``; ``field.sample_event(rng)`` shares that Generator)
--------------------------------------------------------------
Let h be the event hazard clipped to [0, 1], t = 0..7, and
p(t) = sin(pi * t / 7) - 0.5 (zero-mean temporal shape within the window).
Let n0..n4 ~ N(0, 1) and c0..c2 ~ N(0, 1) be per-step draws, phi ~ U(0, 2pi)
a per-window phase, and r ~ U(-0.6, 0.6) a per-window RPM offset.

Severity-conditioned (monotone) sensor channels::

    roughness   = clip(0.05 + 0.90 * h**0.85 + 0.020*n0 + 0.010*p(t), 0, 1)
    slip        = clip(0.02 + 0.90 * h**1.10 + 0.020*n1 + 0.010*p(t), 0, 1)
    imu_tilt    = clip(0.01 + 0.50 * h       + 0.010*n2 + 0.010*p(t), 0, 0.7)
    lidar_min   = clip(3.60 - 3.30 * h       + 0.080*n3, 0.2, 4.0)
    ultrasonic  = clip(0.75 - 0.55 * h       + 0.020*n4, 0.1, 1.0)

roughness, slip and imu_tilt increase monotonically with h; lidar_min and
ultrasonic decrease monotonically with h. Noise terms are deliberately small
relative to the severity span so this ordering survives across samples.

Control channels are bounded, noise-driven and independent of hazard::

    path_error    = clip(0.30*sin(phi + 2*pi*t/7) + 0.050*c0, -1.0, 1.0)
    heading_error = clip(0.20*sin(phi+1.7 + 2*pi*t/7) + 0.040*c1, -0.5, 0.5)
    rpm_delta     = clip(r + 0.060*c2, -1.0, 1.0)

Columns are emitted in ``FEATURE_NAMES`` order: path_error, heading_error,
roughness, slip, lidar_min, ultrasonic, imu_tilt, rpm_delta.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, Sequence, Tuple

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from adaptive_robot.config import DataConfig, FEATURE_NAMES  # noqa: E402

SEQ_LEN: int = DataConfig().seq_len
N_FEATURES: int = len(FEATURE_NAMES)

DEFAULT_HAZARD_CSV = "data/external/pend-gdis-1960-2018-disasterlocations.csv"
DEFAULT_OUT_DIR = "data/external/hazard"
DEFAULT_SAMPLES = 785
DEFAULT_SEED = 42

GENERATION_FORMULAS: Dict[str, str] = {
    "roughness": "clip(0.05 + 0.90*h**0.85 + 0.020*n0 + 0.010*p(t), 0, 1)",
    "slip": "clip(0.02 + 0.90*h**1.10 + 0.020*n1 + 0.010*p(t), 0, 1)",
    "imu_tilt": "clip(0.01 + 0.50*h + 0.010*n2 + 0.010*p(t), 0, 0.7)",
    "lidar_min": "clip(3.60 - 3.30*h + 0.080*n3, 0.2, 4.0)",
    "ultrasonic": "clip(0.75 - 0.55*h + 0.020*n4, 0.1, 1.0)",
    "path_error": "clip(0.30*sin(phi + 2*pi*t/7) + 0.050*c0, -1.0, 1.0)",
    "heading_error": "clip(0.20*sin(phi + 1.7 + 2*pi*t/7) + 0.040*c1, -0.5, 0.5)",
    "rpm_delta": "clip(r + 0.060*c2, -1.0, 1.0)",
    "temporal_shape": "p(t) = sin(pi*t/7) - 0.5 for t = 0..7",
    "noise": "n0..n4, c0..c2 ~ N(0,1); phi ~ U(0,2pi); r ~ U(-0.6,0.6)",
    "target": "y[i] = clip(float(event.hazard), 0.0, 1.0) from a real PEND-GDIS event",
}

# Bounds used by the generator and asserted by tests. Kept here so the
# documentation, the metadata and the checks cannot drift apart.
FEATURE_BOUNDS: Dict[str, Tuple[float, float]] = {
    "path_error": (-1.0, 1.0),
    "heading_error": (-0.5, 0.5),
    "roughness": (0.0, 1.0),
    "slip": (0.0, 1.0),
    "lidar_min": (0.2, 4.0),
    "ultrasonic": (0.1, 1.0),
    "imu_tilt": (0.0, 0.7),
    "rpm_delta": (-1.0, 1.0),
}


def _load_field(csv_path: Path) -> Any:
    """Import D-050's HazardField lazily so this module imports before it lands."""
    from adaptive_robot.hazard import HazardField

    return HazardField.from_csv(csv_path)


def generate_hazard_dataset(field: Any, samples: int, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    """Return ``(X, y)`` with shapes ``(samples, 8, 8)`` and ``(samples,)``.

    ``field`` must expose ``sample_event(rng) -> HazardEvent`` where the event
    has a numeric ``hazard`` attribute (the D-050 ``HazardField`` API). Every
    draw, including the event draw, uses only ``np.random.default_rng(seed)``.
    """
    count = int(samples)
    if count <= 0:
        raise ValueError("samples must be a positive integer")

    rng = np.random.default_rng(seed)
    X = np.empty((count, SEQ_LEN, N_FEATURES), dtype=np.float64)
    y = np.empty(count, dtype=np.float64)

    t = np.arange(SEQ_LEN, dtype=np.float64)
    temporal = np.sin(np.pi * t / (SEQ_LEN - 1)) - 0.5
    angle_step = 2.0 * np.pi * t / (SEQ_LEN - 1)

    for i in range(count):
        event = field.sample_event(rng)
        hazard = float(event.hazard)
        if not np.isfinite(hazard):
            raise ValueError("HazardField returned a non-finite hazard value")
        h = float(np.clip(hazard, 0.0, 1.0))

        sensor_noise = rng.normal(0.0, 1.0, size=(SEQ_LEN, 5))
        control_noise = rng.normal(0.0, 1.0, size=(SEQ_LEN, 3))
        phi = float(rng.uniform(0.0, 2.0 * np.pi))
        rpm_offset = float(rng.uniform(-0.6, 0.6))

        roughness = np.clip(0.05 + 0.90 * h ** 0.85 + 0.020 * sensor_noise[:, 0] + 0.010 * temporal, 0.0, 1.0)
        slip = np.clip(0.02 + 0.90 * h ** 1.10 + 0.020 * sensor_noise[:, 1] + 0.010 * temporal, 0.0, 1.0)
        tilt = np.clip(0.01 + 0.50 * h + 0.010 * sensor_noise[:, 2] + 0.010 * temporal, 0.0, 0.7)
        lidar = np.clip(3.60 - 3.30 * h + 0.080 * sensor_noise[:, 3], 0.2, 4.0)
        ultrasonic = np.clip(0.75 - 0.55 * h + 0.020 * sensor_noise[:, 4], 0.1, 1.0)

        path_error = np.clip(0.30 * np.sin(phi + angle_step) + 0.050 * control_noise[:, 0], -1.0, 1.0)
        heading_error = np.clip(
            0.20 * np.sin(phi + 1.7 + angle_step) + 0.040 * control_noise[:, 1], -0.5, 0.5
        )
        rpm_delta = np.clip(rpm_offset + 0.060 * control_noise[:, 2], -1.0, 1.0)

        X[i] = np.column_stack(
            [path_error, heading_error, roughness, slip, lidar, ultrasonic, tilt, rpm_delta]
        )
        y[i] = h

    return X, y


def _json_safe(value: Any) -> Any:
    """Convert numpy/Path values from ``HazardField.describe()`` into JSON types."""
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(v) for v in value]
    return str(value)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_metadata(csv_path: Path, field: Any, X: np.ndarray, y: np.ndarray, seed: int) -> Dict[str, Any]:
    """Assemble the provenance document written next to the two arrays."""
    ranges: Dict[str, Dict[str, float]] = {}
    for index, name in enumerate(FEATURE_NAMES):
        column = X[:, :, index]
        ranges[name] = {
            "min": float(np.min(column)),
            "max": float(np.max(column)),
        }

    quantiles = np.quantile(y, [0.0, 0.25, 0.5, 0.75, 1.0])
    return {
        "schema_version": 1,
        "generator": "scripts/generate_hazard_dataset.py",
        "d_id": "D-051",
        "source_csv": {
            "filename": Path(csv_path).name,
            "path": str(csv_path),
            "sha256": _sha256(Path(csv_path)),
            "bytes": int(Path(csv_path).stat().st_size),
        },
        "field_description": _json_safe(field.describe()),
        "seed": int(seed),
        "samples": int(X.shape[0]),
        "shapes": {
            "X": list(X.shape),
            "y": list(y.shape),
        },
        "dtype": {
            "X": str(X.dtype),
            "y": str(y.dtype),
        },
        "window_length": int(SEQ_LEN),
        "feature_order": list(FEATURE_NAMES),
        "feature_ranges": ranges,
        "y_distribution": {
            "min": float(np.min(y)),
            "max": float(np.max(y)),
            "mean": float(np.mean(y)),
            "std": float(np.std(y)),
            "median": float(np.median(y)),
            "quantiles": {
                "0.00": float(quantiles[0]),
                "0.25": float(quantiles[1]),
                "0.50": float(quantiles[2]),
                "0.75": float(quantiles[3]),
                "1.00": float(quantiles[4]),
            },
        },
        "generation_formulas": dict(GENERATION_FORMULAS),
        "synthetic_sensor_windows": True,
        "not_real_robot_data": True,
        "hazard_source": (
            "Real PEND-GDIS disaster records via HazardField.sample_event; "
            "the 8-step sensor windows are SYNTHETIC and conditioned on event hazard."
        ),
        "array_naming_note": (
            "X_norm.npy / y_norm.npy names are retained for legacy/train.py; "
            "features are bounded physical units, not z-scored measurements."
        ),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--hazard-csv", default=DEFAULT_HAZARD_CSV, help="PEND-GDIS disaster locations CSV")
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR, help="directory for the .npy arrays and metadata")
    parser.add_argument("--samples", type=int, default=DEFAULT_SAMPLES, help="number of 8-step windows")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="numpy RNG seed")
    return parser


def _resolve_repo_relative(raw: str) -> Path:
    """Resolve documented repo-relative defaults regardless of the caller's cwd."""
    path = Path(raw)
    if not path.is_absolute():
        return _REPO_ROOT / path
    return path


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    csv_path = _resolve_repo_relative(args.hazard_csv)
    out_dir = _resolve_repo_relative(args.out_dir)
    if not csv_path.is_file():
        raise SystemExit(f"hazard CSV not found: {csv_path}")
    if args.samples <= 0:
        raise SystemExit("--samples must be a positive integer")

    field = _load_field(csv_path)
    X, y = generate_hazard_dataset(field, args.samples, args.seed)

    out_dir.mkdir(parents=True, exist_ok=True)
    x_path = out_dir / "X_norm.npy"
    y_path = out_dir / "y_norm.npy"
    metadata_path = out_dir / "dataset_metadata.json"
    np.save(x_path, X)
    np.save(y_path, y)
    metadata = build_metadata(csv_path, field, X, y, args.seed)
    metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print(f"Wrote {x_path} with shape {X.shape}")
    print(f"Wrote {y_path} with shape {y.shape}")
    print(f"Wrote {metadata_path}")
    print("Synthetic sensor windows conditioned on real PEND-GDIS hazard; not robot telemetry.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
