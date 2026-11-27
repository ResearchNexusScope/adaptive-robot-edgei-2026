"""Contract tests for the real-data PEND-GDIS hazard field (D-050).

The CSV is parsed once through module fixtures. Every record asserted here is
read from the real external file; the tests never inject synthetic rows into
the hazard field.
"""

from __future__ import annotations

import csv
import math
from collections import Counter
from dataclasses import astuple
from pathlib import Path

import numpy as np
import pytest

from adaptive_robot.hazard import (
    DECAY_YEARS,
    DISASTER_WEIGHTS,
    GRID_DEGREES,
    REFERENCE_YEAR,
    HazardField,
)

CSV_PATH = (
    Path(__file__).resolve().parents[1]
    / "data" / "external"
    / "pend-gdis-1960-2018-disasterlocations.csv"
)


@pytest.fixture(scope="module")
def field() -> HazardField:
    assert CSV_PATH.is_file(), "missing real PEND-GDIS CSV: %s" % CSV_PATH
    return HazardField.from_csv(CSV_PATH)


@pytest.fixture(scope="module")
def rows() -> list[dict]:
    with CSV_PATH.open("r", newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def _key(row: dict) -> tuple[int, int]:
    return (
        math.floor(float(row["latitude"]) / GRID_DEGREES),
        math.floor(float(row["longitude"]) / GRID_DEGREES),
    )


def _expected_totals(rows: list[dict]) -> Counter:
    """Recompute decayed weighted cell totals independently of the module."""
    totals: Counter = Counter()
    for row in rows:
        decay = math.exp(-(REFERENCE_YEAR - int(row["year"])) / DECAY_YEARS)
        totals[_key(row)] += DISASTER_WEIGHTS[row["disastertype"].strip()] * decay
    return totals


def _event_tuple(event) -> tuple:
    return astuple(event)


def test_weights_cover_the_eight_real_types_and_strip_csv_whitespace(rows):
    assert len(rows) == 39953
    raw_types = {row["disastertype"] for row in rows}
    assert {name.strip() for name in raw_types} == set(DISASTER_WEIGHTS)
    # One source token really does carry a trailing space.
    assert any(name != name.strip() for name in raw_types)
    assert all(weight > 0.0 for weight in DISASTER_WEIGHTS.values())


def test_describe_matches_parsed_csv_rows(field, rows):
    summary = field.describe()
    assert set(summary) == {
        "n_events", "n_skipped", "years", "types",
        "n_grid_cells", "max_hazard", "source",
    }
    assert summary["n_events"] == len(rows)
    assert summary["n_skipped"] == 0
    assert summary["years"] == {
        "min": min(int(row["year"]) for row in rows),
        "max": max(int(row["year"]) for row in rows),
    }
    assert summary["types"] == dict(
        sorted(Counter(row["disastertype"].strip() for row in rows).items())
    )
    assert summary["n_grid_cells"] == len({_key(row) for row in rows}) > 0
    assert summary["max_hazard"] == 1.0
    assert summary["source"] == CSV_PATH.name


def test_log1p_normalisation_matches_independent_recomputation(field, rows):
    totals = _expected_totals(rows)
    max_total = max(totals.values())
    busiest = max(totals, key=totals.get)
    typical = sorted(totals, key=totals.get)[len(totals) // 2]
    for key in (busiest, typical):
        lat = key[0] * GRID_DEGREES + GRID_DEGREES / 2.0
        lon = key[1] * GRID_DEGREES + GRID_DEGREES / 2.0
        expected = math.log1p(totals[key]) / math.log1p(max_total)
        assert field.hazard_at(lat, lon) == pytest.approx(expected, abs=1e-12)
    assert field.hazard_at(busiest[0] * GRID_DEGREES + 0.25,
                           busiest[1] * GRID_DEGREES + 0.25) == 1.0


def test_all_grid_probes_are_finite_and_bounded(field):
    for lat in np.arange(-89.0, 90.0, 7.0):
        for lon in np.arange(-179.0, 180.0, 11.0):
            value = field.hazard_at(float(lat), float(lon))
            assert math.isfinite(value)
            assert 0.0 <= value <= 1.0


def test_known_event_coordinates_have_positive_hazard(field, rows):
    for row in rows[:: max(1, len(rows) // 25)]:
        assert field.hazard_at(float(row["latitude"]), float(row["longitude"])) > 0.0


def test_empty_ocean_cell_has_zero_hazard(field, rows):
    occupied = {_key(row) for row in rows}
    assert (0, -280) not in occupied
    assert field.hazard_at(0.0, -140.0) == 0.0


def test_out_of_domain_and_nonfinite_queries_return_zero(field):
    for lat, lon in (
        (1000.0, 1000.0), (-1000.0, 0.0),
        (float("nan"), 0.0), (0.0, float("inf")),
        (float("nan"), float("nan")),
    ):
        value = field.hazard_at(lat, lon)
        assert value == 0.0
        assert math.isfinite(value)


def test_same_seed_gives_identical_draws(field):
    def draw(seed: int) -> list[tuple]:
        rng = np.random.default_rng(seed)
        return [_event_tuple(field.sample_event(rng)) for _ in range(30)]

    assert draw(11) == draw(11)
    assert draw(11) != draw(12)


def test_sampled_events_are_real_csv_records(field, rows):
    real = {
        (
            float(row["latitude"]), float(row["longitude"]),
            int(row["year"]), row["disastertype"].strip(), row["geo_id"].strip(),
        )
        for row in rows
    }
    rng = np.random.default_rng(7)
    for _ in range(400):
        event = field.sample_event(rng)
        assert (event.lat, event.lon, event.year, event.disastertype, event.geo_id) in real
        assert event.hazard == field.hazard_at(event.lat, event.lon)
        assert math.isfinite(event.hazard)
        assert 0.0 < event.hazard <= 1.0


def test_sampling_biases_toward_hazardous_cells(field, rows):
    totals = _expected_totals(rows)
    max_total = max(totals.values())
    uniform_mean = sum(
        math.log1p(totals[_key(row)]) / math.log1p(max_total) for row in rows
    ) / len(rows)
    rng = np.random.default_rng(123)
    draws = 3000
    sampled_mean = sum(field.sample_event(rng).hazard for _ in range(draws)) / draws
    assert sampled_mean > uniform_mean + 0.05
