"""Real-data disaster hazard field built from the PEND-GDIS event CSV.

Provenance
----------
The only source of hazard information is the external CSV
``data/external/pend-gdis-1960-2018-disasterlocations.csv`` (39,953 rows,
1960-2018, eight disaster types, one latitude/longitude per row). Every event
returned by this module is copied verbatim from that file: no coordinates,
years, types or geo_ids are invented, interpolated or resampled. The grid and
the hazard value attached to an event are deterministic transformations of the
real rows.

Modelling choices (NOT ground-truth severity measurements)
-----------------------------------------------------------
1. ``DISASTER_WEIGHTS`` maps each of the eight real ``disastertype`` tokens to
   an explicit severity weight. These numbers are a modelling choice for this
   benchmark, not a ranking measured by PEND-GDIS or any other authority. The
   CSV token ``extreme temperature `` has a trailing space; tokens are stripped
   before lookup so the dictionary key is the clean ``extreme temperature``.
2. Recency decay is ``exp(-(REFERENCE_YEAR - year) / DECAY_YEARS)`` with
   REFERENCE_YEAR = 2018 and DECAY_YEARS = 20. Recent events therefore count
   more than old ones, and a 2018 event keeps its full severity weight.
3. Weighted, decayed counts are summed onto 0.5-degree cells keyed by
   ``(floor(lat / 0.5), floor(lon / 0.5))``. Cell totals are normalised with
   ``log1p(total) / log1p(max_total)`` so every cell hazard lies in (0, 1] and
   the busiest cell has hazard exactly 1.0. Empty cells have hazard 0.0.

The public surface is intentionally small: :meth:`HazardField.from_csv`,
``hazard_at``, ``sample_event`` and ``describe``. No raw grid arrays, event
lists or random seeds are exposed.
"""

from __future__ import annotations

import csv
import math
from bisect import bisect_right
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

# Spatial and temporal resolution of the field.
GRID_DEGREES = 0.5
REFERENCE_YEAR = 2018
DECAY_YEARS = 20.0

# The documented PEND-GDIS source window. Rows outside it cannot be scored by
# the 2018-referenced decay and are treated as malformed.
SOURCE_FIRST_YEAR = 1960
SOURCE_LAST_YEAR = 2018

# Severity weights: a modelling choice, not ground-truth severity data.
DISASTER_WEIGHTS: Dict[str, float] = {
    "earthquake": 1.2,
    "volcanic activity": 1.1,
    "flood": 1.0,
    "storm": 1.0,
    "landslide": 0.9,
    "mass movement (dry)": 0.8,
    "extreme temperature": 0.6,
    "drought": 0.5,
}

_CellKey = Tuple[int, int]
# Validated row: (lat, lon, year, stripped type, geo_id token, decayed weight).
_Record = Tuple[float, float, int, str, str, float]


def _cell_key(lat: float, lon: float) -> _CellKey:
    """Map a WGS84 point to its 0.5-degree grid cell."""
    return (math.floor(lat / GRID_DEGREES), math.floor(lon / GRID_DEGREES))


@dataclass(frozen=True)
class HazardEvent:
    """A real PEND-GDIS record plus the hazard of its grid cell.

    ``geo_id`` is the CSV token preserved verbatim (the source uses integer
    ids, but keeping the token avoids silently coercing malformed values).
    """

    lat: float
    lon: float
    year: int
    disastertype: str
    geo_id: str
    hazard: float


class HazardField:
    """0.5-degree hazard grid derived from real disaster locations.

    Construction prefers :meth:`from_csv`, which validates every row and
    skips malformed ones. The direct constructor accepts already validated
    records of the documented ``_Record`` shape so the same normalisation is
    applied on every code path.
    """

    __slots__ = (
        "_cell_hazards", "_events", "_cumulative", "_total_weight",
        "_n_skipped", "_year_min", "_year_max", "_types", "_source",
    )

    def __init__(
        self,
        records: Sequence[_Record],
        n_skipped: int = 0,
        source: str = "",
    ) -> None:
        """Aggregate validated rows into cell hazards and real event records."""
        totals: Dict[_CellKey, float] = {}
        for lat, lon, _year, _dtype, _geo_id, weight in records:
            key = _cell_key(lat, lon)
            totals[key] = totals.get(key, 0.0) + weight

        max_total = max(totals.values(), default=0.0)
        denominator = math.log1p(max_total)
        self._cell_hazards: Dict[_CellKey, float] = {}
        if denominator > 0.0:
            for key, total in totals.items():
                value = math.log1p(total) / denominator
                self._cell_hazards[key] = min(1.0, max(0.0, value))

        events: List[HazardEvent] = []
        cumulative: List[float] = []
        running = 0.0
        for lat, lon, year, dtype, geo_id, _weight in records:
            hazard = self._cell_hazards[_cell_key(lat, lon)]
            events.append(HazardEvent(lat, lon, year, dtype, geo_id, hazard))
            running += hazard
            cumulative.append(running)

        self._events = tuple(events)
        self._cumulative = tuple(cumulative)
        self._total_weight = running
        self._n_skipped = int(n_skipped)
        years = [record[2] for record in records]
        self._year_min = min(years) if years else None
        self._year_max = max(years) if years else None
        self._types = Counter(record[3] for record in records)
        self._source = str(source)

    @classmethod
    def from_csv(cls, path: Path) -> "HazardField":
        """Parse the PEND-GDIS CSV, skipping malformed rows and counting them.

        A row is skipped when a required field is missing, coordinates are
        non-numeric/non-finite/outside WGS84, the year is outside the source
        window, the disaster type is unknown, or geo_id is empty. The CSV is
        read with ``utf-8-sig`` so a byte-order mark does not corrupt the first
        header name.
        """
        path = Path(path)
        required = ("year", "geo_id", "disastertype", "latitude", "longitude")
        records: List[_Record] = []
        skipped = 0

        with path.open("r", newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None or not set(required).issubset(reader.fieldnames):
                raise ValueError(
                    "CSV is missing required columns: %s"
                    % ", ".join(c for c in required if c not in (reader.fieldnames or ()))
                )
            for row in reader:
                try:
                    year = int(str(row["year"]).strip())
                    lat = float(str(row["latitude"]).strip())
                    lon = float(str(row["longitude"]).strip())
                    dtype = str(row["disastertype"]).strip()
                    geo_id = str(row["geo_id"]).strip()
                    if not (math.isfinite(lat) and math.isfinite(lon)):
                        raise ValueError("non-finite coordinates")
                    if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
                        raise ValueError("coordinates outside WGS84 domain")
                    if not (SOURCE_FIRST_YEAR <= year <= SOURCE_LAST_YEAR):
                        raise ValueError("year outside source window")
                    if not geo_id:
                        raise ValueError("empty geo_id")
                    weight = DISASTER_WEIGHTS[dtype]
                except (KeyError, TypeError, ValueError):
                    skipped += 1
                    continue

                decay = math.exp(-(REFERENCE_YEAR - year) / DECAY_YEARS)
                records.append((lat, lon, year, dtype, geo_id, weight * decay))

        return cls(records, skipped, path.name)

    def hazard_at(self, lat: float, lon: float) -> float:
        """Return the hazard of a point's 0.5-degree cell in [0, 1].

        Empty cells return 0.0. Non-finite coordinates and points outside the
        WGS84 domain also return 0.0 instead of raising or producing NaN.
        """
        lat = float(lat)
        lon = float(lon)
        if not (math.isfinite(lat) and math.isfinite(lon)):
            return 0.0
        if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
            return 0.0
        return self._cell_hazards.get(_cell_key(lat, lon), 0.0)

    def sample_event(self, rng: np.random.Generator) -> HazardEvent:
        """Sample a REAL event, weighting each record by its cell hazard.

        ``P(event i) = hazard(cell_i) / sum_j hazard(cell_j)``. Regions with a
        higher aggregated hazard are therefore drawn more often, but every
        returned tuple is copied from the CSV: coordinates are never synthesised.
        """
        if not self._events:
            raise ValueError("cannot sample from an empty hazard field")
        if self._total_weight > 0.0:
            target = float(rng.random()) * self._total_weight
            index = bisect_right(self._cumulative, target)
        else:
            index = int(float(rng.random()) * len(self._events))
        if index >= len(self._events):
            index = len(self._events) - 1
        return self._events[index]

    def describe(self) -> dict:
        """Return a JSON-friendly public summary (no arrays, events or seeds)."""
        return {
            "n_events": len(self._events),
            "n_skipped": self._n_skipped,
            "years": {"min": self._year_min, "max": self._year_max},
            "types": dict(sorted(self._types.items())),
            "n_grid_cells": len(self._cell_hazards),
            "max_hazard": max(self._cell_hazards.values(), default=0.0),
            "source": self._source,
        }
