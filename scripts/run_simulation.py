"""Train, simulate the Beetlebot scenarios and write the comparison report."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from adaptive_robot.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main(["simulate", *sys.argv[1:]]))
