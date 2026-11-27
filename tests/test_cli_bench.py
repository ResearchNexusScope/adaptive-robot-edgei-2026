"""D-040 CLI benchmark contract tests.

These tests exercise the real ``BenchmarkRunner`` through the CLI with tiny
episodes. They are written for the mother's central verifier; no pytest run or
verifier invocation happens in this spawn. No values are fabricated: every
number asserted here is read back from the generated report.
"""

from __future__ import annotations

import json
from pathlib import Path

from adaptive_robot.bench import PROPOSED_METHOD
from adaptive_robot.cli import build_parser, cmd_benchmark, main
from adaptive_robot.config import SimConfig

BASELINE = "pure_pursuit_geometric"
JSON_NAME = "benchmark_report.json"
MD_NAME = "benchmark_report.md"


def _args(out: Path, *extra: str):
    return build_parser().parse_args(["benchmark", "--out", str(out), *extra])


def _tiny(*extra: str):
    return (
        "--families", "flat",
        "--seeds", "7",
        "--episodes", "1",
        "--methods", PROPOSED_METHOD, BASELINE,
        "--max-steps", "2",
        *extra,
    )


def test_parser_accepts_benchmark_flags_and_defaults():
    args = build_parser().parse_args(["benchmark"])
    assert args.out == Path("runs/benchmark")
    assert args.families is None
    assert args.seeds is None
    assert args.methods is None
    assert args.episodes == 5
    assert args.max_steps is None
    assert args.seed == SimConfig().seed
    assert args.hazards is None

    args = _args(Path("runs/custom"),
                 "--families", "flat", "hills",
                 "--seeds", "11", "12",
                 "--methods", PROPOSED_METHOD, BASELINE,
                 "--hazards", "0", "0.5", "1",
                 "--episodes", "3",
                 "--max-steps", "4",
                 "--seed", "9")
    assert args.out == Path("runs/custom")
    assert args.families == ["flat", "hills"]
    assert args.seeds == [11, 12]
    assert args.methods == [PROPOSED_METHOD, BASELINE]
    assert args.hazards == [0.0, 0.5, 1.0]
    assert args.episodes == 3
    assert args.max_steps == 4
    assert args.seed == 9


def test_cmd_benchmark_real_tiny_run_writes_both_reports(tmp_path, capsys):
    out = tmp_path / "tiny"
    args = _args(out, *_tiny())
    assert cmd_benchmark(args) == 0

    json_path = out / JSON_NAME
    md_path = out / MD_NAME
    assert json_path.is_file()
    assert md_path.is_file()

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["status"] == "simulated"
    assert payload["not_experimental_data"] is True
    assert payload["families"] == ["flat"]
    assert payload["seeds"] == [7]
    assert len(payload["per_episode"]) == 2  # one family x one seed x two methods

    markdown = md_path.read_text(encoding="utf-8")
    assert "Status: simulated (not experimental data)" in markdown
    assert "Not experimental data: true" in markdown

    summary = json.loads(capsys.readouterr().out)
    assert summary["families"] == payload["families"]
    assert summary["seeds"] == payload["seeds"]
    assert summary["methods"] == payload["methods"]["order"]
    assert summary["json_report"] == str(json_path)
    assert summary["markdown_report"] == str(md_path)
    # Printed numbers are copied from the returned result, never invented.
    for method, values in summary["overall"].items():
        aggregate = payload["aggregates"]["fair"][method]["overall"]
        assert values["success"] == aggregate["success"]["mean"]
        assert values["spl"] == aggregate["spl"]["mean"]


def test_cmd_benchmark_invalid_family_returns_2_without_report(tmp_path, capsys):
    out = tmp_path / "bad_family"
    args = _args(out, "--families", "not_a_family", "--max-steps", "2")
    assert cmd_benchmark(args) == 2
    assert not (out / JSON_NAME).exists()
    assert not (out / MD_NAME).exists()
    assert "unknown terrain families" in capsys.readouterr().out


def test_cmd_benchmark_seed_episode_mismatch_returns_2_without_report(tmp_path, capsys):
    out = tmp_path / "bad_seeds"
    args = _args(out,
                 "--families", "flat",
                 "--seeds", "1", "2",
                 "--episodes", "1",
                 "--max-steps", "2")
    assert cmd_benchmark(args) == 2
    assert not (out / JSON_NAME).exists()
    assert not (out / MD_NAME).exists()
    assert "must match len(seeds)" in capsys.readouterr().out


def test_cmd_benchmark_is_byte_identical_across_runs(tmp_path):
    first, second = tmp_path / "a", tmp_path / "b"
    assert cmd_benchmark(_args(first, *_tiny())) == 0
    assert cmd_benchmark(_args(second, *_tiny())) == 0
    for name in (JSON_NAME, MD_NAME):
        left = (first / name).read_text(encoding="utf-8")
        right = (second / name).read_text(encoding="utf-8")
        assert left == right


def test_main_dispatches_benchmark(tmp_path):
    out = tmp_path / "dispatched"
    code = main(["benchmark", "--out", str(out),
                 "--families", "flat",
                 "--seeds", "7",
                 "--episodes", "1",
                 "--methods", PROPOSED_METHOD,
                 "--max-steps", "2"])
    assert code == 0
    assert (out / JSON_NAME).is_file()
    assert (out / MD_NAME).is_file()


# --------------------------------------------------------------------- D-060
def _hazard_tiny():
    return (*_tiny(), "--hazards", "0", "1")


def test_cmd_benchmark_forwards_hazards_and_reports_them(tmp_path, capsys):
    out = tmp_path / "hazard"
    assert cmd_benchmark(_args(out, *_hazard_tiny())) == 0

    payload = json.loads((out / JSON_NAME).read_text(encoding="utf-8"))
    assert payload["hazards"] == [0.0, 1.0]
    assert payload["design"]["hazards"] == [0.0, 1.0]
    # one family x one seed x two hazards x two methods
    assert len(payload["per_episode"]) == 4
    assert all(row["hazard_prior"] in (0.0, 1.0) for row in payload["per_episode"])
    fair = payload["aggregates"]["by_hazard"]["fair"]
    assert set(fair[PROPOSED_METHOD]["overall"]) == {"0.0", "1.0"}

    markdown = (out / MD_NAME).read_text(encoding="utf-8")
    assert "## Hazard severity levels" in markdown
    assert "NOT a geographic map" in markdown
    assert "| hazard | method |" in markdown

    summary = json.loads(capsys.readouterr().out)
    assert summary["hazards"] == [0.0, 1.0]
    assert summary["families"] == payload["families"]
    assert summary["methods"] == payload["methods"]["order"]


def test_cmd_benchmark_hazard_run_is_byte_identical_across_runs(tmp_path):
    first, second = tmp_path / "h1", tmp_path / "h2"
    assert cmd_benchmark(_args(first, *_hazard_tiny())) == 0
    assert cmd_benchmark(_args(second, *_hazard_tiny())) == 0
    for name in (JSON_NAME, MD_NAME):
        left = (first / name).read_text(encoding="utf-8")
        right = (second / name).read_text(encoding="utf-8")
        assert left == right


def test_cmd_benchmark_non_finite_hazard_returns_2_without_report(tmp_path, capsys):
    out = tmp_path / "bad_hazard"
    args = _args(out, *_tiny(), "--hazards", "nan")
    assert cmd_benchmark(args) == 2
    assert not (out / JSON_NAME).exists()
    assert not (out / MD_NAME).exists()
    assert "hazards must be finite" in capsys.readouterr().out
