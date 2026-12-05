"""Run ROS 2-topic-shaped deterministic sim A/B across controllers.

No rclpy, Gazebo or hardware needed. Reuses TerrainGym + hot-swappable backends.
Outputs strict JSON + Markdown with per-episode rows and per-method means.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from adaptive_robot.sim.ros2_sim import LtcSimHarness, SimScenario, summarize  # noqa: E402


def _hazards(values):
    out = []
    for v in values:
        v = str(v).strip().lower()
        out.append(None if v in {"none", "null", "0.5none"} else float(v))
    return tuple(out)


def _md(summary, results, scenario):
    lines = [
        "# ROS 2-shaped terrain sim — controller comparison",
        "",
        f"Scenario: `{scenario.name}`; families={list(scenario.families)}; "
        f"hazards={list(scenario.hazards)}; seeds={list(scenario.seeds)}; "
        f"max_steps={scenario.max_steps}; history={scenario.history}.",
        "",
        "**Honest scope:** deterministic `TerrainGym` (legacy wheel_base=0.32), "
        "ROS 2 topic names mirrored from `ros2/lyra_terrain_adaptive`. Not Gazebo, "
        "not the real 4-wheel VEEROBOT geometry, not hardware. `liquid` is an "
        "UNTRAINED genuine LTC reservoir unless you train/fine-tune it. "
        "No superiority or real-world claim.",
        "",
        "| Method | Episodes | Success | Path RMSE (m) | Heading RMSE (rad) | "
        "Max dev (m) | Progress eff. | Collisions | Energy (J) | Latency (ms) | Safe stops |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, d in summary.items():
        lines.append(
            f"| {name} | {d['episodes']} | {d['success']:.3f} | {d['path_rmse_m']:.3f} | "
            f"{d['heading_rmse_rad']:.3f} | {d['max_deviation_m']:.3f} | "
            f"{d['progress_efficiency']:.3f} | {d['collisions']:.2f} | "
            f"{d['energy_j']:.1f} | {d['latency_ms_per_step']:.3f} | {d['safe_stops']:.1f} |"
        )
    lines += [
        "",
        "## Per-episode rows",
        "",
        "| Method | Family | Hazard | Seed | Success | Steps | Path RMSE | Heading RMSE | Collisions |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        lines.append(
            f"| {r.method} | {r.family} | {r.hazard if r.hazard is not None else 'none'} | "
            f"{r.seed} | {int(r.success)} | {r.steps} | {r.path_rmse_m:.3f} | "
            f"{r.heading_rmse_rad:.3f} | {r.collisions} |"
        )
    lines += [
        "",
        "Lower path/heading RMSE = better tracking; success/efficiency higher is better. "
        "Statistical tests are not computed here; no significance or superiority claim.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default="default")
    ap.add_argument("--families", nargs="+", default=["hills", "rubble", "soil"])
    ap.add_argument("--hazards", nargs="+", default=["none"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[101, 102, 103])
    ap.add_argument("--methods", nargs="+", default=[
        "pure_pursuit", "dwa", "numpy", "liquid", "mpc", "static_ltc",
    ])
    ap.add_argument("--max-steps", type=int, default=600)
    ap.add_argument("--history", type=int, default=8)
    ap.add_argument("--enforce-untrained-gate", action="store_true",
                    help="Obey the backend UNTRAINED safe gate (not full hardware safety). Default OFF in sim so untrained LTC can be measured; hardware must still stop on safe=False.")
    args = ap.parse_args()

    scenario = SimScenario(
        name=args.name,
        families=tuple(args.families),
        hazards=_hazards(args.hazards),
        seeds=tuple(args.seeds),
        methods=tuple(args.methods),
        max_steps=int(args.max_steps),
        history=int(args.history),
        sim_allow_untrained=not args.enforce_untrained_gate,
    )
    harness = LtcSimHarness(scenario)
    results = harness.run_all(scenario)
    summary = summarize(results)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    payload = {
        "status": "simulated",
        "not_real_robot_data": True,
        "not_hardware": True,
        "scenario": {
            "name": scenario.name, "families": list(scenario.families),
            "hazards": [None if h is None else float(h) for h in scenario.hazards],
            "seeds": list(scenario.seeds), "methods": list(scenario.methods),
            "max_steps": scenario.max_steps, "history": scenario.history,
            "sim_allow_untrained": bool(scenario.sim_allow_untrained),
        },
        "topic_contract": harness.bus.contract.topics,
        "summary": summary,
        "episodes": [asdict(r) for r in results],
        "limitations": [
            "Deterministic TerrainGym, legacy wheel_base=0.32; not VEEROBOT 4-wheel skid-steer geometry.",
            "No camera/DINOv2 perception in core harness; terrain probabilities empty/stale.",
            "Liquid backend untrained unless readout fit externally; no pretrained LTC checkpoint.",
            "No significance testing, no real-world validation, no hardware latency.",
            "Same 8-step rolling sensor history for all methods; no oracle terrain leaked.",
            "sim_allow_untrained=True by default: the UNTRAINED gate is bypassed in sim so LTC can be measured; backend-internal obstacle safety may still zero motion; hardware must still stop on safe=False.",
        ],
    }
    (out / "ros2_sim.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (out / "ros2_sim.md").write_text(_md(summary, results, scenario), encoding="utf-8")
    print(json.dumps({"summary": summary, "json": str(out / "ros2_sim.json"),
                      "markdown": str(out / "ros2_sim.md")}, indent=2))


if __name__ == "__main__":
    main()
