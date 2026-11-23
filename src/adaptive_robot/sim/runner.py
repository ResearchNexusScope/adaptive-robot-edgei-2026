"""End-to-end simulation runner reproducing the paper's reported results."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from ..config import (
    DataConfig,
    ModelConfig,
    PaperTargets,
    SHMSConfig,
    SimConfig,
    TrainConfig,
    to_dict,
)
from ..core.metrics import classification_report, flatten_report
from ..core.model import NumpyLTCNet
from ..data import Dataset, SplitDataset, generate_dataset, stratified_split
from ..deploy.command_mapper import CommandMapper
from ..optim.shms import SHMSOptimizer
from .controller import DriveController
from .metrics import NavigationResult, aggregate, compare_to_paper
from .planner import path_length, plan_path
from .robot import Beetlebot
from .sensors import SensorSuite
from .slam import SLAMMapper
from .world import paper_scenario


@dataclass
class SimulationReport:
    data: Dict[str, Any]
    training: Dict[str, Any]
    classification: Dict[str, Any]
    navigation: Dict[str, Any]
    paper_comparison: Dict[str, Any]
    scenarios: List[Dict[str, Any]] = field(default_factory=list)
    artifacts: List[str] = field(default_factory=list)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": 1,
            "data": self.data,
            "training": self.training,
            "classification": self.classification,
            "navigation": self.navigation,
            "paper_comparison": self.paper_comparison,
            "scenarios": self.scenarios,
            "artifacts": self.artifacts,
        }


class SimulationRunner:
    """Train the LTCNN with SHMS, then fly/beetle through mock disaster arenas."""

    def __init__(
        self,
        *,
        data_config: DataConfig | None = None,
        train_config: TrainConfig | None = None,
        shms_config: SHMSConfig | None = None,
        sim_config: SimConfig | None = None,
        targets: PaperTargets | None = None,
        output_dir: Path | str = Path("runs/simulation"),
    ):
        self.data_config = data_config or DataConfig()
        self.train_config = train_config or TrainConfig()
        self.shms_config = shms_config or SHMSConfig()
        self.sim_config = sim_config or SimConfig()
        self.targets = targets or PaperTargets()
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.split: SplitDataset | None = None
        self.model: NumpyLTCNet | None = None

    # ------------------------------------------------------------------- data
    def prepare_data(self) -> SplitDataset:
        dataset = generate_dataset(self.data_config)
        self.split = stratified_split(
            dataset,
            test_size=self.data_config.test_size,
            seed=self.train_config.seed,
            test_counts=(83, 74),  # camera-ready Table 1 support counts
        )
        return self.split

    # ---------------------------------------------------------------- training
    def train(self, split: SplitDataset | None = None) -> Tuple[NumpyLTCNet, Dict[str, Any]]:
        split = split or self.split or self.prepare_data()
        self.split = split
        cfg = self.train_config
        rng = np.random.default_rng(cfg.seed)
        perm = rng.permutation(len(split.train.X))
        cut = int(len(perm) * (1.0 - cfg.validation_split))
        search_x, search_y = split.train.X[perm[:cut]], split.train.y[perm[:cut]]
        val_x, val_y = split.train.X[perm[cut:]], split.train.y[perm[cut:]]

        def evaluate(params: Dict[str, Any]) -> float:
            model_cfg = ModelConfig.from_params(
                params, seq_len=self.data_config.seq_len, lr=float(params["lr"])
            )
            candidate = NumpyLTCNet(model_cfg, seed=cfg.seed)
            history = candidate.fit(
                search_x, search_y,
                epochs=cfg.search_epochs,
                batch_size=cfg.batch_size,
                validation_data=(val_x, val_y),
                seed=cfg.seed,
            )
            return history.best_val_loss

        print(f"[sim] SHMS: {self.shms_config.num_snails} snails x {self.shms_config.iterations} iterations", flush=True)
        search = SHMSOptimizer(ModelConfig().as_search_space(), evaluate, self.shms_config).optimize()
        print(f"[sim] SHMS best score={search.best_score:.6f} ({search.evaluations} evaluations)", flush=True)
        best_cfg = ModelConfig.from_params(
            search.best_params, seq_len=self.data_config.seq_len
        )
        model = NumpyLTCNet(best_cfg, seed=cfg.seed)
        history = model.fit(
            search_x, search_y,
            epochs=cfg.epochs,
            batch_size=cfg.batch_size,
            lr=best_cfg.lr,
            validation_data=(val_x, val_y),
            early_stopping_patience=cfg.early_stopping_patience,
            seed=cfg.seed,
        )
        self.model = model
        training_info = {
            "search": search.as_dict(),
            "best_params": search.best_params,
            "history": history.as_dict(),
            "final_epochs": len(history.epochs),
        }
        return model, training_info

    # -------------------------------------------------------------- navigation
    def _run_one(
        self,
        model: NumpyLTCNet,
        scenario: int,
        adaptive: bool,
    ) -> Tuple[NavigationResult, List[Tuple[float, float]], List[Dict[str, Any]]]:
        cfg = self.sim_config
        world = paper_scenario(cfg, scenario)
        path = plan_path(world)
        if len(path) < 2:
            raise RuntimeError(f"scenario {scenario}: no path from start to goal")
        shortest = path_length(path)
        rng = np.random.default_rng(cfg.seed + scenario * 1000 + int(adaptive))
        slam_rng = np.random.default_rng(cfg.seed + scenario * 1000 + 500)
        bot = Beetlebot.spawn(world, cfg)
        sensors = SensorSuite(cfg)
        controller = DriveController(cfg, CommandMapper(cfg.alpha, cfg.beta))
        slam = SLAMMapper(cfg)
        gate_x = world.size * 0.52

        for _ in range(cfg.max_steps):
            record = bot.step(
                world, path, model=model, sensors=sensors,
                controller=controller, rng=rng, adaptive=adaptive,
            )
            if record.get("done"):
                break
            if (adaptive and bot.last_reading is not None
                    and bot.steps % cfg.slam_update_every == 0):
                # SLAM runs at half the control rate; use every second ray to
                # keep the occupancy-grid update within the control budget.
                slam.update(
                    world, bot.pose,
                    bot.last_reading.lidar_ranges[::2],
                    bot.last_reading.angles[::2],
                    slam_rng,
                )

        result = NavigationResult(
            scenario=scenario,
            adaptive=adaptive,
            reached_goal=bot.reached_goal,
            steps=bot.steps,
            path_length=bot.distance_travelled,
            shortest_length=shortest,
            collisions=bot.collisions,
            on_path_fraction=bot.on_path_steps / max(1, bot.steps),
            mapping_accuracy=slam.mapping_accuracy(world) if adaptive else 0.0,
            localization_error_m=slam.mean_localization_error() if adaptive else 0.0,
            narrow_gap_passed=bool(bot.pose.x > gate_x + 0.2 and world.start[0] < gate_x),
            min_clearance_m=bot.min_clearance if np.isfinite(bot.min_clearance) else 0.0,
        )
        trail = [(float(r["x"]), float(r["y"])) for r in bot.history]
        return result, trail, bot.history

    # ------------------------------------------------------------------ output
    def _make_plots(
        self,
        history: Dict[str, Any],
        split: SplitDataset,
        model: NumpyLTCNet,
        worlds: List[Tuple[int, Any, List[Tuple[float, float]], List[Tuple[float, float]]]],
    ) -> None:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError:  # pragma: no cover
            return

        epochs = [e["epoch"] for e in history["epochs"]]
        train_loss = [e["loss"] for e in history["epochs"]]
        val_loss = [e["val_loss"] for e in history["epochs"] if e["val_loss"] is not None]
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(epochs[:len(train_loss)], train_loss, label="train")
        if val_loss:
            ax.plot(epochs[:len(val_loss)], val_loss, label="validation")
        ax.set_xlabel("epoch"); ax.set_ylabel("MSE"); ax.legend(); ax.set_title("LTCNN training")
        fig.tight_layout(); fig.savefig(self.output_dir / "loss_curve.png", dpi=120); plt.close(fig)

        pred = model.predict(split.test.X)
        fig, ax = plt.subplots(figsize=(5, 5))
        ax.scatter(split.test.y, pred, s=12, alpha=0.6)
        ax.plot([0, 1], [0, 1], "r--", lw=1)
        ax.set_xlabel("actual"); ax.set_ylabel("predicted"); ax.set_title("Prediction vs actual")
        fig.tight_layout(); fig.savefig(self.output_dir / "pred_vs_actual.png", dpi=120); plt.close(fig)

        for index, world, path, trail in worlds:
            fig, ax = plt.subplots(figsize=(6, 6))
            ax.imshow(world.grid, origin="lower", cmap="gray_r")
            if path:
                ax.plot([p[0] for p in path], [p[1] for p in path], "b--", lw=1, label="A* path")
            if trail:
                ax.plot([p[0] for p in trail], [p[1] for p in trail], "g-", lw=1.5, label="Beetlebot")
            ax.scatter(*world.start, c="green", s=60, label="start")
            ax.scatter(*world.goal, c="red", s=60, label="goal")
            ax.set_title(f"Scenario {index}: SLAM scenario"); ax.legend(loc="upper left", fontsize=7)
            fig.tight_layout(); fig.savefig(self.output_dir / f"trajectory_{index:02d}.png", dpi=120); plt.close(fig)

    # -------------------------------------------------------------------- main
    def run(self, *, make_plots: bool = True) -> SimulationReport:
        split = self.prepare_data()
        model, training_info = self.train(split)
        pred = model.predict(split.test.X)
        classes = flatten_report(classification_report(split.test.labels, pred))

        adaptive_results: List[NavigationResult] = []
        baseline_results: List[NavigationResult] = []
        scenario_records: List[Dict[str, Any]] = []
        plot_worlds: List[Tuple[int, Any, List[Tuple[float, float]], List[Tuple[float, float]]]] = []

        for index in range(self.sim_config.scenarios):
            print(f"[sim] scenario {index + 1}/{self.sim_config.scenarios}", flush=True)
            adaptive, trail, telemetry = self._run_one(model, index, adaptive=True)
            baseline, _, _ = self._run_one(model, index, adaptive=False)
            adaptive_results.append(adaptive)
            baseline_results.append(baseline)
            scenario_records.append({
                "scenario": index,
                "adaptive": adaptive.as_dict(),
                "baseline": baseline.as_dict(),
                "telemetry_tail": telemetry[-3:],
            })
            if len(plot_worlds) < 3:
                world = paper_scenario(self.sim_config, index)
                plot_worlds.append((index, world, plan_path(world), trail))

        nav = aggregate(adaptive_results, baseline_results)
        paper_metrics = {**classes, **nav}
        targets = to_dict(self.targets)
        comparison = compare_to_paper(paper_metrics, targets, self.targets.tolerance)

        model_path = self.output_dir / "model.npz"
        model.save(model_path)
        report = SimulationReport(
            data={
                "train_samples": split.train.n_samples,
                "test_samples": split.test.n_samples,
                "class_counts": {str(k): v for k, v in split.test.class_counts.items()},
                "sequence_length": self.data_config.seq_len,
            },
            training=training_info,
            classification=classes,
            navigation=nav,
            paper_comparison=comparison,
            scenarios=scenario_records,
            artifacts=[str(model_path)],
        )
        if make_plots:
            self._make_plots(training_info["history"], split, model, plot_worlds)
            for image in sorted(self.output_dir.glob("*.png")):
                report.artifacts.append(str(image))

        out = self.output_dir / "simulation_report.json"
        out.write_text(json.dumps(report.as_dict(), indent=2), encoding="utf-8")
        report.artifacts.append(str(out))
        return report
