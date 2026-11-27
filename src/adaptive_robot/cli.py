"""Command line interface: ``python -m adaptive_robot <command>``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

import numpy as np

from .config import DataConfig, ModelConfig, PaperTargets, SHMSConfig, SimConfig, TrainConfig, to_dict
from .core.metrics import classification_report, flatten_report
from .core.model import NumpyLTCNet
from .data import generate_dataset, load_dataset, save_dataset, save_legacy_npy, stratified_split
from .deploy.export import export_tflite, keras_from_numpy
from .optim.shms import SHMSOptimizer
from .sim.runner import SimulationRunner


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="adaptive-robot",
        description="LTCNN control + Beetlebot simulation (EDGEI 2026)",
    )
    parser.add_argument("--version", action="store_true", help="print version and exit")
    sub = parser.add_subparsers(dest="command")

    p_data = sub.add_parser("generate-data", help="create the synthetic sensor dataset")
    p_data.add_argument("--out", type=Path, default=Path("data/dataset.npz"))
    p_data.add_argument("--legacy-dir", type=Path, default=None,
                        help="also write X_norm.npy / y_norm.npy for legacy/train.py")
    p_data.add_argument("--seed", type=int, default=DataConfig().seed)

    p_train = sub.add_parser("train", help="train the LTCNN (optionally with SHMS)")
    p_train.add_argument("--data", type=Path, default=None)
    p_train.add_argument("--out", type=Path, default=TrainConfig().output_dir)
    p_train.add_argument("--epochs", type=int, default=TrainConfig().epochs)
    p_train.add_argument("--search", action="store_true", help="run SHMS before final training")
    p_train.add_argument("--tflite", action="store_true", help="also export TFLite models")
    p_train.add_argument("--seed", type=int, default=TrainConfig().seed)

    p_sim = sub.add_parser("simulate", help="train and run the Beetlebot simulations")
    p_sim.add_argument("--out", type=Path, default=Path("runs/simulation"))
    p_sim.add_argument("--scenarios", type=int, default=SimConfig().scenarios)
    p_sim.add_argument("--seed", type=int, default=SimConfig().seed)
    p_sim.add_argument("--no-plots", action="store_true")

    p_verify = sub.add_parser("verify", help="check a simulation report against paper targets")
    p_verify.add_argument("report", type=Path)
    p_verify.add_argument("--tolerance", type=float, default=PaperTargets().tolerance)

    p_bench = sub.add_parser(
        "benchmark",
        help="run the real paired terrain-adaptive benchmark and write JSON + Markdown reports",
    )
    p_bench.add_argument("--out", type=Path, default=Path("runs/benchmark"))
    p_bench.add_argument("--families", nargs="+", default=None,
                         help="terrain families (default: all seven)")
    p_bench.add_argument("--seeds", nargs="+", type=int, default=None,
                         help="explicit paired episode seeds (count must equal --episodes)")
    p_bench.add_argument("--methods", nargs="+", default=None,
                         help="controllers to include (default: proposed + fair baselines + oracle)")
    p_bench.add_argument("--hazards", nargs="+", type=float, default=None,
                         help="hazard severity levels in [0, 1], e.g. 0 0.5 1 "
                              "(default: none, legacy hazard-free cells)")
    p_bench.add_argument("--episodes", type=int, default=5,
                         help="episodes per (family, seed) cell")
    p_bench.add_argument("--max-steps", type=int, default=None,
                         help="control steps per episode (default: SimConfig.max_steps)")
    p_bench.add_argument("--seed", type=int, default=SimConfig().seed,
                         help="base seed used when --seeds is not supplied")

    return parser


def cmd_generate_data(args: argparse.Namespace) -> int:
    cfg = DataConfig(seed=args.seed)
    dataset = generate_dataset(cfg)
    path = save_dataset(args.out, dataset)
    print(json.dumps({
        "dataset": str(path),
        "samples": dataset.n_samples,
        "shape": list(dataset.X.shape),
        "class_counts": {str(k): v for k, v in dataset.class_counts.items()},
    }, indent=2))
    if args.legacy_dir:
        files = save_legacy_npy(args.legacy_dir, dataset)
        print("legacy files:", ", ".join(str(f) for f in files))
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    train_cfg = TrainConfig(epochs=args.epochs, seed=args.seed, output_dir=args.out)
    dataset = load_dataset(args.data) if args.data else generate_dataset(DataConfig(seed=args.seed))
    split = stratified_split(dataset, seed=args.seed)
    val_cut = int(len(split.train.X) * (1.0 - train_cfg.validation_split))
    rng = np.random.default_rng(args.seed)
    order = rng.permutation(len(split.train.X))
    fit_x, fit_y = split.train.X[order[:val_cut]], split.train.y[order[:val_cut]]
    val_x, val_y = split.train.X[order[val_cut:]], split.train.y[order[val_cut:]]

    params = {}
    search_info = None
    if args.search:
        def evaluate(candidate):
            cfg = ModelConfig.from_params(candidate)
            model = NumpyLTCNet(cfg, seed=args.seed)
            history = model.fit(
                fit_x, fit_y, epochs=train_cfg.search_epochs,
                batch_size=train_cfg.batch_size,
                validation_data=(val_x, val_y), seed=args.seed,
            )
            return history.best_val_loss
        search = SHMSOptimizer(ModelConfig().as_search_space(), evaluate, SHMSConfig(seed=args.seed)).optimize()
        params = search.best_params
        search_info = search.as_dict()

    model_cfg = ModelConfig.from_params(params, seq_len=DataConfig().seq_len)
    model = NumpyLTCNet(model_cfg, seed=args.seed)
    history = model.fit(
        fit_x, fit_y,
        epochs=train_cfg.epochs,
        batch_size=train_cfg.batch_size,
        lr=model_cfg.lr,
        validation_data=(val_x, val_y),
        early_stopping_patience=train_cfg.early_stopping_patience,
        seed=args.seed,
    )
    args.out.mkdir(parents=True, exist_ok=True)
    model_path = model.save(args.out / "model.npz")
    pred = model.predict(split.test.X)
    report = {
        "model": str(model_path),
        "params": model_cfg.__dict__,
        "search": search_info,
        "history": history.as_dict(),
        "test": flatten_report(classification_report(split.test.labels, pred)),
    }
    (args.out / "train_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({
        "model": str(model_path),
        "test_accuracy": report["test"]["accuracy"],
        "test_f1": report["test"]["weighted_avg_f1"],
        "auroc": report["test"]["auroc"],
    }, indent=2))

    if args.tflite:
        result = export_tflite(
            keras_from_numpy(model, model_cfg),
            out_dir=args.out,
            representative_data=[split.test.X[i] for i in range(min(200, len(split.test.X)))],
            config=model_cfg,
        )
        print(json.dumps(result.as_dict(), indent=2))
    return 0


def cmd_simulate(args: argparse.Namespace) -> int:
    runner = SimulationRunner(
        sim_config=SimConfig(scenarios=args.scenarios, seed=args.seed),
        output_dir=args.out,
    )
    report = runner.run(make_plots=not args.no_plots)
    print(json.dumps({
        "comparison_pass": report.paper_comparison["pass"],
        "test_accuracy": report.classification["accuracy"],
        "mapping_accuracy": report.navigation["mapping_accuracy"],
        "report": str(args.out / "simulation_report.json"),
    }, indent=2))
    return 0 if report.paper_comparison["pass"] else 2


def cmd_benchmark(args: argparse.Namespace) -> int:
    # Lazy import keeps the base CLI free of the simulator/benchmark stack.
    from .bench import BenchmarkRunner, write_json, write_markdown

    try:
        config = SimConfig(seed=args.seed)
        runner = BenchmarkRunner(
            config,
            families=args.families,
            seeds=args.seeds,
            methods=args.methods,
            hazards=args.hazards,
        )
        result = runner.run(args.episodes, max_steps=args.max_steps)
    except ValueError as exc:
        # Invalid families/methods or a seed/episode mismatch is a caller error,
        # never a successful run. Do not write any report in that case.
        print("benchmark failed: %s" % exc)
        return 2

    args.out.mkdir(parents=True, exist_ok=True)
    json_path = write_json(result, args.out / "benchmark_report.json")
    markdown_path = write_markdown(result, args.out / "benchmark_report.md")

    fair = result.methods.get("fair", [])
    overall = {
        method: {
            "success": result.aggregates["fair"][method]["overall"]["success"]["mean"],
            "spl": result.aggregates["fair"][method]["overall"]["spl"]["mean"],
        }
        for method in fair
    }
    summary = {
        "status": result.design.get("status"),
        "families": list(result.families),
        "seeds": list(result.seeds),
        "methods": list(result.methods.get("order", [])),
        "overall": overall,
        "json_report": str(json_path),
        "markdown_report": str(markdown_path),
    }
    # D-060: hazard levels appear in the printed summary only for hazard runs;
    # the legacy no-hazard stdout stays byte-identical.
    if result.design.get("hazards") is not None:
        summary["hazards"] = list(result.design["hazards"])
    print(json.dumps(summary, indent=2))
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    report = json.loads(args.report.read_text(encoding="utf-8"))
    comparison = report.get("paper_comparison")
    if not comparison:
        print("report has no paper_comparison section")
        return 3
    for key, check in comparison["checks"].items():
        flag = "PASS" if check["within_tolerance"] else "FAIL"
        print(f"{flag:4} {key:38} simulated={check['simulated']:<8} paper={check['paper']}")
    return 0 if comparison["pass"] else 2


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if getattr(args, "version", False):
        from . import __version__
        print(__version__)
        return 0
    if not args.command:
        parser.print_help()
        return 1
    return {
        "generate-data": cmd_generate_data,
        "train": cmd_train,
        "simulate": cmd_simulate,
        "verify": cmd_verify,
        "benchmark": cmd_benchmark,
    }[args.command](args)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
