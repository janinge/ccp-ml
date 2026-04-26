from __future__ import annotations

import argparse
import json
from pathlib import Path

from experiments.regression.core import (
    DEFAULT_VIEW_ORDER,
    load_workspace_bundle,
)
from experiments.regression.core.benchmark import (
    discover_pipelines,
    run_regression_benchmark_suite,
)
from experiments.regression.core.result_log import append_run_results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="List and run regression benchmark pipelines from the CLI.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("list", help="List discovered pipeline modules in run order.")

    run_all = subparsers.add_parser(
        "run-all",
        help="Run all benchmark suites (all feature views) in canonical order.",
    )
    run_view = subparsers.add_parser(
        "run-view",
        help="Run a single benchmark suite for one feature view.",
    )

    for subparser in (run_all, run_view):
        subparser.add_argument(
            "--base-table-path",
            type=Path,
            default=Path("inferred") / "base_table.parquet",
        )
        subparser.add_argument(
            "--satellite-features-path",
            type=Path,
            default=Path("inferred") / "satellite_features.parquet",
        )
        subparser.add_argument(
            "--clay-embeddings-path",
            "--embeddings-path",
            dest="clay_embeddings_path",
            type=Path,
            default=Path("inferred") / "sentinel2_embeddings.parquet",
            help="Path to CLAY embeddings parquet. --embeddings-path is kept as a compatibility alias.",
        )
        subparser.add_argument(
            "--satmae-embeddings-path",
            type=Path,
            default=Path("inferred") / "satmae_embeddings.parquet",
        )
        subparser.add_argument(
            "--implisat-features-path",
            type=Path,
            default=Path("inferred") / "implisat_features.parquet",
        )
        subparser.add_argument(
            "--output-dir",
            type=Path,
            default=Path("inferred"),
        )
        subparser.add_argument(
            "--cv-mode",
            choices=["research_country_year", "group_location", "kfold", "all"],
            default="research_country_year",
            help=(
                "Validation method. Use 'all' to run all three methods in sequence "
                "(research_country_year, group_location, kfold)."
            ),
        )
        subparser.add_argument("--seed", type=int, default=42)
        subparser.add_argument("--tune-catboost", action="store_true")
        subparser.add_argument("--tune-random-forest", action="store_true")
        subparser.add_argument("--n-trials", type=int, default=12)
        subparser.add_argument(
            "--tabpfn-mode",
            choices=["none", "numeric", "full"],
            default="none",
            help=(
                "TabPFN benchmark mode: none disables TabPFN, numeric uses only the "
                "numeric slice of the selected feature view, and full passes the whole "
                "selected view including categoricals when present."
            ),
        )
        subparser.add_argument(
            "--include-tabpfn",
            action="store_true",
            help="Deprecated compatibility flag. Equivalent to --tabpfn-mode=numeric.",
        )
        subparser.add_argument(
            "--nam-mode",
            choices=["none", "fast", "full"],
            default="none",
            help=(
                "NAM benchmark mode: none disables NAM, fast uses 20 epochs, "
                "full uses 50 epochs."
            ),
        )
        subparser.add_argument(
            "--summary-json",
            type=Path,
            default=Path("inferred") / "regression_benchmark_cli_summary.json",
        )

    run_view.add_argument("--view", choices=DEFAULT_VIEW_ORDER, required=True)

    return parser.parse_args()


def _progress_printer(event):
    trial_suffix = f" trial={event.trial_index}" if event.trial_index is not None else ""
    print(
        f"[{event.completed}/{event.total}] "
        f"{event.phase} pipeline={event.pipeline_name} fold={event.fold_label}{trial_suffix}"
    )


_ALL_CV_MODES = ["research_country_year", "group_location", "kfold"]


def _run_suite_for_view(
    *,
    bundle,
    view_name: str,
    cv_mode: str,
    seed: int,
    tune_catboost: bool,
    tune_random_forest: bool,
    n_trials: int,
    tabpfn_mode: str,
    nam_mode: str,
    output_dir: Path,
):
    print(f"\\n=== Running view: {view_name}  cv_mode: {cv_mode} ===")
    result = run_regression_benchmark_suite(
        bundle,
        view_name=view_name,
        cv_mode=cv_mode,
        seed=seed,
        tune_catboost=tune_catboost,
        tune_random_forest=tune_random_forest,
        n_trials=n_trials,
        tabpfn_mode=tabpfn_mode,
        nam_mode=nam_mode,
        default_seed=seed,
        output_dir=output_dir,
        progress_callback=_progress_printer,
    )
    ok_results = result["results"][result["results"]["status"] == "ok"]
    if ok_results.empty:
        print("No successful pipelines for this view.")
    else:
        best = ok_results.iloc[0]
        print(
            "Best pipeline: "
            f"{best['model_name']} mean_rmsle={best['mean_rmsle']:.5f} "
            f"fit_seconds={best['fit_seconds']:.2f}"
        )
    return result


def cmd_list() -> int:
    pipelines = discover_pipelines()
    print("Discovered pipelines (in run order):")
    for idx, pipeline in enumerate(pipelines, start=1):
        print(
            f"{idx:02d}. {pipeline.spec.name} "
            f"family={pipeline.spec.family} "
            f"views={','.join(pipeline.spec.supported_views)} "
            f"tabpfn_mode={pipeline.spec.tabpfn_mode} "
            f"nam_mode={pipeline.spec.nam_mode}"
        )
    return 0


def cmd_run(args: argparse.Namespace, *, view_names: list[str]) -> int:
    bundle = load_workspace_bundle(
        base_path=args.base_table_path,
        satellite_path=args.satellite_features_path,
        clay_embeddings_path=args.clay_embeddings_path,
        satmae_embeddings_path=args.satmae_embeddings_path,
        implisat_features_path=args.implisat_features_path,
    )

    summaries = []
    tabpfn_mode = "numeric" if args.include_tabpfn else args.tabpfn_mode
    nam_mode = args.nam_mode
    cv_modes = _ALL_CV_MODES if args.cv_mode == "all" else [args.cv_mode]
    for cv_mode in cv_modes:
        for view_name in view_names:
            result = _run_suite_for_view(
                bundle=bundle,
                view_name=view_name,
                cv_mode=cv_mode,
                seed=args.seed,
                tune_catboost=args.tune_catboost,
                tune_random_forest=args.tune_random_forest,
                n_trials=args.n_trials,
                tabpfn_mode=tabpfn_mode,
                nam_mode=nam_mode,
                output_dir=args.output_dir,
            )
            summaries.append(
                {
                    "cv_mode": cv_mode,
                    "view_name": view_name,
                    "best_model_name": result["best_model_name"],
                    "tuning_summary": result["tuning_summary"],
                    "results": result["results"].to_dict(orient="records"),
                }
            )
            log_path = append_run_results(
                args.output_dir,
                view_name=view_name,
                cv_mode=cv_mode,
                seed=args.seed,
                results=result["results"],
                tuned_params_by_family=result["tuned_params"],
            )
            print(f"  Appended results to {log_path}")

    args.summary_json.parent.mkdir(parents=True, exist_ok=True)
    args.summary_json.write_text(json.dumps(summaries, indent=2))
    print(f"\\nWrote CLI summary: {args.summary_json}")
    return 0


def main() -> int:
    args = parse_args()
    if args.command == "list":
        return cmd_list()
    if args.command == "run-view":
        return cmd_run(args, view_names=[args.view])
    if args.command == "run-all":
        return cmd_run(args, view_names=DEFAULT_VIEW_ORDER)
    raise ValueError(f"Unknown command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
