# /// script
# [tool.marimo.opengraph]
# title = "Regression Benchmarks"
# description = "Run and compare benchmark pipelines across feature views and validation modes."
# ///

import marimo

__generated_with = "0.23.3"
app = marimo.App(width="full", auto_download=["html"])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Regression benchmarks

    This is the main notebook for evaluating results from all implemented model variations.
    """)
    return


@app.cell(hide_code=True)
def init():
    import altair as alt
    import json
    import marimo as mo
    import numpy as np
    import pandas as pd
    from pathlib import Path
    import sys
    from wigglystuff import ParallelCoordinates as _ParallelCoordinates
    from wigglystuff import TangleSlider as _TangleSlider

    def _ensure_repo_root_on_path():
        candidates = []
        file_value = globals().get("__file__")
        if file_value:
            candidates.append(Path(file_value).resolve())
        candidates.append(Path.cwd().resolve())

        for candidate in candidates:
            current = candidate if candidate.is_dir() else candidate.parent
            for parent in [current, *current.parents]:
                if (parent / "experiments").is_dir() and (parent / "notebooks").is_dir():
                    parent_str = str(parent)
                    if parent_str not in sys.path:
                        sys.path.insert(0, parent_str)
                    return parent
        return None

    _ensure_repo_root_on_path()

    from experiments.regression.core import (
        EMBEDDING_SOURCE_LABELS,
        estimate_total_steps,
        evaluate_model_spec as _evaluate_model_spec,
        fit_model_for_application,
        find_pipeline_by_name,
        load_workspace_bundle as _load_workspace_bundle,
        run_regression_benchmark_suite as _run_regression_benchmark_suite,
        select_pipelines,
    )
    from experiments.regression.core.result_log import append_run_results as _append_run_results

    JOIN_KEYS = ["location_id", "timestamp", "split"]
    BASE_TABLE_PATH = Path("inferred/base_table.parquet")
    SATELLITE_FEATURES_PATH = Path("inferred/satellite_features.parquet")
    CLAY_EMBEDDINGS_PATH = Path("inferred/sentinel2_embeddings.parquet")
    SATMAE_EMBEDDINGS_PATH = Path("inferred/satmae_embeddings.parquet")
    IMPLISAT_FEATURES_PATH = Path("inferred/implisat_features.parquet")
    OUTPUT_DIR = Path("inferred")
    EVAL_PREDICTIONS_PATH = OUTPUT_DIR / "regression_benchmark_eval_predictions.parquet"
    SUBMISSION_PATH = OUTPUT_DIR / "regression_benchmark_submission.csv"
    EXPORT_CONFIG_PATH = OUTPUT_DIR / "regression_benchmark_export_config.json"
    DEFAULT_SEED = 42

    def load_workspace_bundle(
        base_path=BASE_TABLE_PATH,
        satellite_path=SATELLITE_FEATURES_PATH,
        clay_embeddings_path=CLAY_EMBEDDINGS_PATH,
        satmae_embeddings_path=SATMAE_EMBEDDINGS_PATH,
        implisat_features_path=IMPLISAT_FEATURES_PATH,
    ):
        return _load_workspace_bundle(
            base_path=base_path,
            satellite_path=satellite_path,
            clay_embeddings_path=clay_embeddings_path,
            satmae_embeddings_path=satmae_embeddings_path,
            implisat_features_path=implisat_features_path,
        )

    def validation_rows(bundle):
        rows = [
            {
                "check": "base rows",
                "passed": len(bundle.base) == 2048,
                "detail": f"{len(bundle.base):,}",
            },
            {
                "check": "satellite rows",
                "passed": len(bundle.satellite) == len(bundle.base),
                "detail": f"{len(bundle.satellite):,}",
            },
            {
                "check": "train rows",
                "passed": len(bundle.train) == 1024,
                "detail": f"{len(bundle.train):,}",
            },
            {
                "check": "eval rows",
                "passed": len(bundle.eval) == 1024,
                "detail": f"{len(bundle.eval):,}",
            },
            {
                "check": "dead columns removed",
                "passed": len(bundle.dead_columns) > 0,
                "detail": ", ".join(bundle.dead_columns) if bundle.dead_columns else "none",
            },
            {
                "check": "join key uniqueness",
                "passed": not bundle.full.duplicated(JOIN_KEYS).any(),
                "detail": "one row per location-quarter",
            },
        ]

        for source, label in EMBEDDING_SOURCE_LABELS.items():
            embedding_table = bundle.embedding_tables[source]
            embedding_columns = bundle.embedding_columns_by_source[source]
            missing_train_rows = int(
                bundle.train[embedding_columns].isna().any(axis=1).sum()
            )
            rows.extend(
                [
                    {
                        "check": f"{label} embedding rows",
                        "passed": len(embedding_table) == len(bundle.base),
                        "detail": f"{len(embedding_table):,}",
                    }
                ]
            )
        return rows

    def evaluate_model_spec(
        frame,
        view_meta,
        cv_mode,
        seed,
        model_spec,
        tuned_params=None,
    ):
        if isinstance(model_spec, dict):
            pipeline_name = model_spec["name"]
        else:
            pipeline_name = model_spec
        pipeline = find_pipeline_by_name(pipeline_name)
        return _evaluate_model_spec(
            frame,
            view_meta=view_meta,
            cv_mode=cv_mode,
            seed=seed,
            pipeline=pipeline,
            tuned_params=tuned_params,
            default_seed=DEFAULT_SEED,
            output_dir=OUTPUT_DIR,
        )

    def available_pipelines(view_name, tabpfn_mode, nam_mode):
        return select_pipelines(view_name=view_name, tabpfn_mode=tabpfn_mode, nam_mode=nam_mode)

    def default_pipeline_name(view_name, tabpfn_mode, nam_mode):
        pipelines = available_pipelines(view_name, tabpfn_mode, nam_mode)
        if not pipelines:
            return None
        preferred = next(
            (
                pipeline
                for pipeline in pipelines
                if pipeline.spec.name != "dummy_mean" and pipeline.spec.family != "tabpfn"
            ),
            None,
        )
        if preferred is None:
            preferred = next(
                (pipeline for pipeline in pipelines if pipeline.spec.name != "dummy_mean"),
                pipelines[0],
            )
        return preferred.spec.name

    def run_benchmark_suite(
        bundle,
        view_name,
        cv_mode,
        seed,
        tune_catboost,
        tune_random_forest,
        n_trials,
        tabpfn_mode,
        nam_mode,
        progress_callback=None,
    ):
        result = _run_regression_benchmark_suite(
            bundle,
            view_name=view_name,
            cv_mode=cv_mode,
            seed=seed,
            tune_catboost=tune_catboost,
            tune_random_forest=tune_random_forest,
            n_trials=n_trials,
            tabpfn_mode=tabpfn_mode,
            nam_mode=nam_mode,
            default_seed=DEFAULT_SEED,
            output_dir=OUTPUT_DIR,
            progress_callback=progress_callback,
        )
        _append_run_results(
            OUTPUT_DIR,
            view_name=view_name,
            cv_mode=cv_mode,
            seed=seed,
            results=result["results"],
            tuned_params_by_family=result["tuned_params"],
        )
        return result

    def fit_export_predictions(
        bundle,
        view_name,
        model_name,
        seed,
        tuned_params_by_family=None,
    ):
        view_meta = bundle.feature_views[view_name]
        pipeline = find_pipeline_by_name(model_name)
        train_frame = bundle.train.reset_index(drop=True)
        eval_frame = bundle.eval.reset_index(drop=True)
        family_tuned_params = None
        if isinstance(tuned_params_by_family, dict):
            family_tuned_params = tuned_params_by_family.get(pipeline.spec.family)
        fit_result = fit_model_for_application(
            train_frame,
            eval_frame,
            view_meta=view_meta,
            pipeline=pipeline,
            seed=seed,
            default_seed=DEFAULT_SEED,
            output_dir=OUTPUT_DIR,
            tuned_params=family_tuned_params,
        )
        eval_log_predictions = fit_result["predicted_log"]
        eval_predictions = pd.Series(eval_log_predictions).map(float)
        eval_predictions = eval_predictions.map(
            lambda value: max(0.0, float(np.expm1(value)))
        )

        OUTPUT_DIR.mkdir(exist_ok=True)
        eval_prediction_frame = eval_frame[
            ["data_id", "location_id", "timestamp", "country", "geolocation_name"]
        ].copy()
        eval_prediction_frame["feature_view"] = view_name
        eval_prediction_frame["model_name"] = model_name
        eval_prediction_frame["construction_cost_per_m2_usd"] = (
            eval_predictions.to_numpy()
        )
        eval_prediction_frame.to_parquet(EVAL_PREDICTIONS_PATH, index=False)

        submission = eval_prediction_frame[
            ["data_id", "construction_cost_per_m2_usd"]
        ].copy()
        submission.to_csv(SUBMISSION_PATH, index=False)

        config_payload = {
            "version": 1,
            "feature_view": view_name,
            "model_name": model_name,
            "model_family": pipeline.spec.family,
            "seed": int(seed),
            "tuned_params_by_family": tuned_params_by_family or {},
            "exported_at": pd.Timestamp.utcnow().isoformat(),
        }
        EXPORT_CONFIG_PATH.write_text(
            json.dumps(config_payload, indent=2, sort_keys=True),
            encoding="utf-8",
        )

        return {
            "config": config_payload,
            "config_path": str(EXPORT_CONFIG_PATH),
            "eval_predictions": eval_prediction_frame,
            "submission": submission,
            "eval_path": str(EVAL_PREDICTIONS_PATH),
            "submission_path": str(SUBMISSION_PATH),
        }

    def run_research_diagnostics(bundle, seed=DEFAULT_SEED):
        diagnostics = []
        diagnostic_models = {
            "tabular_core": {"name": "ridge"},
            "tabular_sat": {"name": "ridge"},
            "tabular_core_plus_viirs_s2_products": {"name": "ridge"},
            "clay_pca": {"name": "ridge_pca64"},
            "satmae_pca": {"name": "ridge_pca64"},
            "tabular_core_plus_clay_cluster": {"name": "ridge_cluster"},
            "tabular_core_plus_satmae_cluster": {"name": "ridge_cluster"},
        }
        for cv_mode in ["research_country_year", "group_location", "kfold"]:
            for view_name, model_spec in diagnostic_models.items():
                try:
                    result_row, _ = evaluate_model_spec(
                        bundle.train.reset_index(drop=True),
                        view_meta=bundle.feature_views[view_name],
                        cv_mode=cv_mode,
                        seed=seed,
                        model_spec=model_spec,
                    )
                    diagnostics.append(
                        {
                            "feature_view": view_name,
                            "feature_label": bundle.feature_views[view_name]["label"],
                            "cv_mode": cv_mode,
                            "mean_rmsle": result_row["mean_rmsle"],
                            "std_rmsle": result_row["std_rmsle"],
                        }
                    )
                except Exception as exc:
                    diagnostics.append(
                        {
                            "feature_view": view_name,
                            "feature_label": bundle.feature_views[view_name]["label"],
                            "cv_mode": cv_mode,
                            "mean_rmsle": float("nan"),
                            "std_rmsle": float("nan"),
                            "notes": str(exc),
                        }
                    )
        return pd.DataFrame(diagnostics)

    def build_benchmark_artifacts(benchmark):
        empty = pd.DataFrame()
        if benchmark is None:
            return empty, empty, empty, empty, empty

        results = benchmark["results"].copy().reset_index(drop=True)
        leaderboard = (
            results[results["status"] == "ok"]
            .copy()
            .sort_values(["mean_rmsle", "fit_seconds"], na_position="last")
            .reset_index(drop=True)
        )
        if leaderboard.empty:
            return leaderboard, empty, empty, empty, empty

        best_score = float(leaderboard["mean_rmsle"].iloc[0])
        leaderboard["rank"] = np.arange(1, len(leaderboard) + 1)
        leaderboard["delta_vs_best"] = leaderboard["mean_rmsle"] - best_score
        leaderboard["mean_rmsle_low"] = (
            leaderboard["mean_rmsle"] - leaderboard["std_rmsle"]
        ).clip(lower=0)
        leaderboard["mean_rmsle_high"] = (
            leaderboard["mean_rmsle"] + leaderboard["std_rmsle"]
        )
        leaderboard["fit_seconds"] = leaderboard["fit_seconds"].clip(lower=1e-3)
        leaderboard["delta_label"] = leaderboard["delta_vs_best"].map(
            lambda value: "best" if abs(value) < 1e-9 else f"+{value:.4f}"
        )
        leaderboard["selection_label"] = "Dominated"

        values = leaderboard[["mean_rmsle", "fit_seconds"]].to_numpy(dtype=float)
        pareto_mask = []
        for idx, row in enumerate(values):
            dominated = False
            for other_idx, other in enumerate(values):
                if idx == other_idx:
                    continue
                if (
                    other[0] <= row[0]
                    and other[1] <= row[1]
                    and (other[0] < row[0] or other[1] < row[1])
                ):
                    dominated = True
                    break
            pareto_mask.append(not dominated)

        leaderboard["is_pareto"] = pareto_mask
        leaderboard.loc[leaderboard["is_pareto"], "selection_label"] = (
            "Pareto frontier"
        )
        leaderboard.loc[leaderboard["rank"] == 1, "selection_label"] = "Best score"

        oof_frames = []
        fold_rows = []
        subgroup_rows = []
        calibration_rows = []

        for model_name, raw_frame in benchmark["oof_by_model"].items():
            frame = raw_frame.copy()
            frame["model_name"] = model_name
            safe_actual = frame["actual_usd"].clip(lower=1.0)
            frame["signed_pct_error"] = (
                frame["predicted_usd"] - frame["actual_usd"]
            ) / safe_actual
            frame["abs_pct_error"] = frame["signed_pct_error"].abs()
            frame["residual_direction"] = np.where(
                frame["residual_usd"] >= 0,
                "Over prediction",
                "Under prediction",
            )

            decile_count = max(1, min(10, len(frame)))
            frame["actual_decile"] = (
                pd.qcut(
                    frame["actual_usd"].rank(method="first"),
                    q=decile_count,
                    labels=False,
                    duplicates="drop",
                ).astype("Int64")
                + 1
            )
            frame["predicted_decile"] = (
                pd.qcut(
                    frame["predicted_usd"].rank(method="first"),
                    q=decile_count,
                    labels=False,
                    duplicates="drop",
                ).astype("Int64")
                + 1
            )
            oof_frames.append(frame)

            for fold_name, fold_frame in frame.groupby("fold", dropna=False):
                fold_rows.append(
                    {
                        "model_name": model_name,
                        "fold": fold_name,
                        "rows": int(len(fold_frame)),
                        "rmsle": float(
                            np.sqrt(
                                np.mean(
                                    (
                                        fold_frame["predicted_log"].to_numpy()
                                        - fold_frame["actual_log"].to_numpy()
                                    )
                                    ** 2
                                )
                            )
                        ),
                        "mae_usd": float(fold_frame["abs_residual_usd"].mean()),
                        "median_signed_pct_error": float(
                            fold_frame["signed_pct_error"].median()
                        ),
                    }
                )

            subgroup_frame = (
                frame.groupby(["country", "year"], dropna=False)
                .agg(
                    rows=("row_id", "size"),
                    mean_abs_resid=("abs_residual_usd", "mean"),
                    median_signed_pct_error=("signed_pct_error", "median"),
                    p90_abs_pct_error=(
                        "abs_pct_error",
                        lambda values: float(np.quantile(values, 0.9)),
                    ),
                )
                .reset_index()
            )
            subgroup_frame["model_name"] = model_name
            subgroup_rows.append(subgroup_frame)

            calibration_frame = (
                frame.groupby("predicted_decile", dropna=False)
                .agg(
                    rows=("row_id", "size"),
                    predicted_bin_mean=("predicted_usd", "mean"),
                    actual_bin_mean=("actual_usd", "mean"),
                    mean_abs_pct_error=("abs_pct_error", "mean"),
                    median_signed_pct_error=("signed_pct_error", "median"),
                )
                .reset_index()
            )
            calibration_frame["model_name"] = model_name
            calibration_frame["predicted_decile_label"] = calibration_frame[
                "predicted_decile"
            ].map(lambda value: f"D{int(value)}" if pd.notna(value) else "n/a")
            calibration_rows.append(calibration_frame)

        oof_long = pd.concat(oof_frames, ignore_index=True)
        fold_metrics = pd.DataFrame(fold_rows)
        subgroup_metrics = pd.concat(subgroup_rows, ignore_index=True)
        calibration_metrics = pd.concat(calibration_rows, ignore_index=True)
        return (
            leaderboard,
            oof_long,
            fold_metrics,
            subgroup_metrics,
            calibration_metrics,
        )

    _ = alt.data_transformers.enable("vegafusion")
    return (
        DEFAULT_SEED,
        EMBEDDING_SOURCE_LABELS,
        alt,
        available_pipelines,
        build_benchmark_artifacts,
        default_pipeline_name,
        estimate_total_steps,
        find_pipeline_by_name,
        fit_export_predictions,
        load_workspace_bundle,
        mo,
        pd,
        run_benchmark_suite,
        run_research_diagnostics,
        validation_rows,
    )


@app.cell(hide_code=True)
def workspace_summary(
    EMBEDDING_SOURCE_LABELS,
    alt,
    load_workspace_bundle,
    mo,
    run_research_diagnostics,
    validation_rows,
):
    from wigglystuff import ParallelCoordinates as _ParallelCoordsSummary

    bundle = load_workspace_bundle()
    checks = validation_rows(bundle)
    validation_frame = __import__("pandas").DataFrame(checks)

    status_cards = []
    for row in checks:
        kind = "success" if row["passed"] else "danger"
        status_cards.append(
            mo.callout(
                mo.md(f"**{row['check']}**\n\n{row['detail']}"),
                kind=kind,
            )
        )

    stats = [
        mo.callout(
            mo.md(
                f"**{len(bundle.train):,} train / {len(bundle.eval):,} eval**\n\n"
                f"{bundle.train['location_id'].nunique()} locations"
            ),
            kind="info",
        ),
        mo.callout(
            mo.md(
                f"**{len(bundle.satellite_columns)} engineered satellite features**\n\n"
                + " / ".join(
                    f"{bundle.embedding_dimensions_by_source[source]} "
                    f"{EMBEDDING_SOURCE_LABELS[source]} dimensions"
                    for source in EMBEDDING_SOURCE_LABELS
                )
            ),
            kind="info",
        ),
        mo.callout(
            mo.md(
                f"**Dropped all-null schema**\n\n"
                f"{', '.join(bundle.dead_columns)}"
            ),
            kind="warn",
        ),
    ]

    diagnostics = run_research_diagnostics(bundle)

    diagnostics_chart = (
        alt.Chart(diagnostics)
        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
        .encode(
            alt.X("feature_label:N", title=None, sort="-y"),
            alt.Y("mean_rmsle:Q", title="RMSLE"),
            alt.Color("cv_mode:N", title="CV mode"),
            tooltip=["feature_label:N", "cv_mode:N", alt.Tooltip("mean_rmsle:Q", format=".4f")],
            xOffset="cv_mode:N",
        )
        .properties(height=320, width=720, title="Ridge across feature views")
    )

    mo.vstack(
        [
            mo.hstack(stats, justify="start"),
            mo.md("## Data import result"),
            # mo.hstack(status_cards[:5], justify="start"),
            # mo.hstack(status_cards[5:], justify="start"),
            mo.ui.table(validation_frame, label="Validation"),
            diagnostics_chart
        ]
    )
    return (bundle,)


@app.cell(hide_code=True)
def controls(DEFAULT_SEED, bundle, mo):
    feature_view = mo.ui.dropdown(
        options={meta["label"]: name for name, meta in bundle.feature_views.items()},
        value="Tabular Baseline",
        label="Feature view",
    )
    cv_mode = mo.ui.radio(
        options={
            "Hold out (country-year tuples)": "research_country_year",
            "GroupKFold by location": "group_location",
            "KFold": "kfold",
        },
        value="Hold out (country-year tuples)",
        inline=False,
        label="Validation method",
    )
    seed = mo.ui.number(
        start=0,
        stop=10_000,
        step=1,
        value=DEFAULT_SEED,
        label="Random seed",
    )
    tune_catboost = mo.ui.switch(
        value=False,
        label="Tune CatBoost",
    )
    tune_random_forest = mo.ui.switch(
        value=False,
        label="Tune Random Forest",
    )
    n_trials = mo.ui.slider(
        start=4,
        stop=42,
        step=2,
        value=12,
        show_value=True,
        include_input=True,
        label="Optuna trials",
    )
    tabpfn_mode = mo.ui.radio(
        options={
            "Off": "none",
            "Numeric": "numeric",
            "Full": "full",
        },
        value="Off",
        inline=False,
        label="TabPFN mode",
    )
    nam_mode = mo.ui.radio(
        options={
            "Off": "none",
            "Fast": "fast",
            "Full": "full",
        },
        value="Off",
        inline=False,
        label="NAM mode",
    )
    include_dummy_mean = mo.ui.checkbox(
        value=False,
        label="Include dummy_mean in leaderboard/plots",
    )
    run_experiments = mo.ui.run_button(
        kind="success",
        label="Run selected regression benchmark",
        tooltip="Benchmarks the selected feature view under the selected CV mode.",
    )
    export_predictions = mo.ui.run_button(
        kind="warn",
        label="Fit selected model + export predictions",
        tooltip="Writes Parquet predictions and a submission CSV to inferred/.",
    )

    mo.vstack(
        [
            mo.md("## Experiment Launch Control"),
            mo.hstack([feature_view, cv_mode], justify="start"),
            mo.hstack(
                [
                    seed,
                    tune_catboost,
                    tune_random_forest,
                    tabpfn_mode,
                    nam_mode,
                    include_dummy_mean,
                ],
                justify="start",
            ),
            mo.hstack([n_trials, run_experiments, export_predictions], justify="start"),
        ]
    )
    return (
        cv_mode,
        export_predictions,
        feature_view,
        include_dummy_mean,
        n_trials,
        nam_mode,
        run_experiments,
        seed,
        tabpfn_mode,
        tune_catboost,
        tune_random_forest,
    )


@app.cell(hide_code=True)
def benchmark_results(
    bundle,
    cv_mode,
    estimate_total_steps,
    feature_view,
    mo,
    n_trials,
    nam_mode,
    run_benchmark_suite,
    run_experiments,
    seed,
    tabpfn_mode,
    tune_catboost,
    tune_random_forest,
):
    if not run_experiments.value:
        benchmark_results_status = mo.callout(
            mo.md(
                "Pick a feature view, then click **Run selected regression benchmark**."
            ),
            kind="info",
        )
        benchmark = None
    else:
        run_seed = int(seed.value)
        total_steps = max(
            1,
            estimate_total_steps(
                bundle.train.reset_index(drop=True),
                view_name=feature_view.value,
                cv_mode=cv_mode.value,
                seed=run_seed,
                tune_catboost=tune_catboost.value,
                tune_random_forest=tune_random_forest.value,
                n_trials=int(n_trials.value),
                tabpfn_mode=tabpfn_mode.value,
                nam_mode=nam_mode.value,
            ),
        )
        with mo.status.progress_bar(
            total=total_steps,
            title="Running regression benchmark",
        ) as bar:
            benchmark = run_benchmark_suite(
                bundle=bundle,
                view_name=feature_view.value,
                cv_mode=cv_mode.value,
                seed=run_seed,
                tune_catboost=tune_catboost.value,
                tune_random_forest=tune_random_forest.value,
                n_trials=int(n_trials.value),
                tabpfn_mode=tabpfn_mode.value,
                nam_mode=nam_mode.value,
                progress_callback=lambda _event: bar.update(1),
            )
        benchmark_results_status = mo.md("")

    benchmark_results_status
    return (benchmark,)


@app.cell(hide_code=True)
def _(bundle, feature_view, mo):
    selected_view_name = feature_view.value
    if selected_view_name not in bundle.feature_views:
        selected_view_name = next(
            (
                name
                for name, meta in bundle.feature_views.items()
                if meta["label"] == feature_view.value
            ),
            "tabular_core",
        )
    selected_view_meta = bundle.feature_views[selected_view_name]
    selected_feature_count = selected_view_meta.get("feature_count")
    if selected_feature_count is None:
        if selected_view_meta["kind"] in {"tabular", "embedding"}:
            selected_feature_count = len(selected_view_meta["columns"])
        else:
            selected_feature_count = len(selected_view_meta["tabular_columns"]) + 1

    control_feature_summary = mo.callout(
        mo.md(
            f"**Selected feature view:** `{selected_view_meta['label']}`\n\n"
            f"**Feature set length:** `{int(selected_feature_count)}`"
        ),
        kind="info",
    )
    control_feature_summary
    return


@app.cell(hide_code=True)
def benchmark_diagnostics_data(
    benchmark,
    build_benchmark_artifacts,
    include_dummy_mean,
):
    (
        leaderboard_frame,
        oof_long,
        fold_metrics,
        subgroup_metrics,
        calibration_metrics,
    ) = build_benchmark_artifacts(benchmark)
    if (
        not include_dummy_mean.value
        and not leaderboard_frame.empty
        and "model_name" in leaderboard_frame.columns
    ):
        model_mask = leaderboard_frame["model_name"] != "dummy_mean"
        leaderboard_frame = leaderboard_frame[model_mask].copy()
        visible_models = set(leaderboard_frame["model_name"].tolist())

        def _filter_by_visible_models(frame):
            if frame.empty or "model_name" not in frame.columns:
                return frame
            return frame[frame["model_name"].isin(visible_models)].copy()

        oof_long = _filter_by_visible_models(oof_long)
        fold_metrics = _filter_by_visible_models(fold_metrics)
        subgroup_metrics = _filter_by_visible_models(subgroup_metrics)
        calibration_metrics = _filter_by_visible_models(calibration_metrics)
    return (
        calibration_metrics,
        fold_metrics,
        leaderboard_frame,
        oof_long,
        subgroup_metrics,
    )


@app.cell(hide_code=True)
def benchmark_view(
    alt,
    benchmark,
    bundle,
    feature_view,
    include_dummy_mean,
    leaderboard_frame,
    mo,
):
    from wigglystuff import ParallelCoordinates as _ParallelCoordsBenchmark

    selected_view_label = feature_view.value
    if selected_view_label in bundle.feature_views:
        selected_view_label = bundle.feature_views[selected_view_label]["label"]
    else:
        selected_view_label = next(
            (
                meta["label"]
                for meta in bundle.feature_views.values()
                if meta["label"] == feature_view.value
            ),
            str(feature_view.value),
        )

    if benchmark is None:
        benchmark_panel = mo.callout(
            mo.md(
                "Run a benchmark to populate the model-selection, stability, calibration, and residual diagnostics."
            ),
            kind="info",
        )
        best_name = None
        good_results = __import__("pandas").DataFrame()
    else:
        results = benchmark["results"]
        if not include_dummy_mean.value and "model_name" in results:
            results = results[results["model_name"] != "dummy_mean"].copy()
        good_results = leaderboard_frame.copy()
        best_name = (
            good_results["model_name"].iloc[0]
            if not good_results.empty
            else None
        )
        tuning_summary = benchmark["tuning_summary"]
        tuned_params = benchmark["tuned_params"]

        results_table = mo.ui.table(results, label="Benchmark results")
        plot_frame = good_results.copy()
        if not plot_frame.empty:
            leaderboard_model_order = plot_frame["model_name"].tolist()
            plot_frame["model"] = plot_frame["model_name"]
            plot_frame["fit_seconds"] = plot_frame["fit_seconds"].round(2)
            plot_frame["mean_rmsle"] = plot_frame["mean_rmsle"].round(4)
            plot_frame["std_rmsle"] = plot_frame["std_rmsle"].round(4)
            leaderboard_pc = _ParallelCoordsBenchmark(
                data=plot_frame[
                    [
                        "model",
                        "mean_rmsle",
                        "std_rmsle",
                        "fit_seconds",
                        "family",
                        "selection_label",
                    ]
                ],
                color_by="family",
                height=360,
            )
            leaderboard_chart = (
                alt.layer(
                    alt.Chart(plot_frame)
                    .mark_rule(strokeWidth=4, opacity=0.55)
                    .encode(
                        alt.X("mean_rmsle_low:Q", title="Mean RMSLE"),
                        alt.X2("mean_rmsle_high:Q"),
                        alt.Y("model_name:N", title=None, sort=leaderboard_model_order),
                        alt.Color("family:N", title="Family"),
                        tooltip=[
                            "model_name:N",
                            "selection_label:N",
                            alt.Tooltip("mean_rmsle:Q", format=".4f"),
                            alt.Tooltip("std_rmsle:Q", format=".4f"),
                            alt.Tooltip("delta_vs_best:Q", format=".4f"),
                            alt.Tooltip("fit_seconds:Q", format=".2f"),
                        ],
                    ),
                    alt.Chart(plot_frame)
                    .mark_bar(cornerRadiusEnd=4)
                    .encode(
                        alt.X("mean_rmsle:Q", title="Mean RMSLE"),
                        alt.Y(
                            "model_name:N",
                            title=None,
                            sort=leaderboard_model_order,
                        ),
                        alt.Color("family:N", title="Family"),
                        tooltip=[
                            "model_name:N",
                            "selection_label:N",
                            alt.Tooltip("mean_rmsle:Q", format=".4f"),
                            alt.Tooltip("std_rmsle:Q", format=".4f"),
                            alt.Tooltip("delta_vs_best:Q", format=".4f"),
                            alt.Tooltip("fit_seconds:Q", format=".2f"),
                        ],
                    ),
                    alt.Chart(plot_frame)
                    .mark_text(align="left", baseline="middle", dx=6, fontSize=12)
                    .encode(
                        alt.X("mean_rmsle_high:Q"),
                        alt.Y("model_name:N", sort=leaderboard_model_order),
                        text="delta_label:N",
                    ),
                )
                .resolve_scale(color="shared")
                .properties(
                    height=max(180, 46 * len(plot_frame)),
                    width=460,
                    title=f"Leaderboard for {selected_view_label}",
                )
            )

            pareto_chart = (
                alt.Chart(plot_frame)
                .mark_point(size=170, filled=True, opacity=0.85)
                .encode(
                    alt.X(
                        "fit_seconds:Q",
                        title="Fit seconds (log scale)",
                        scale=alt.Scale(type="log"),
                    ),
                    alt.Y("mean_rmsle:Q", title="Mean RMSLE"),
                    alt.Color("family:N", title="Family"),
                    alt.Shape("selection_label:N", title="Selection status"),
                    tooltip=[
                        "model_name:N",
                        "family:N",
                        "selection_label:N",
                        alt.Tooltip("mean_rmsle:Q", format=".4f"),
                        alt.Tooltip("std_rmsle:Q", format=".4f"),
                        alt.Tooltip("delta_vs_best:Q", format=".4f"),
                        alt.Tooltip("fit_seconds:Q", format=".2f"),
                    ],
                )
                .properties(
                    height=max(180, 46 * len(plot_frame)),
                    width=360,
                    title="Score vs fit-time Pareto view",
                )
            )
        else:
            leaderboard_pc = mo.callout(
                mo.md("No successful model runs."),
                kind="danger",
            )
            leaderboard_chart = mo.md("No leaderboard available.")
            pareto_chart = mo.md("No Pareto view available.")

        if tuned_params:
            tuning_lines = []
            for family in sorted(tuned_params):
                summary = tuning_summary.get(family, {})
                tuning_lines.append(
                    f"- `{family}`: params `{tuned_params[family]}` | "
                    f"best mean RMSLE `{summary.get('best_value', float('nan')):.4f}` "
                    f"over `{summary.get('n_trials', 0)}` trials"
                )
            tuning_text = "Tuning summary:\n" + "\n".join(tuning_lines)
        else:
            tuning_text = "Optuna tuning was not used for this run."
        benchmark_panel = mo.vstack(
            [
                mo.callout(
                    mo.md(
                        f"**Best available model:** `{best_name}`\n\n"
                        "Use the interval bars to read score uncertainty and the Pareto plot to catch slower-and-worse options.\n\n"
                        f"{tuning_text}\n\n"
                        "Embedding geometry inspection lives in `notebooks/embedding_geometry_explorer.py`.\n\n"
                        "CatBoost SHAP exploration lives in `notebooks/catboost_shap_explorer.py` after exporting a selection."
                    ),
                    kind="success" if best_name else "danger",
                ),
                mo.hstack([leaderboard_chart, pareto_chart], justify="start"),
                leaderboard_pc,
                results_table,
            ]
        )
    benchmark_panel
    return best_name, good_results


@app.cell(hide_code=True)
def benchmark_model_selector(best_name, good_results, mo):
    if best_name is None or good_results.empty:
        benchmark_model_selector_panel = mo.callout(
            mo.md("No successful model runs are available to inspect yet."),
            kind="info",
        )
        benchmark_model_selector = None
    else:
        benchmark_model_selector = mo.ui.dropdown(
            options=good_results["model_name"].tolist(),
            value=best_name,
            label="Benchmark result model",
        )
        benchmark_model_selector_panel = benchmark_model_selector
    benchmark_model_selector_panel
    return (benchmark_model_selector,)


@app.cell(hide_code=True)
def selected_model_summary(benchmark_model_selector, leaderboard_frame, mo):
    if benchmark_model_selector is None or leaderboard_frame.empty:
        selected_model_record = None
        selected_model_summary_panel = mo.callout(
            mo.md("Select a successful model to see its score-vs-speed tradeoff."),
            kind="info",
        )
    else:
        selected_frame = leaderboard_frame[
            leaderboard_frame["model_name"] == benchmark_model_selector.value
        ].copy()
        selected_model_record = (
            selected_frame.iloc[0].to_dict() if not selected_frame.empty else None
        )
        if selected_model_record is None:
            selected_model_summary_panel = mo.callout(
                mo.md("The selected model is not available in the current leaderboard."),
                kind="warn",
            )
        else:
            selected_rank = int(selected_model_record["rank"])
            selected_delta = float(selected_model_record["delta_vs_best"])
            fit_seconds = float(selected_model_record["fit_seconds"])
            if selected_rank == 1:
                summary_kind = "success"
                summary_text = (
                    f"**Selected model:** `{benchmark_model_selector.value}`\n\n"
                    "This is the current score winner and the default choice to export."
                )
            else:
                summary_kind = "warn"
                summary_text = (
                    f"**Selected model:** `{benchmark_model_selector.value}`\n\n"
                    f"Rank `{selected_rank}` with mean RMSLE `+{selected_delta:.4f}` versus the best model and fit time `{fit_seconds:.2f}` seconds."
                )
                if not bool(selected_model_record["is_pareto"]):
                    summary_text += (
                        "\n\nThis option is strictly slower and worse than at least one alternative."
                    )
                else:
                    summary_text += (
                        "\n\nThis option stays on the Pareto frontier, so the tradeoff is at least defensible."
                    )
            selected_model_summary_panel = mo.callout(
                mo.md(summary_text),
                kind=summary_kind,
            )
    selected_model_summary_panel
    return (selected_model_record,)


@app.cell(hide_code=True)
def fold_stability_view(alt, benchmark, fold_metrics, leaderboard_frame, mo):
    if benchmark is None or leaderboard_frame.empty or fold_metrics.empty:
        fold_stability_panel = mo.callout(
            mo.md("Run a benchmark to compare model stability across validation folds."),
            kind="info",
        )
    else:
        stability_model_order = leaderboard_frame["model_name"].tolist()
        fold_order = sorted(fold_metrics["fold"].astype(str).unique().tolist())

        fold_heatmap = (
            alt.Chart(fold_metrics)
            .mark_rect()
            .encode(
                alt.X("fold:N", title="Validation fold", sort=fold_order),
                alt.Y("model_name:N", title=None, sort=stability_model_order),
                alt.Color("rmsle:Q", title="Fold RMSLE"),
                tooltip=[
                    "model_name:N",
                    "fold:N",
                    alt.Tooltip("rmsle:Q", format=".4f"),
                    alt.Tooltip("mae_usd:Q", format=",.0f"),
                    alt.Tooltip("median_signed_pct_error:Q", format=".1%"),
                    "rows:Q",
                ],
            )
            .properties(height=max(180, 42 * len(stability_model_order)), width=460)
        )
        stability_interval = (
            alt.layer(
                alt.Chart(leaderboard_frame)
                .mark_rule(strokeWidth=4, opacity=0.6)
                .encode(
                    alt.X("mean_rmsle_low:Q", title="Mean RMSLE ± std"),
                    alt.X2("mean_rmsle_high:Q"),
                    alt.Y(
                        "model_name:N",
                        title=None,
                        sort=stability_model_order,
                    ),
                    alt.Color("family:N", title="Family"),
                ),
                alt.Chart(leaderboard_frame)
                .mark_point(filled=True, size=130)
                .encode(
                    alt.X("mean_rmsle:Q", title="Mean RMSLE ± std"),
                    alt.Y(
                        "model_name:N",
                        title=None,
                        sort=stability_model_order,
                    ),
                    alt.Color("family:N", title="Family"),
                    alt.Shape("selection_label:N", title="Selection status"),
                    tooltip=[
                        "model_name:N",
                        "selection_label:N",
                        alt.Tooltip("mean_rmsle:Q", format=".4f"),
                        alt.Tooltip("std_rmsle:Q", format=".4f"),
                    ],
                ),
            )
            .resolve_scale(color="shared")
            .properties(height=max(180, 42 * len(stability_model_order)), width=360)
        )
        fold_stability_panel = mo.vstack(
            [
                mo.md("## Fold stability"),
                mo.md(
                    "These views answer whether tiny leaderboard differences survive fold-level volatility."
                ),
                mo.hstack([fold_heatmap, stability_interval], justify="start"),
            ]
        )
    fold_stability_panel
    return


@app.cell(hide_code=True)
def diagnostic_controls(mo):
    subgroup_metric = mo.ui.radio(
        options={
            "P90 absolute percentage error": "p90_abs_pct_error",
            "Mean absolute residual (USD/m²)": "mean_abs_resid",
        },
        value="P90 absolute percentage error",
        inline=False,
        label="Heatmap metric",
    )
    residual_rank_metric = mo.ui.radio(
        options={
            "Absolute residual (USD/m²)": "abs_residual_usd",
            "Absolute percentage error": "abs_pct_error",
        },
        value="Absolute residual (USD/m²)",
        inline=False,
        label="Residual ranking",
    )
    residual_axis_scale = mo.ui.radio(
        options={
            "Linear axes": "linear",
            "Log axes": "log",
        },
        value="Linear axes",
        inline=True,
        label="Scatter scale",
    )
    residual_color = mo.ui.dropdown(
        options={
            "Country": "country",
            "Year": "year",
            "Fold": "fold",
            "Residual sign": "residual_direction",
        },
        value="Country",
        label="Residual color",
    )
    diagnostic_controls_panel = mo.vstack(
        [
            mo.md("### Diagnostic controls"),
            mo.hstack([subgroup_metric, residual_rank_metric], justify="start"),
            mo.hstack([residual_axis_scale, residual_color], justify="start"),
        ]
    )
    diagnostic_controls_panel
    return (
        residual_axis_scale,
        residual_color,
        residual_rank_metric,
        subgroup_metric,
    )


@app.cell(hide_code=True)
def subgroup_error_map(
    alt,
    benchmark_model_selector,
    mo,
    subgroup_metric,
    subgroup_metrics,
):
    if benchmark_model_selector is None or subgroup_metrics.empty:
        subgroup_error_panel = mo.callout(
            mo.md("Run a benchmark and choose a model to inspect country-year behavior."),
            kind="info",
        )
    else:
        metric_field = subgroup_metric.value
        metric_title = (
            "P90 absolute percentage error"
            if metric_field == "p90_abs_pct_error"
            else "Mean absolute residual (USD/m²)"
        )
        subgroup_frame = subgroup_metrics[
            subgroup_metrics["model_name"] == benchmark_model_selector.value
        ].copy()
        subgroup_frame["metric_value"] = subgroup_frame[metric_field]
        subgroup_frame["metric_label"] = subgroup_frame["metric_value"].map(
            lambda value: (
                f"{value:.0%}"
                if metric_field == "p90_abs_pct_error"
                else f"${value:,.0f}"
            )
        )
        hardest_subgroups = subgroup_frame.sort_values(
            "metric_value", ascending=False
        ).head(8)
        heatmap = (
            alt.layer(
                alt.Chart(subgroup_frame)
                .mark_rect()
                .encode(
                    alt.X("year:O", title="Year"),
                    alt.Y("country:N", title=None),
                    alt.Color("metric_value:Q", title=metric_title),
                    tooltip=[
                        "country:N",
                        "year:O",
                        "rows:Q",
                        alt.Tooltip("mean_abs_resid:Q", format=",.0f"),
                        alt.Tooltip("median_signed_pct_error:Q", format=".1%"),
                        alt.Tooltip("p90_abs_pct_error:Q", format=".1%"),
                    ],
                ),
                alt.Chart(subgroup_frame)
                .mark_text(fontSize=12)
                .encode(
                    alt.X("year:O"),
                    alt.Y("country:N"),
                    text="metric_label:N",
                ),
            )
            .properties(width=720, height=140)
        )
        subgroup_error_panel = mo.vstack(
            [
                mo.md("## Subgroup error map"),
                mo.md(
                    "Use percentage error here to see where the model is proportionally wrong rather than construction prices just being expensive (in USD)."
                ),
                heatmap,
                mo.ui.table(hardest_subgroups, label="Hardest country-year slices"),
            ]
        )
    subgroup_error_panel
    return


@app.cell(hide_code=True)
def residual_explorer(
    alt,
    benchmark_model_selector,
    mo,
    oof_long,
    pd,
    residual_axis_scale,
    residual_color,
    residual_rank_metric,
    residual_threshold,
):
    if benchmark_model_selector is None or oof_long.empty:
        residual_explorer_panel = mo.callout(
            mo.md("Run a benchmark and select a model to explore residuals."),
            kind="info",
        )
        residual_frame = pd.DataFrame()
    else:
        residual_frame = oof_long[
            oof_long["model_name"] == benchmark_model_selector.value
        ].copy()
        threshold = residual_threshold.value["amount"]
        residual_frame["large_error"] = residual_frame["abs_residual_usd"] >= threshold
        color_field = residual_color.value
        axis_scale = residual_axis_scale.value
        ranking_field = residual_rank_metric.value
        if color_field in {"country", "fold", "residual_direction"}:
            color_encoding = alt.Color(
                f"{color_field}:N",
                title=color_field.replace("_", " ").title(),
            )
        else:
            color_encoding = alt.Color(
                f"{color_field}:O",
                title=color_field.replace("_", " ").title(),
            )
        residual_max_axis = float(
            max(
                residual_frame["actual_usd"].max(),
                residual_frame["predicted_usd"].max(),
            )
        )
        residual_min_axis = (
            float(
                max(
                    1.0,
                    min(
                        residual_frame["actual_usd"].min(),
                        residual_frame["predicted_usd"].min(),
                    ),
                )
            )
            if axis_scale == "log"
            else 0.0
        )
        residual_identity = pd.DataFrame(
            {"value": [residual_min_axis, residual_max_axis]}
        )

        scatter = (
            alt.layer(
                alt.Chart(residual_identity)
                .mark_line(color="#475569", strokeDash=[6, 4])
                .encode(
                    alt.X(
                        "value:Q",
                        title="Actual cost (USD/m²)",
                        scale=alt.Scale(type=axis_scale),
                    ),
                    alt.Y(
                        "value:Q",
                        title="OOF prediction (USD/m²)",
                        scale=alt.Scale(type=axis_scale),
                    ),
                ),
                alt.Chart(residual_frame)
                .mark_circle(size=70, opacity=0.75)
                .encode(
                    alt.X(
                        "actual_usd:Q",
                        title="Actual cost (USD/m²)",
                        scale=alt.Scale(type=axis_scale),
                    ),
                    alt.Y(
                        "predicted_usd:Q",
                        title="OOF prediction (USD/m²)",
                        scale=alt.Scale(type=axis_scale),
                    ),
                    color_encoding,
                    alt.Shape(
                        "large_error:N",
                        title=f"|Residual| ≥ ${threshold}",
                        scale=alt.Scale(
                            domain=[True, False],
                            range=["diamond", "circle"],
                        ),
                    ),
                    tooltip=[
                        "geolocation_name:N",
                        "country:N",
                        "year:O",
                        "fold:N",
                        "residual_direction:N",
                        alt.Tooltip("actual_usd:Q", format=",.0f"),
                        alt.Tooltip("predicted_usd:Q", format=",.0f"),
                        alt.Tooltip("residual_usd:Q", format=",.0f"),
                        alt.Tooltip("signed_pct_error:Q", format=".1%"),
                    ],
                ),
            )
            .properties(
                width=430,
                height=360,
                title=f"Actual vs OOF prediction: {benchmark_model_selector.value}",
            )
        )

        if ranking_field == "abs_pct_error":
            residual_title = "Worst 25 OOF percentage errors"
            residual_x = alt.X(
                "abs_pct_error:Q",
                title="Absolute percentage error",
                axis=alt.Axis(format=".0%"),
            )
        else:
            residual_title = "Worst 25 OOF residuals"
            residual_x = alt.X(
                "abs_residual_usd:Q",
                title="Absolute residual (USD/m²)",
            )
        residual_bar = (
            alt.Chart(
                residual_frame.sort_values(ranking_field, ascending=False).head(25)
            )
            .mark_bar()
            .encode(
                residual_x,
                alt.Y("geolocation_name:N", title=None, sort="-x"),
                alt.Color("country:N", title="Country"),
                tooltip=[
                    "geolocation_name:N",
                    "country:N",
                    "year:O",
                    alt.Tooltip("abs_residual_usd:Q", format=",.0f"),
                    alt.Tooltip("abs_pct_error:Q", format=".1%"),
                ],
            )
            .properties(width=320, height=360, title=residual_title)
        )

        top_rows = residual_frame.sort_values(ranking_field, ascending=False).head(20)
        residual_explorer_panel = mo.vstack(
            [
                mo.md("## Exploring residuals"),
                mo.md(
                    f"Use the threshold **{residual_threshold}** to highlight large outliers and fill the bellow table. "
                    "Switch to percentage ranking when you want to see where the model is proportionally wrong rather than building prices just being high."
                ),
                mo.hstack([scatter, residual_bar], justify="start"),
                mo.ui.table(top_rows, label="Largest residuals"),
            ]
        )
    residual_explorer_panel
    return


@app.cell(hide_code=True)
def calibration_view(
    alt,
    benchmark_model_selector,
    calibration_metrics,
    mo,
    oof_long,
    pd,
):
    if benchmark_model_selector is None or calibration_metrics.empty or oof_long.empty:
        calibration_panel = mo.callout(
            mo.md("Run a benchmark and choose a model to inspect calibration."),
            kind="info",
        )
    else:
        calibration_model_name = benchmark_model_selector.value
        calibration_frame = calibration_metrics[
            calibration_metrics["model_name"] == calibration_model_name
        ].copy()
        selected_oof = oof_long[
            oof_long["model_name"] == calibration_model_name
        ].copy()
        calibration_max_axis = float(
            max(
                calibration_frame["predicted_bin_mean"].max(),
                calibration_frame["actual_bin_mean"].max(),
            )
        )
        calibration_identity = pd.DataFrame({"value": [0.0, calibration_max_axis]})
        calibration_zero_rule = pd.DataFrame({"value": [0.0]})
        calibration_chart = (
            alt.layer(
                alt.Chart(calibration_identity)
                .mark_line(color="#475569", strokeDash=[6, 4])
                .encode(
                    alt.X("value:Q", title="Mean predicted cost by decile (USD/m²)"),
                    alt.Y("value:Q", title="Mean actual cost by decile (USD/m²)"),
                ),
                alt.Chart(calibration_frame)
                .mark_line(point=True, strokeWidth=3)
                .encode(
                    alt.X(
                        "predicted_bin_mean:Q",
                        title="Mean predicted cost by decile (USD/m²)",
                    ),
                    alt.Y(
                        "actual_bin_mean:Q",
                        title="Mean actual cost by decile (USD/m²)",
                    ),
                    alt.Size("rows:Q", title="Rows"),
                    tooltip=[
                        "predicted_decile_label:N",
                        "rows:Q",
                        alt.Tooltip("predicted_bin_mean:Q", format=",.0f"),
                        alt.Tooltip("actual_bin_mean:Q", format=",.0f"),
                        alt.Tooltip("mean_abs_pct_error:Q", format=".1%"),
                        alt.Tooltip("median_signed_pct_error:Q", format=".1%"),
                    ],
                ),
            )
            .properties(width=420, height=320, title="Calibration by predicted decile")
        )
        residual_histogram = (
            alt.layer(
                alt.Chart(selected_oof)
                .mark_bar(color="#64748B", opacity=0.85)
                .encode(
                    alt.X(
                        "signed_pct_error:Q",
                        bin=alt.Bin(maxbins=30),
                        title="Signed percentage error",
                    ),
                    alt.Y("count():Q", title="Rows"),
                ),
                alt.Chart(calibration_zero_rule)
                .mark_rule(color="#0F172A", strokeDash=[6, 4])
                .encode(x="value:Q"),
            )
            .properties(width=360, height=320, title="Residual bias distribution")
        )
        calibration_panel = mo.vstack(
            [
                mo.md("## Calibration"),
                mo.md(
                    "This view checks whether a low RMSLE model still systematically under- or over-shoots certain cost ranges."
                ),
                mo.hstack([calibration_chart, residual_histogram], justify="start"),
            ]
        )
    calibration_panel
    return


@app.cell(hide_code=True)
def pipeline_explainer_selector(
    available_pipelines,
    default_pipeline_name,
    feature_view,
    mo,
    nam_mode,
    tabpfn_mode,
):
    eligible_pipelines = available_pipelines(
        feature_view.value,
        tabpfn_mode.value,
        nam_mode.value,
    )
    if not eligible_pipelines:
        pipeline_explainer_selector_panel = mo.callout(
            mo.md("No pipelines are available for the current feature-view settings."),
            kind="danger",
        )
        pipeline_explainer_selector = None
    else:
        pipeline_explainer_selector = mo.ui.dropdown(
            options={
                pipeline.spec.name: pipeline.spec.name
                for pipeline in eligible_pipelines
            },
            value=default_pipeline_name(
                feature_view.value,
                tabpfn_mode.value,
                nam_mode.value,
            ),
            label="Please explain:",
        )
        pipeline_explainer_selector_panel = mo.vstack(
            [
                mo.md("### Pipeline walkthrough"),
                pipeline_explainer_selector,
                "This selector displays pipelines usable with the currently selected feature view (in the controls cell). Pick one to get an explanation of how it is wired."
            ]
        )
    pipeline_explainer_selector_panel
    return (pipeline_explainer_selector,)


@app.cell(hide_code=True)
def selected_pipeline_explainer(
    find_pipeline_by_name,
    mo,
    pipeline_explainer_selector,
):
    if pipeline_explainer_selector is None:
        selected_pipeline_explainer = mo.callout(
            mo.md("First select a benchmark group to get an explanation of each pipeline."),
            kind="info",
        )
    else:
        pipeline = find_pipeline_by_name(pipeline_explainer_selector.value)
        selected_pipeline_explainer = mo.md(pipeline.explanation_markdown)
    selected_pipeline_explainer
    return


@app.cell(hide_code=True)
def residual_threshold(mo):
    from wigglystuff import TangleSlider

    residual_threshold = mo.ui.anywidget(
        TangleSlider(
            amount=250,
            min_value=50,
            max_value=1000,
            step=50,
            prefix="|residual| > $",
            suffix="/m²",
            pixels_per_step=3,
        )
    )
    residual_threshold
    return (residual_threshold,)


@app.cell(hide_code=True)
def export_view(
    benchmark,
    benchmark_model_selector,
    bundle,
    export_predictions,
    feature_view,
    fit_export_predictions,
    mo,
    seed,
    selected_model_record,
):
    if benchmark is None or benchmark_model_selector is None:
        export_panel = mo.callout(
            mo.md(
                "Run a benchmark first, then choose a model before exporting predictions."
            ),
            kind="info",
        )
    else:
        export_blocks = []
        if selected_model_record is not None:
            export_rank = int(selected_model_record["rank"])
            export_delta = float(selected_model_record["delta_vs_best"])
            if export_rank == 1 and bool(selected_model_record["is_pareto"]):
                export_blocks.append(
                    mo.callout(
                        mo.md(
                            f"**Export note:** `{benchmark_model_selector.value}` is the current winner. "
                        ),
                        kind="success",
                    )
                )
            else:
                warning_text = (
                    f"**Export warning:** `{benchmark_model_selector.value}` ranks `{export_rank}` and is `+{export_delta:.4f}` RMSLE behind the best model."
                )
                if not bool(selected_model_record["is_pareto"]):
                    warning_text += (
                        "\n\nThis choice is strictly slower and worse than at least one alternative."
                    )
                export_blocks.append(
                    mo.callout(
                        mo.md(warning_text),
                        kind="warn",
                    )
                )

        if not export_predictions.value:
            export_blocks.append(
                    mo.callout(
                        mo.md(
                            "If you're happy with the current selection, press **Fit selected model + export eval predictions** to retrieve a Solafune compatible CSV."
                            "\n\nThe export also writes the last selected model config for `notebooks/catboost_shap_explorer.py`."
                        ),
                        kind="info",
                    )
            )
            export_panel = mo.vstack(export_blocks)
        else:
            export_result = fit_export_predictions(
                bundle=bundle,
                view_name=feature_view.value,
                model_name=benchmark_model_selector.value,
                seed=int(seed.value),
                tuned_params_by_family=benchmark["tuned_params"],
            )
            export_blocks.extend(
                [
                    mo.callout(
                        mo.md(
                            f"**Export complete**\n\n"
                            f"- Eval predictions: `{export_result['eval_path']}`\n"
                            f"- Submission CSV: `{export_result['submission_path']}`\n"
                            f"- Explorer config: `{export_result['config_path']}`"
                        ),
                        kind="success",
                    ),
                    mo.ui.table(
                        export_result["eval_predictions"],
                        label="Eval prediction preview",
                    ),
                    mo.ui.table(
                        export_result["submission"].head(20),
                        label="Submission preview",
                    ),
                ]
            )
            export_panel = mo.vstack(export_blocks)
    export_panel
    return


if __name__ == "__main__":
    app.run()
