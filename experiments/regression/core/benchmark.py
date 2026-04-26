from __future__ import annotations

import importlib
import math
import pkgutil
import time
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from .features import prepare_inputs
from .interfaces import ProgressCallback, ProgressEvent, RegressionPipeline
from .splits import iter_cv_splits


def rmsle(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    y_pred = np.clip(y_pred, 0.0, None)
    return float(np.sqrt(np.mean((np.log1p(y_pred) - np.log1p(y_true)) ** 2)))


def rmsle_from_log(y_true_log, y_pred_log):
    return rmsle(np.expm1(y_true_log), np.expm1(y_pred_log))


def discover_pipelines() -> list[RegressionPipeline]:
    package = importlib.import_module("experiments.regression.pipelines")
    pipelines: list[RegressionPipeline] = []
    module_infos = sorted(pkgutil.iter_modules(package.__path__), key=lambda item: item.name)
    for module_info in module_infos:
        if module_info.name.startswith("_"):
            continue
        module = importlib.import_module(
            f"experiments.regression.pipelines.{module_info.name}"
        )
        pipeline = getattr(module, "PIPELINE", None)
        if pipeline is None:
            continue
        pipelines.append(pipeline)
    return pipelines


def select_pipelines(*, view_name: str, tabpfn_mode: str, nam_mode: str) -> list[RegressionPipeline]:
    selected: list[RegressionPipeline] = []
    for pipeline in discover_pipelines():
        if view_name not in pipeline.spec.supported_views:
            continue
        if pipeline.spec.tabpfn_mode is not None and pipeline.spec.tabpfn_mode != tabpfn_mode:
            continue
        if pipeline.spec.nam_mode is not None and pipeline.spec.nam_mode != nam_mode:
            continue
        selected.append(pipeline)
    return selected


def find_pipeline_by_name(name: str) -> RegressionPipeline:
    for pipeline in discover_pipelines():
        if pipeline.spec.name == name:
            return pipeline
    raise KeyError(f"Unknown pipeline: {name}")


def evaluate_model_spec(
    frame,
    *,
    view_meta,
    cv_mode: str,
    seed: int,
    pipeline: RegressionPipeline,
    default_seed: int,
    output_dir: Path,
    tuned_params: Mapping[str, Any] | None = None,
    progress_hook=None,
):
    start = time.perf_counter()
    fold_scores = []
    oof_log = np.full(len(frame), np.nan)
    fold_labels = np.full(len(frame), "", dtype=object)

    for _, fold_label, train_idx, valid_idx in iter_cv_splits(frame, cv_mode, seed):
        fold_train = frame.iloc[train_idx].reset_index(drop=True)
        fold_valid = frame.iloc[valid_idx].reset_index(drop=True)
        (X_train, X_valid), fit_context = prepare_inputs(
            fold_train,
            fold_valid,
            view_meta=view_meta,
            prepare_mode=pipeline.spec.prepare_mode,
            seed=seed,
            default_seed=default_seed,
            output_dir=output_dir,
            pca_components=pipeline.spec.pca_components,
        )
        y_train = fold_train["log_target"].to_numpy()
        y_valid = fold_valid["log_target"].to_numpy()
        estimator = pipeline.build_estimator(seed=seed, tuned_params=tuned_params)
        pipeline.fit(
            estimator,
            X_train,
            y_train,
            fit_context=fit_context,
            X_valid=X_valid,
            y_valid=y_valid,
        )
        predictions = pipeline.predict(estimator, X_valid)
        oof_log[valid_idx] = np.asarray(predictions, dtype=float).ravel()
        fold_labels[valid_idx] = fold_label
        fold_scores.append(rmsle_from_log(y_valid, predictions))
        if progress_hook is not None:
            progress_hook(fold_label)

    fit_seconds = time.perf_counter() - start
    actual = frame["construction_cost_per_m2_usd"].to_numpy()
    predicted = np.clip(np.expm1(oof_log), 0, None)
    residual = predicted - actual
    residual_abs = np.abs(residual)
    oof_frame = pd.DataFrame(
        {
            "row_id": np.arange(len(frame)),
            "fold": fold_labels,
            "actual_usd": actual,
            "predicted_usd": predicted,
            "actual_log": frame["log_target"].to_numpy(),
            "predicted_log": oof_log,
            "residual_usd": residual,
            "abs_residual_usd": residual_abs,
            "country": frame["country"].to_numpy(),
            "year": frame["year"].to_numpy(),
            "geolocation_name": frame["geolocation_name"].to_numpy(),
            "location_id": frame["location_id"].to_numpy(),
            "timestamp": frame["timestamp"].to_numpy(),
        }
    )
    result_row = {
        "model_name": pipeline.spec.name,
        "family": pipeline.spec.family,
        "mean_rmsle": float(np.mean(fold_scores)),
        "std_rmsle": float(np.std(fold_scores)),
        "fit_seconds": float(fit_seconds),
        "status": "ok",
        "notes": "",
        "pca_components": pipeline.spec.pca_components,
    }
    return result_row, oof_frame


def _suggest_catboost_params(trial):
    return {
        "depth": trial.suggest_int("depth", 4, 8),
        "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.2, log=True),
        "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 20.0),
        "iterations": trial.suggest_int("iterations", 400, 2000, step=200),
    }


def suggest_rf_params(trial):
    return {
        "n_estimators": trial.suggest_int("n_estimators", 300, 1200, step=100),
        "criterion": trial.suggest_categorical(
            "criterion", ["squared_error", "absolute_error"]
        ),
        "max_depth": trial.suggest_int("max_depth", 6, 24),
        "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
        "max_features": trial.suggest_float("max_features", 0.2, 0.9),
        "bootstrap": trial.suggest_categorical("bootstrap", [True]),
        "max_samples": trial.suggest_float("max_samples", 0.5, 1.0),
        "ccp_alpha": trial.suggest_float("ccp_alpha", 1e-6, 1e-2, log=True),
    }


def _tune_pipeline_params(
    frame,
    *,
    view_meta,
    cv_mode: str,
    seed: int,
    n_trials: int,
    default_seed: int,
    output_dir: Path,
    pipeline: RegressionPipeline,
    suggest_params,
    progress_hook=None,
):
    import optuna

    split_defs = list(iter_cv_splits(frame, cv_mode, seed))

    def objective(trial):
        params = suggest_params(trial)
        fold_scores = []
        for _, fold_label, train_idx, valid_idx in split_defs:
            fold_train = frame.iloc[train_idx].reset_index(drop=True)
            fold_valid = frame.iloc[valid_idx].reset_index(drop=True)
            (X_train, X_valid), fit_context = prepare_inputs(
                fold_train,
                fold_valid,
                view_meta=view_meta,
                prepare_mode=pipeline.spec.prepare_mode,
                seed=seed,
                default_seed=default_seed,
                output_dir=output_dir,
                pca_components=pipeline.spec.pca_components,
            )
            y_train = fold_train["log_target"].to_numpy()
            y_valid = fold_valid["log_target"].to_numpy()
            estimator = pipeline.build_estimator(seed=seed, tuned_params=params)
            pipeline.fit(
                estimator,
                X_train,
                y_train,
                fit_context=fit_context,
                X_valid=X_valid,
                y_valid=y_valid,
            )
            predictions = pipeline.predict(estimator, X_valid)
            fold_scores.append(rmsle_from_log(y_valid, predictions))
            if progress_hook is not None:
                progress_hook(trial.number + 1, fold_label)
        return float(sum(fold_scores) / len(fold_scores))

    sampler = optuna.samplers.TPESampler(seed=seed)
    study = optuna.create_study(direction="minimize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    return study.best_params, {
        "best_value": float(study.best_value),
        "n_trials": int(len(study.trials)),
    }


def _tune_catboost_params(
    frame,
    *,
    view_meta,
    cv_mode: str,
    seed: int,
    n_trials: int,
    default_seed: int,
    output_dir: Path,
    catboost_pipeline: RegressionPipeline,
    progress_hook=None,
):
    return _tune_pipeline_params(
        frame,
        view_meta=view_meta,
        cv_mode=cv_mode,
        seed=seed,
        n_trials=n_trials,
        default_seed=default_seed,
        output_dir=output_dir,
        pipeline=catboost_pipeline,
        suggest_params=_suggest_catboost_params,
        progress_hook=progress_hook,
    )


def _tune_random_forest_params(
    frame,
    *,
    view_meta,
    cv_mode: str,
    seed: int,
    n_trials: int,
    default_seed: int,
    output_dir: Path,
    random_forest_pipeline: RegressionPipeline,
    progress_hook=None,
):
    return _tune_pipeline_params(
        frame,
        view_meta=view_meta,
        cv_mode=cv_mode,
        seed=seed,
        n_trials=n_trials,
        default_seed=default_seed,
        output_dir=output_dir,
        pipeline=random_forest_pipeline,
        suggest_params=suggest_rf_params,
        progress_hook=progress_hook,
    )


def estimate_total_steps(
    train_frame,
    *,
    view_name: str,
    cv_mode: str,
    seed: int,
    tune_catboost: bool,
    tune_random_forest: bool,
    n_trials: int,
    tabpfn_mode: str,
    nam_mode: str,
) -> int:
    pipelines = select_pipelines(view_name=view_name, tabpfn_mode=tabpfn_mode, nam_mode=nam_mode)
    fold_count = len(list(iter_cv_splits(train_frame, cv_mode, seed)))
    total = len(pipelines) * fold_count
    if tune_catboost and any(pipeline.spec.family == "catboost" for pipeline in pipelines):
        total += max(n_trials, 0) * fold_count
    if tune_random_forest and any(
        pipeline.spec.family == "random_forest" for pipeline in pipelines
    ):
        total += max(n_trials, 0) * fold_count
    return total


def run_regression_benchmark_suite(
    bundle,
    *,
    view_name: str,
    cv_mode: str,
    seed: int,
    tune_catboost: bool,
    tune_random_forest: bool,
    n_trials: int,
    tabpfn_mode: str,
    nam_mode: str,
    default_seed: int,
    output_dir: Path,
    progress_callback: ProgressCallback | None = None,
):
    train_frame = bundle.train.reset_index(drop=True)
    view_meta = bundle.feature_views[view_name]
    pipelines = select_pipelines(view_name=view_name, tabpfn_mode=tabpfn_mode, nam_mode=nam_mode)
    total_steps = max(
        1,
        estimate_total_steps(
            train_frame,
            view_name=view_name,
            cv_mode=cv_mode,
            seed=seed,
            tune_catboost=tune_catboost,
            tune_random_forest=tune_random_forest,
            n_trials=n_trials,
            tabpfn_mode=tabpfn_mode,
            nam_mode=nam_mode,
        ),
    )
    completed = 0

    def emit(phase: str, pipeline_name: str, fold_label: str, trial_index: int | None = None):
        nonlocal completed
        completed += 1
        if progress_callback is None:
            return
        progress_callback(
            ProgressEvent(
                completed=completed,
                total=total_steps,
                phase=phase,
                pipeline_name=pipeline_name,
                fold_label=fold_label,
                trial_index=trial_index,
            )
        )

    tuned_params_by_family: dict[str, Mapping[str, Any]] = {}
    tuning_summary_by_family: dict[str, dict[str, Any]] = {}

    if tune_catboost and any(pipeline.spec.family == "catboost" for pipeline in pipelines):
        catboost_pipeline = next(
            pipeline for pipeline in pipelines if pipeline.spec.family == "catboost"
        )
        try:
            (
                tuned_params_by_family["catboost"],
                tuning_summary_by_family["catboost"],
            ) = _tune_catboost_params(
                train_frame,
                view_meta=view_meta,
                cv_mode=cv_mode,
                seed=seed,
                n_trials=n_trials,
                default_seed=default_seed,
                output_dir=output_dir,
                catboost_pipeline=catboost_pipeline,
                progress_hook=lambda trial_index, fold_label: emit(
                    "tune",
                    catboost_pipeline.spec.name,
                    fold_label,
                    trial_index,
                ),
            )
        except Exception as exc:
            tuning_summary_by_family["catboost"] = {
                "best_value": math.nan,
                "n_trials": 0,
                "error": str(exc),
            }

    if tune_random_forest and any(
        pipeline.spec.family == "random_forest" for pipeline in pipelines
    ):
        random_forest_pipeline = next(
            pipeline for pipeline in pipelines if pipeline.spec.family == "random_forest"
        )
        try:
            (
                tuned_params_by_family["random_forest"],
                tuning_summary_by_family["random_forest"],
            ) = _tune_random_forest_params(
                train_frame,
                view_meta=view_meta,
                cv_mode=cv_mode,
                seed=seed,
                n_trials=n_trials,
                default_seed=default_seed,
                output_dir=output_dir,
                random_forest_pipeline=random_forest_pipeline,
                progress_hook=lambda trial_index, fold_label: emit(
                    "tune",
                    random_forest_pipeline.spec.name,
                    fold_label,
                    trial_index,
                ),
            )
        except Exception as exc:
            tuning_summary_by_family["random_forest"] = {
                "best_value": math.nan,
                "n_trials": 0,
                "error": str(exc),
            }

    rows = []
    oof_by_model = {}
    for pipeline in pipelines:
        try:
            row, oof_frame = evaluate_model_spec(
                train_frame,
                view_meta=view_meta,
                cv_mode=cv_mode,
                seed=seed,
                pipeline=pipeline,
                default_seed=default_seed,
                output_dir=output_dir,
                tuned_params=tuned_params_by_family.get(pipeline.spec.family),
                progress_hook=lambda fold_label, _pipeline=pipeline: emit(
                    "evaluate", _pipeline.spec.name, fold_label
                ),
            )
            rows.append(row)
            oof_by_model[pipeline.spec.name] = oof_frame
        except Exception as exc:
            rows.append(
                {
                    "model_name": pipeline.spec.name,
                    "family": pipeline.spec.family,
                    "mean_rmsle": math.nan,
                    "std_rmsle": math.nan,
                    "fit_seconds": math.nan,
                    "status": "error",
                    "notes": str(exc),
                    "pca_components": pipeline.spec.pca_components,
                }
            )

    results = pd.DataFrame(rows).sort_values(
        by=["status", "mean_rmsle", "fit_seconds"],
        na_position="last",
    ).reset_index(drop=True)
    valid_results = results[results["status"] == "ok"].reset_index(drop=True)
    best_model_name = (
        valid_results["model_name"].iloc[0] if not valid_results.empty else None
    )
    return {
        "results": results,
        "oof_by_model": oof_by_model,
        "best_model_name": best_model_name,
        "tuned_params": tuned_params_by_family,
        "tuning_summary": tuning_summary_by_family,
    }
