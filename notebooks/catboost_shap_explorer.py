# /// script
# [tool.marimo.opengraph]
# title = "CatBoost SHAP Explorer"
# description = "Inspect CatBoost feature attributions using benchmark-selected settings."
# ///

import marimo

__generated_with = "0.23.3"
app = marimo.App(width="full", auto_download=["html"])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # CatBoost SHAP Explorer

    Inspect CatBoost feature attributions on the training split.

    This notebook is separate from `notebooks/regression_benchmarks.py`, but
    prefill its parameters from the latest exported benchmark selection.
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
        DEFAULT_VIEW_ORDER,
        compute_catboost_shap_values,
        fit_model_for_application,
        find_pipeline_by_name,
        load_workspace_bundle as _load_workspace_bundle,
        select_pipelines,
    )

    BASE_TABLE_PATH = Path("inferred/base_table.parquet")
    SATELLITE_FEATURES_PATH = Path("inferred/satellite_features.parquet")
    CLAY_EMBEDDINGS_PATH = Path("inferred/sentinel2_embeddings.parquet")
    SATMAE_EMBEDDINGS_PATH = Path("inferred/satmae_embeddings.parquet")
    IMPLISAT_FEATURES_PATH = Path("inferred/implisat_features.parquet")
    OUTPUT_DIR = Path("inferred")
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

    def load_export_config(path=EXPORT_CONFIG_PATH):
        if not path.exists():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def catboost_model_names_for_view(view_name):
        return [
            pipeline.spec.name
            for pipeline in select_pipelines(view_name=view_name, tabpfn_mode="none", nam_mode="none")
            if pipeline.spec.family == "catboost"
        ]

    def catboost_view_names(bundle):
        ordered = []
        for view_name in DEFAULT_VIEW_ORDER:
            if view_name in bundle.feature_views and catboost_model_names_for_view(view_name):
                ordered.append(view_name)
        return ordered

    def resolve_default_state(bundle, export_config, *, default_seed=DEFAULT_SEED):
        supported_views = catboost_view_names(bundle)
        if not supported_views:
            return {
                "feature_view": None,
                "model_name": None,
                "seed": default_seed,
                "supported_views": [],
                "tuned_params_by_family": {},
            }

        default_view = supported_views[0]
        default_model = catboost_model_names_for_view(default_view)[0]
        tuned_params_by_family = {}
        default_seed_value = default_seed

        if isinstance(export_config, dict):
            exported_tuned = export_config.get("tuned_params_by_family")
            if isinstance(exported_tuned, dict):
                tuned_params_by_family = exported_tuned

            exported_view = export_config.get("feature_view")
            exported_model = export_config.get("model_name")
            if (
                export_config.get("model_family") == "catboost"
                and exported_view in supported_views
                and exported_model in catboost_model_names_for_view(exported_view)
            ):
                default_view = exported_view
                default_model = exported_model
                default_seed_value = int(export_config.get("seed", default_seed))

        return {
            "feature_view": default_view,
            "model_name": default_model,
            "seed": default_seed_value,
            "supported_views": supported_views,
            "tuned_params_by_family": tuned_params_by_family,
        }

    def feature_view_dropdown_config(bundle, default_state):
        options = {
            bundle.feature_views[name]["label"]: name
            for name in default_state["supported_views"]
        }
        default_view_name = default_state["feature_view"]
        default_label = None
        if default_view_name in bundle.feature_views:
            candidate_label = bundle.feature_views[default_view_name]["label"]
            if candidate_label in options:
                default_label = candidate_label
        if default_label is None and options:
            default_label = next(iter(options.keys()))
        return options, default_label

    def build_shap_artifacts(
        train_frame,
        apply_frame,
        *,
        view_meta,
        model_name,
        seed,
        tuned_params_by_family=None,
    ):
        pipeline = find_pipeline_by_name(model_name)
        if pipeline.spec.family != "catboost":
            raise ValueError(f"`{model_name}` is not a CatBoost pipeline")

        family_tuned_params = None
        if isinstance(tuned_params_by_family, dict):
            family_tuned_params = tuned_params_by_family.get(pipeline.spec.family)

        fit_result = fit_model_for_application(
            train_frame,
            apply_frame,
            view_meta=view_meta,
            pipeline=pipeline,
            seed=seed,
            default_seed=DEFAULT_SEED,
            output_dir=OUTPUT_DIR,
            tuned_params=family_tuned_params,
        )
        shap_frame, base_value = compute_catboost_shap_values(
            fit_result["estimator"],
            fit_result["X_apply"],
            cat_features=fit_result["fit_context"].get("cat_features", []),
        )
        predicted_log = fit_result["predicted_log"]
        shap_sum = shap_frame.sum(axis=1).to_numpy()
        predicted_usd = np.clip(np.expm1(predicted_log), 0.0, None)

        explained_frame = apply_frame[
            [
                "country",
                "year",
                "geolocation_name",
                "construction_cost_per_m2_usd",
            ]
        ].reset_index(drop=True)
        explained_frame["row_id"] = np.arange(len(explained_frame))
        explained_frame["predicted_log"] = predicted_log
        explained_frame["predicted_usd"] = predicted_usd
        explained_frame["base_value"] = base_value
        explained_frame["shap_sum"] = shap_sum
        explained_frame["reconstructed_log"] = base_value + shap_sum

        importance_frame = pd.DataFrame(
            {
                "feature": shap_frame.columns,
                "mean_abs_shap": np.abs(shap_frame).mean(axis=0).to_numpy(),
                "mean_shap": shap_frame.mean(axis=0).to_numpy(),
            }
        ).sort_values("mean_abs_shap", ascending=False, kind="stable").reset_index(
            drop=True
        )

        return {
            "base_value": base_value,
            "explained_frame": explained_frame,
            "fit_context": fit_result["fit_context"],
            "importance_frame": importance_frame,
            "pipeline": pipeline,
            "shap_frame": shap_frame,
            "X_apply": fit_result["X_apply"].reset_index(drop=True),
        }

    _ = alt.data_transformers.enable("vegafusion")
    return (
        DEFAULT_SEED,
        EXPORT_CONFIG_PATH,
        alt,
        build_shap_artifacts,
        catboost_model_names_for_view,
        feature_view_dropdown_config,
        load_export_config,
        load_workspace_bundle,
        mo,
        pd,
        resolve_default_state,
    )


@app.cell(hide_code=True)
def bundle_state(
    DEFAULT_SEED,
    load_export_config,
    load_workspace_bundle,
    resolve_default_state,
):
    bundle = load_workspace_bundle()
    export_config = load_export_config()
    default_state = resolve_default_state(
        bundle,
        export_config,
        default_seed=DEFAULT_SEED,
    )
    return bundle, default_state, export_config


@app.cell(hide_code=True)
def export_status(EXPORT_CONFIG_PATH, export_config, mo):
    if export_config is None:
        export_status_panel = mo.callout(
            mo.md(
                "No benchmark export config was found. Controls are using notebook defaults."
            ),
            kind="info",
        )
    elif export_config.get("model_family") == "catboost":
        export_status_panel = mo.callout(
            mo.md(
                f"Loaded defaults from `{EXPORT_CONFIG_PATH}`.\n\n"
                f"- Feature view: `{export_config.get('feature_view', 'unknown')}`\n"
                f"- Model: `{export_config.get('model_name', 'unknown')}`\n"
                f"- Seed: `{export_config.get('seed', 'unknown')}`"
            ),
            kind="success",
        )
    else:
        export_status_panel = mo.callout(
            mo.md(
                f"`{EXPORT_CONFIG_PATH}` exists, but the last exported model family was "
                f"`{export_config.get('model_family', 'unknown')}` rather than `catboost`.\n\n"
                "Controls are falling back to the default CatBoost explorer state."
            ),
            kind="warn",
        )
    export_status_panel
    return


@app.cell(hide_code=True)
def model_selector(
    catboost_model_names_for_view,
    default_state,
    feature_view,
    mo,
):
    model_names = catboost_model_names_for_view(feature_view.value)
    selected_default = default_state["model_name"]
    if selected_default not in model_names:
        selected_default = model_names[0] if model_names else None

    if not model_names:
        model_selector_panel = mo.callout(
            mo.md("No CatBoost pipelines are available for the current feature view."),
            kind="warn",
        )
        model_name = None
    else:
        model_name = mo.ui.dropdown(
            options=model_names,
            value=selected_default,
            label="CatBoost model",
        )
        model_selector_panel = model_name
    model_selector_panel
    return (model_name,)


@app.cell(hide_code=True)
def controls(bundle, default_state, feature_view_dropdown_config, mo):
    feature_options, feature_default_label = feature_view_dropdown_config(
        bundle,
        default_state,
    )
    feature_view = mo.ui.dropdown(
        options=feature_options,
        value=feature_default_label,
        label="Feature view",
    )
    seed = mo.ui.number(
        start=0,
        stop=10_000,
        step=1,
        value=default_state["seed"],
        label="Random seed",
    )
    top_n = mo.ui.slider(
        start=5,
        stop=25,
        step=1,
        value=12,
        show_value=True,
        label="Top features",
    )
    mo.hstack([feature_view, seed, top_n], justify="start")
    return feature_view, seed, top_n


@app.cell(hide_code=True)
def shap_data(
    build_shap_artifacts,
    bundle,
    default_state,
    feature_view,
    mo,
    model_name,
    seed,
):
    if model_name is None:
        shap_artifacts = None
        shap_status_panel = mo.callout(
            mo.md("Select a CatBoost model to compute SHAP values."),
            kind="info",
        )
    else:
        try:
            shap_artifacts = build_shap_artifacts(
                bundle.train.reset_index(drop=True),
                bundle.train.reset_index(drop=True),
                view_meta=bundle.feature_views[feature_view.value],
                model_name=model_name.value,
                seed=int(seed.value),
                tuned_params_by_family=default_state["tuned_params_by_family"],
            )
            shap_status_panel = mo.callout(
                mo.md(
                    f"Explaining `{model_name.value}` on `{feature_view.value}` "
                    f"using `{len(shap_artifacts['explained_frame']):,}` train rows."
                ),
                kind="success",
            )
        except Exception as exc:
            shap_artifacts = None
            shap_status_panel = mo.callout(
                mo.md(f"Could not compute SHAP values: `{exc}`"),
                kind="danger",
            )
    shap_status_panel
    return (shap_artifacts,)


@app.cell(hide_code=True)
def overview(mo, shap_artifacts):
    if shap_artifacts is None:
        overview_panel = mo.callout(
            mo.md("SHAP artifacts will appear here after a successful fit."),
            kind="info",
        )
    else:
        explained_frame = shap_artifacts["explained_frame"]
        importance_frame = shap_artifacts["importance_frame"]
        max_reconstruction_error = float(
            (
                explained_frame["reconstructed_log"] - explained_frame["predicted_log"]
            ).abs().max()
        )
        overview_panel = mo.callout(
            mo.md(
                f"**Model:** `{shap_artifacts['pipeline'].spec.name}`  \n"
                f"**Explained rows:** `{len(explained_frame):,}`  \n"
                f"**Features:** `{len(importance_frame):,}`  \n"
                f"**Max reconstruction error:** `{max_reconstruction_error:.6f}` log-units"
            ),
            kind="info",
        )
    overview_panel
    return


@app.cell(hide_code=True)
def importance_view(alt, mo, shap_artifacts, top_n):
    if shap_artifacts is None:
        importance_panel = mo.callout(
            mo.md("Fit a CatBoost model to view global SHAP importance."),
            kind="info",
        )
    else:
        top_features = (
            shap_artifacts["importance_frame"]
            .head(int(top_n.value))
            .copy()
            .sort_values("mean_abs_shap", ascending=True)
        )
        importance_chart = (
            alt.Chart(top_features)
            .mark_bar(color="#1d4ed8")
            .encode(
                alt.X("mean_abs_shap:Q", title="Mean |SHAP| contribution (log-target)"),
                alt.Y("feature:N", title=None, sort=None),
                tooltip=[
                    "feature:N",
                    alt.Tooltip("mean_abs_shap:Q", format=".4f"),
                    alt.Tooltip("mean_shap:Q", format=".4f"),
                ],
            )
            .properties(
                width=640,
                height=max(220, 22 * len(top_features)),
                title="Global CatBoost feature importance",
            )
        )
        importance_panel = mo.vstack(
            [
                mo.md("## Global importance"),
                mo.md(
                    "The bars rank features by average absolute contribution in the model's log-target space."
                ),
                importance_chart,
                mo.ui.table(
                    shap_artifacts["importance_frame"].head(int(top_n.value)),
                    label="Top SHAP features",
                ),
            ]
        )
    importance_panel
    return


@app.cell(hide_code=True)
def feature_selector(mo, shap_artifacts):
    if shap_artifacts is None:
        selected_feature = None
        feature_selector_panel = mo.callout(
            mo.md("A feature selector will appear after SHAP values are available."),
            kind="info",
        )
    else:
        features = shap_artifacts["importance_frame"]["feature"].tolist()
        selected_feature = mo.ui.dropdown(
            options=features,
            value=features[0],
            label="Dependence feature",
        )
        feature_selector_panel = selected_feature
    feature_selector_panel
    return (selected_feature,)


@app.cell(hide_code=True)
def dependence_view(alt, mo, pd, selected_feature, shap_artifacts):
    if selected_feature is None or shap_artifacts is None:
        dependence_panel = mo.callout(
            mo.md("Select a feature to inspect row-level SHAP contributions."),
            kind="info",
        )
    else:
        feature_name = selected_feature.value
        dependence_frame = shap_artifacts["explained_frame"][
            [
                "country",
                "year",
                "geolocation_name",
                "construction_cost_per_m2_usd",
                "predicted_usd",
            ]
        ].copy()
        dependence_frame["feature_value"] = (
            shap_artifacts["X_apply"][feature_name].reset_index(drop=True)
        )
        dependence_frame["shap_value"] = (
            shap_artifacts["shap_frame"][feature_name].reset_index(drop=True)
        )

        if pd.api.types.is_numeric_dtype(dependence_frame["feature_value"]):
            x_encoding = alt.X("feature_value:Q", title=feature_name)
        else:
            x_encoding = alt.X("feature_value:N", title=feature_name, sort="-y")

        dependence_chart = (
            alt.Chart(dependence_frame)
            .mark_circle(size=72, opacity=0.72)
            .encode(
                x_encoding,
                alt.Y("shap_value:Q", title="SHAP contribution (log-target)"),
                alt.Color("country:N", title="Country"),
                tooltip=[
                    "geolocation_name:N",
                    "country:N",
                    "year:O",
                    alt.Tooltip("feature_value:N", title=feature_name),
                    alt.Tooltip("shap_value:Q", format=".4f"),
                    alt.Tooltip("construction_cost_per_m2_usd:Q", format=",.0f"),
                    alt.Tooltip("predicted_usd:Q", format=",.0f"),
                ],
            )
            .properties(
                width=760,
                height=360,
                title=f"Dependence plot: {feature_name}",
            )
        )

        top_rows = dependence_frame.iloc[
            dependence_frame["shap_value"].abs().sort_values(ascending=False).head(20).index
        ].reset_index(drop=True)
        dependence_panel = mo.vstack(
            [
                mo.md("## Dependence view"),
                mo.md(
                    "The y-axis shows how much the selected feature pushes each prediction up or down in log-space."
                ),
                dependence_chart,
                mo.ui.table(top_rows, label="Largest row-level feature effects"),
            ]
        )
    dependence_panel
    return


if __name__ == "__main__":
    app.run()
