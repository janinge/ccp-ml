# /// script
# [tool.marimo.opengraph]
# title = "Benchmark Log Explorer"
# description = "Explore benchmark logs, leaderboard summaries, and validation-mode diagnostics."
# ///

import marimo

__generated_with = "0.23.3"
app = marimo.App(width="full")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Log Explorer

    Explore benchmark logs written as `inferred/benchmark_log_*.parquet` files.

    The raw log tables are visible verbatim, so Marimo's built-in tools can be used for visualization and exports (e.g. to CSV). For other views and visualization, only the `(feature_view, model_name)` tuple with the best RMSLE are considered.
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

    LOG_DIR = Path("inferred")
    LOG_PATTERN = "benchmark_log_*.parquet"
    ALL_MACHINES = "__all_machines__"
    ALL_VALIDATIONS = "__all_validations__"
    PRIMARY_VALIDATION = "research_country_year"

    FEATURE_LABELS = {
        "tabular_core": "Tabular Baseline",
        "tabular_sat": "Tabular + Engineered Satellite",
        "tabular_core_plus_viirs_s2_products": "Tabular + VIIRS + S2 Products",
        "tabular_core_plus_implisat": "Tabular + ImpliSat PSNR",
        "clay_pca": "CLAY Embeddings",
        "satmae_pca": "SatMAE Embeddings",
        "tabular_core_plus_clay_cluster": "Tabular + CLAY EVoC Cluster",
        "tabular_core_plus_satmae_cluster": "Tabular + SatMAE EVoC Cluster",
    }

    FEATURE_KIND_ORDER = ["tabular", "cluster", "embedding"]
    CV_MODE_LABELS = {
        "research_country_year": "Country-year holdout",
        "group_location": "GroupKFold by location",
        "kfold": "KFold",
    }
    CV_MODE_ORDER = [PRIMARY_VALIDATION, "group_location", "kfold"]

    def extract_machine(path: Path) -> str:
        name = path.name
        if name.startswith("benchmark_log_") and name.endswith(".parquet"):
            return name[len("benchmark_log_") : -len(".parquet")]
        return path.stem

    def feature_label(feature_view: str) -> str:
        return FEATURE_LABELS.get(feature_view, feature_view.replace("_", " ").title())

    def cv_mode_label(cv_mode: object) -> str:
        if pd.isna(cv_mode):
            return "Unknown validation"
        cv_mode_text = str(cv_mode)
        return CV_MODE_LABELS.get(cv_mode_text, cv_mode_text.replace("_", " ").title())

    def ordered_cv_modes(values: object) -> list[str]:
        unique = [value for value in pd.Series(values).dropna().astype(str).unique().tolist() if value]
        known = [mode for mode in CV_MODE_ORDER if mode in unique]
        other = sorted(mode for mode in unique if mode not in known)
        return known + other

    def infer_feature_kind(feature_view: str) -> str:
        if feature_view.endswith("_pca"):
            return "embedding"
        if "_cluster" in feature_view:
            return "cluster"
        return "tabular"

    def _timestamp_text(value: object) -> str:
        if pd.isna(value):
            return ""
        return pd.to_datetime(value, unit="s", utc=True).strftime("%Y-%m-%d %H:%M:%SZ")

    def load_benchmark_logs(log_dir: Path = LOG_DIR):
        paths = sorted(log_dir.glob(LOG_PATTERN))
        inventory_rows = []
        frames = []
        errors = []

        for path in paths:
            machine = extract_machine(path)
            try:
                frame = pd.read_parquet(path).copy()
            except Exception as exc:
                errors.append({"machine": machine, "path": str(path), "error": str(exc)})
                continue

            row_count = int(len(frame))
            timestamps = frame["timestamp"].dropna() if "timestamp" in frame.columns else pd.Series(dtype=float)
            earliest = int(timestamps.min()) if not timestamps.empty else np.nan
            latest = int(timestamps.max()) if not timestamps.empty else np.nan
            feature_views = int(frame["feature_view"].nunique()) if "feature_view" in frame.columns else 0
            model_names = int(frame["model_name"].nunique()) if "model_name" in frame.columns else 0
            status_counts = (
                frame["status"].fillna("missing").value_counts().sort_index().to_dict()
                if "status" in frame.columns
                else {}
            )

            inventory_rows.append(
                {
                    "machine": machine,
                    "path": str(path),
                    "rows": row_count,
                    "feature_views": feature_views,
                    "models": model_names,
                    "earliest_run": _timestamp_text(earliest),
                    "latest_run": _timestamp_text(latest),
                    "status_counts": json.dumps(status_counts, sort_keys=True),
                }
            )

            enriched = frame.copy()
            enriched.insert(0, "machine", machine)
            enriched.insert(1, "log_path", str(path))
            frames.append(enriched)

        if inventory_rows:
            inventory = (
                pd.DataFrame(inventory_rows)
                .sort_values(["latest_run", "machine"], ascending=[False, True])
                .reset_index(drop=True)
            )
        else:
            inventory = pd.DataFrame(
                columns=[
                    "machine",
                    "path",
                    "rows",
                    "feature_views",
                    "models",
                    "earliest_run",
                    "latest_run",
                    "status_counts",
                ]
            )
        non_empty = [f.dropna(axis=1, how="all") for f in frames if not f.empty]
        logs = pd.concat(non_empty, ignore_index=True) if non_empty else pd.DataFrame()
        if not logs.empty and "timestamp" in logs.columns:
            logs["run_datetime"] = pd.to_datetime(logs["timestamp"], unit="s", utc=True)
        return inventory, logs, pd.DataFrame(errors)

    def choose_best_rows(
        frame: pd.DataFrame,
        subset_cols: tuple[str, ...] = ("feature_view", "model_name"),
    ) -> pd.DataFrame:
        if frame.empty:
            return frame.copy()

        dedupe_cols = [column for column in subset_cols if column in frame.columns]
        if not dedupe_cols:
            return frame.copy()
        metric_group_cols = [column for column in dedupe_cols if column != "model_name"]
        ordered = (
            frame.copy()
            .sort_values(
                ["feature_view", "model_name", "mean_rmsle", "std_rmsle", "fit_seconds", "timestamp"],
                ascending=[True, True, True, True, True, False],
                na_position="last",
            )
            .drop_duplicates(subset=dedupe_cols, keep="first")
            .reset_index(drop=True)
        )
        ordered["feature_label"] = ordered["feature_view"].map(feature_label)
        ordered["feature_kind"] = ordered["feature_view"].map(infer_feature_kind)
        if "cv_mode" in ordered.columns:
            ordered["cv_mode_label"] = ordered["cv_mode"].map(cv_mode_label)
        if metric_group_cols:
            ordered["delta_vs_best_in_view"] = (
                ordered["mean_rmsle"] - ordered.groupby(metric_group_cols)["mean_rmsle"].transform("min")
            )
            ordered["within_view_rank"] = (
                ordered.groupby(metric_group_cols)["mean_rmsle"].rank(method="dense", ascending=True).astype(int)
            )
        else:
            ordered["delta_vs_best_in_view"] = ordered["mean_rmsle"] - ordered["mean_rmsle"].min()
            ordered["within_view_rank"] = ordered["mean_rmsle"].rank(method="dense", ascending=True).astype(int)
        ordered["fit_seconds"] = ordered["fit_seconds"].astype(float)
        ordered["log10_fit_seconds"] = np.log10(ordered["fit_seconds"].fillna(1e-3).clip(lower=1e-3))
        ordered["run_datetime_text"] = ordered["timestamp"].map(_timestamp_text)
        return ordered.dropna(subset=["mean_rmsle"]).reset_index(drop=True)

    def summarize_scope(raw_frame: pd.DataFrame, best_frame: pd.DataFrame) -> dict[str, object]:
        if raw_frame.empty:
            return {}

        summary: dict[str, object] = {
            "raw_rows": int(len(raw_frame)),
            "deduped_rows": int(len(best_frame)),
            "machines": int(raw_frame["machine"].nunique()) if "machine" in raw_frame.columns else 0,
            "best_model": None,
            "best_feature_view": None,
            "best_rmsle": None,
            "slowest_model": None,
            "slowest_feature_view": None,
            "slowest_fit_seconds": None,
            "best_view_label": None,
            "best_view_rmsle": None,
        }

        ok_frame = raw_frame[raw_frame["status"].fillna("") == "ok"].copy()
        if ok_frame.empty:
            return summary

        best_run = ok_frame.sort_values(
            ["mean_rmsle", "std_rmsle", "fit_seconds"], ascending=[True, True, True]
        ).iloc[0]
        slowest_run = ok_frame.sort_values("fit_seconds", ascending=False).iloc[0]
        best_view = (
            best_frame.groupby(["feature_view", "feature_label"], as_index=False)["mean_rmsle"]
            .min()
            .sort_values("mean_rmsle")
            .iloc[0]
        )

        summary.update(
            {
                "best_model": best_run["model_name"],
                "best_feature_view": feature_label(best_run["feature_view"]),
                "best_rmsle": float(best_run["mean_rmsle"]),
                "slowest_model": slowest_run["model_name"],
                "slowest_feature_view": feature_label(slowest_run["feature_view"]),
                "slowest_fit_seconds": float(slowest_run["fit_seconds"]),
                "best_view_label": best_view["feature_label"],
                "best_view_rmsle": float(best_view["mean_rmsle"]),
            }
        )
        return summary

    def summarize_validation_modes(raw_frame: pd.DataFrame, best_frame: pd.DataFrame) -> pd.DataFrame:
        if raw_frame.empty or "cv_mode" not in raw_frame.columns:
            return pd.DataFrame()

        raw_summary = (
            raw_frame.groupby("cv_mode", as_index=False)
            .agg(
                raw_rows=("model_name", "size"),
                feature_views=("feature_view", "nunique"),
                models=("model_name", "nunique"),
            )
        )
        best_summary = (
            best_frame.groupby("cv_mode", as_index=False)
            .agg(
                deduped_rows=("model_name", "size"),
                best_rmsle=("mean_rmsle", "min"),
            )
        )
        summary = raw_summary.merge(best_summary, on="cv_mode", how="left")
        summary["cv_mode_label"] = summary["cv_mode"].map(cv_mode_label)
        summary["deduped_rows"] = summary["deduped_rows"].fillna(0).astype(int)
        mode_order = ordered_cv_modes(summary["cv_mode"])
        summary["cv_mode"] = pd.Categorical(summary["cv_mode"], categories=mode_order, ordered=True)
        return summary.sort_values("cv_mode").reset_index(drop=True)

    def build_validation_overlap(
        best_frame: pd.DataFrame,
        baseline_mode: str = PRIMARY_VALIDATION,
    ) -> pd.DataFrame:
        if best_frame.empty or "cv_mode" not in best_frame.columns:
            return pd.DataFrame()

        baseline = best_frame[best_frame["cv_mode"] == baseline_mode].copy()
        if baseline.empty:
            return pd.DataFrame()

        baseline = baseline.loc[
            :,
            [
                "feature_view",
                "feature_label",
                "model_name",
                "mean_rmsle",
                "std_rmsle",
                "fit_seconds",
            ],
        ].rename(
            columns={
                "mean_rmsle": "baseline_rmsle",
                "std_rmsle": "baseline_std_rmsle",
                "fit_seconds": "baseline_fit_seconds",
            }
        )
        comparison = best_frame[best_frame["cv_mode"] != baseline_mode].copy()
        if comparison.empty:
            return pd.DataFrame()

        overlap = comparison.merge(
            baseline,
            on=["feature_view", "feature_label", "model_name"],
            how="inner",
        )
        if overlap.empty:
            return overlap

        overlap["delta_vs_primary"] = overlap["mean_rmsle"] - overlap["baseline_rmsle"]
        overlap["direction"] = np.where(
            overlap["delta_vs_primary"] <= 0,
            "Better than country-year holdout",
            "Worse than country-year holdout",
        )
        overlap["feature_model"] = overlap["feature_label"] + " / " + overlap["model_name"]
        overlap["cv_mode_label"] = overlap["cv_mode"].map(cv_mode_label)
        mode_order = ordered_cv_modes(overlap["cv_mode"])
        overlap["cv_mode"] = pd.Categorical(overlap["cv_mode"], categories=mode_order, ordered=True)
        return overlap.sort_values(["cv_mode", "delta_vs_primary", "feature_label", "model_name"]).reset_index(drop=True)

    def build_insight_lines(best_frame: pd.DataFrame) -> list[str]:
        if best_frame.empty:
            return ["No successful rows are available for derived comparisons."]

        lines = []

        best_view = (
            best_frame.groupby(["feature_view", "feature_label"], as_index=False)["mean_rmsle"]
            .min()
            .sort_values("mean_rmsle")
            .iloc[0]
        )
        lines.append(
            f"Best current feature view is `{best_view['feature_label']}` with best logged RMSLE `{best_view['mean_rmsle']:.4f}`."
        )

        best_by_kind = (
            best_frame.groupby(["feature_kind", "feature_view", "feature_label"], as_index=False)["mean_rmsle"]
            .min()
            .sort_values(["feature_kind", "mean_rmsle"])
        )
        embedding_best = best_by_kind[best_by_kind["feature_kind"] == "embedding"]
        cluster_best = best_by_kind[best_by_kind["feature_kind"] == "cluster"]
        if not embedding_best.empty and not cluster_best.empty:
            embed_row = embedding_best.iloc[0]
            cluster_row = cluster_best.iloc[0]
            lines.append(
                "Compact cluster summaries beat raw embedding-only views in this log slice: "
                f"`{cluster_row['feature_label']}` reaches `{cluster_row['mean_rmsle']:.4f}` "
                f"versus best raw-embedding view `{embed_row['feature_label']}` at `{embed_row['mean_rmsle']:.4f}`."
            )

        tabpfn = best_frame[best_frame["family"] == "tabpfn"].copy()
        non_tabpfn = best_frame[best_frame["family"] != "tabpfn"].copy()
        if not tabpfn.empty and not non_tabpfn.empty:
            non_tabpfn_best = (
                non_tabpfn.sort_values(["feature_view", "mean_rmsle", "fit_seconds"])
                .drop_duplicates("feature_view", keep="first")
                .loc[:, ["feature_view", "mean_rmsle", "fit_seconds"]]
                .rename(
                    columns={
                        "mean_rmsle": "best_non_tabpfn_rmsle",
                        "fit_seconds": "best_non_tabpfn_fit_seconds",
                    }
                )
            )
            tabpfn_cmp = (
                tabpfn.merge(non_tabpfn_best, on="feature_view", how="inner")
                .assign(
                    gap=lambda d: d["mean_rmsle"] - d["best_non_tabpfn_rmsle"],
                    runtime_ratio=lambda d: d["fit_seconds"] / d["best_non_tabpfn_fit_seconds"],
                )
                .sort_values("gap")
            )
            if not tabpfn_cmp.empty:
                best_tabpfn = tabpfn_cmp.iloc[0]
                worst_tabpfn = tabpfn_cmp.iloc[-1]
                lines.append(
                    "TabPFN is competitive on compact views (but not dominant): "
                    f"its smallest gap is `{best_tabpfn['gap']:+.4f}` on `{best_tabpfn['feature_label']}`, "
                    f"while its worst gap is `{worst_tabpfn['gap']:+.4f}` on `{worst_tabpfn['feature_label']}`."
                )
                embedding_tabpfn = tabpfn_cmp[tabpfn_cmp["feature_kind"] == "embedding"].sort_values("gap", ascending=False)
                if not embedding_tabpfn.empty:
                    row = embedding_tabpfn.iloc[0]
                    lines.append(
                        "The worst TabPFN gap in this scope is on "
                        f"`{row['feature_label']}` with `{row['gap']:+.4f}` RMSLE and a runtime ratio of `{row['runtime_ratio']:.1f}x`."
                    )

        rho = best_frame["mean_rmsle"].corr(best_frame["std_rmsle"])
        if pd.notna(rho):
            lines.append(
                f"RMSLE score and instability often move together: correlation(mean RMSLE, std RMSLE) is `{rho:.2f}`."
            )

        return lines

    return (
        ALL_MACHINES,
        ALL_VALIDATIONS,
        LOG_DIR,
        PRIMARY_VALIDATION,
        alt,
        build_insight_lines,
        build_validation_overlap,
        choose_best_rows,
        cv_mode_label,
        load_benchmark_logs,
        mo,
        ordered_cv_modes,
        pd,
        summarize_scope,
        summarize_validation_modes,
    )


@app.cell(hide_code=True)
def _(LOG_DIR, load_benchmark_logs):
    inventory_df, all_logs_df, load_errors_df = load_benchmark_logs(LOG_DIR)
    return all_logs_df, inventory_df, load_errors_df


@app.cell(hide_code=True)
def _(ALL_MACHINES, inventory_df, mo):
    if inventory_df.empty:
        machine_selector = None
        exclude_dummy_mean = None
    else:
        options = {"All machines": ALL_MACHINES}
        options.update({row["machine"]: row["machine"] for _, row in inventory_df.iterrows()})
        default_value = inventory_df["machine"].iloc[0]
        machine_selector = mo.ui.dropdown(
            options=options,
            value=default_value,
            label="Lab machine:",
        )
        exclude_dummy_mean = mo.ui.checkbox(
            value=True,
            label="Exclude `dummy_mean`",
        )
    return exclude_dummy_mean, machine_selector


@app.cell(hide_code=True)
def _(
    ALL_MACHINES,
    ALL_VALIDATIONS,
    PRIMARY_VALIDATION,
    all_logs_df,
    cv_mode_label,
    exclude_dummy_mean,
    machine_selector,
    mo,
    ordered_cv_modes,
):
    if machine_selector is None or exclude_dummy_mean is None or all_logs_df.empty:
        validation_selector = None
        controls = mo.callout(
            mo.md("No `benchmark_log_*.parquet` files were found under `inferred/`."),
            kind="warn",
        )
    else:
        machine_scope_value = machine_selector.value
        if machine_scope_value == ALL_MACHINES:
            machine_frame = all_logs_df.copy()
        else:
            machine_frame = all_logs_df[all_logs_df["machine"] == machine_scope_value].copy()

        cv_modes = ordered_cv_modes(machine_frame["cv_mode"]) if "cv_mode" in machine_frame.columns else []
        validation_options = {"All validations": ALL_VALIDATIONS}
        validation_options.update({cv_mode_label(cv_mode): cv_mode for cv_mode in cv_modes})
        if PRIMARY_VALIDATION in cv_modes:
            default_validation_option = cv_mode_label(PRIMARY_VALIDATION)
        elif cv_modes:
            default_validation_option = "All validations"
        else:
            default_validation_option = "All validations"

        validation_selector = mo.ui.dropdown(
            options=validation_options,
            value=default_validation_option,
            label="Validation:",
        )
        controls = mo.hstack(
            [
                machine_selector,
                validation_selector,
                exclude_dummy_mean,
            ],
            widths=[0.34, 0.28, 0.2],
            align="start",
        )
    controls
    return (validation_selector,)


@app.cell(hide_code=True)
def _(
    ALL_MACHINES,
    ALL_VALIDATIONS,
    all_logs_df,
    choose_best_rows,
    cv_mode_label,
    exclude_dummy_mean,
    machine_selector,
    pd,
    summarize_scope,
    validation_selector,
):
    if machine_selector is None or all_logs_df.empty:
        audit_best_df = pd.DataFrame()
        audit_raw_df = pd.DataFrame()
        selected_best_df = pd.DataFrame()
        selected_raw_df = pd.DataFrame()
        scope_summary = {}
        scope_name = "No data"
        selected_validation_name = "All validations"
    else:
        selected_scope_value = machine_selector.value
        if selected_scope_value == ALL_MACHINES:
            audit_raw_df = all_logs_df.copy()
            scope_name = "All machines"
        else:
            audit_raw_df = all_logs_df[all_logs_df["machine"] == selected_scope_value].copy()
            scope_name = selected_scope_value

        if exclude_dummy_mean is not None and exclude_dummy_mean.value:
            audit_raw_df = audit_raw_df[
                audit_raw_df["model_name"].fillna("") != "dummy_mean"
            ].copy()

        selected_raw_df = audit_raw_df.copy()
        selected_validation_name = "All validations"
        if (
            validation_selector is not None
            and "cv_mode" in selected_raw_df.columns
            and validation_selector.value != ALL_VALIDATIONS
        ):
            selected_raw_df = selected_raw_df[
                selected_raw_df["cv_mode"].fillna("") == validation_selector.value
            ].copy()
            selected_validation_name = cv_mode_label(validation_selector.value)

        sort_columns = [
            column
            for column in ["timestamp", "cv_mode", "feature_view", "mean_rmsle"]
            if column in audit_raw_df.columns
        ]
        sort_ascending = [False if column == "timestamp" else True for column in sort_columns]
        audit_raw_df = audit_raw_df.sort_values(
            sort_columns,
            ascending=sort_ascending,
            na_position="last",
        ).reset_index(drop=True)
        selected_raw_df = selected_raw_df.sort_values(
            sort_columns,
            ascending=sort_ascending,
            na_position="last",
        ).reset_index(drop=True)
        selected_ok_df = selected_raw_df[selected_raw_df["status"].fillna("") == "ok"].copy()
        audit_ok_df = audit_raw_df[audit_raw_df["status"].fillna("") == "ok"].copy()
        selected_best_df = choose_best_rows(selected_ok_df)
        audit_best_df = choose_best_rows(
            audit_ok_df,
            subset_cols=("cv_mode", "feature_view", "model_name"),
        )
        scope_summary = summarize_scope(selected_raw_df, selected_best_df)
        scope_summary["validation_scope"] = selected_validation_name
    return (
        audit_best_df,
        audit_raw_df,
        scope_name,
        scope_summary,
        selected_best_df,
        selected_raw_df,
        selected_validation_name,
    )


@app.cell(hide_code=True)
def _(inventory_df, load_errors_df, mo, scope_name, scope_summary):
    if not scope_summary:
        summary_panel = mo.callout(
            mo.md(f"No rows available for selected machine `{scope_name}`."),
            kind="warn",
        )
    elif scope_summary.get("best_model") is None:
        summary_panel = mo.callout(
            mo.md(
                f"**Machine:** `{scope_name}`\n\n"
                f"**Validation:** `{scope_summary['validation_scope']}`\n\n"
                f"Raw rows `{scope_summary['raw_rows']}`\n\n"
                f"Deduped combinations `{scope_summary['deduped_rows']}`\n\n"
                "No `status == ok` rows are available for derived summaries."
            ),
            kind="warn",
        )
    else:
        cards = [
            mo.callout(
                mo.md(
                    f"**Machine:** `{scope_name}`\n\n"
                    f"Validation: `{scope_summary['validation_scope']}`\n\n"
                    f"Raw rows: `{scope_summary['raw_rows']}`\n\n"
                    f"After dedupe: `{scope_summary['deduped_rows']}`"
                ),
                kind="info",
            ),
            mo.callout(
                mo.md(
                    f"**Best feature view:** `{scope_summary['best_view_label']}`\n\n"
                    f"Best RMSLE overall: `{scope_summary['best_view_rmsle']:.4f}`"
                ),
                kind="success",
            ),
            mo.callout(
                mo.md(
                    f"**Best run:** `{scope_summary['best_model']}`\n\n"
                    f"View: `{scope_summary['best_feature_view']}`\n\n"
                    f"RMSLE: `{scope_summary['best_rmsle']:.4f}`"
                ),
                kind="success",
            ),
            mo.callout(
                mo.md(
                    f"**Slowest run:** `{scope_summary['slowest_model']}`\n\n"
                    f"View: `{scope_summary['slowest_feature_view']}`\n\n"
                    f"Fit time: `{scope_summary['slowest_fit_seconds']:.1f}` s"
                ),
                kind="warn",
            ),
        ]
        summary_panel = mo.vstack(
            [
                mo.md("## Lab Machine Summary"),
                mo.hstack(cards, widths="equal", align="stretch"),
            ]
        )

    inventory_panel = mo.vstack(
        [
            mo.md("## Full Log Inventory"),
            mo.ui.table(inventory_df, label="Discovered log files"),
        ]
    )

    if load_errors_df.empty:
        errors_panel = None
    else:
        errors_panel = mo.vstack(
            [
                mo.md("## Load Errors"),
                mo.ui.table(load_errors_df, label="Unreadable log files"),
            ]
        )

    sections = [summary_panel, inventory_panel]
    if errors_panel is not None:
        sections.append(errors_panel)
    mo.vstack(sections)
    return


@app.cell(hide_code=True)
def _(build_insight_lines, mo, selected_best_df, selected_validation_name):
    if selected_best_df.empty:
        insights_panel = mo.callout(
            mo.md("No successful rows are available to summarize."),
            kind="warn",
        )
    else:
        insight_lines = build_insight_lines(selected_best_df)
        insight_markdown = "\n".join([f"- {line}" for line in insight_lines])
        insights_panel = mo.callout(
            mo.md(
                "## High Level Observations\n\n"
                f"These are observations from the selected results under `{selected_validation_name}`.\n\n"
                f"{insight_markdown}"
            ),
            kind="info",
        )
    insights_panel
    return


@app.cell(hide_code=True)
def _(alt, mo, selected_best_df, selected_validation_name):
    if selected_best_df.empty:
        charts_panel = mo.callout(
            mo.md("No successful rows are available for charts."),
            kind="warn",
        )
    else:
        chart_feature_order = (
            selected_best_df.groupby("feature_label")["mean_rmsle"]
            .min()
            .sort_values()
            .index.tolist()
        )
        chart_model_order = (
            selected_best_df.groupby("model_name")["mean_rmsle"]
            .min()
            .sort_values()
            .index.tolist()
        )

        chart_data = selected_best_df.where(selected_best_df.notna(), other=None)
        base_heatmap = alt.Chart(chart_data).encode(
            alt.X("feature_label:N", title=None, sort=chart_feature_order),
            alt.Y("model_name:N", title=None, sort=chart_model_order),
            tooltip=[
                "machine:N",
                "feature_label:N",
                "feature_kind:N",
                "model_name:N",
                "family:N",
                alt.Tooltip("mean_rmsle:Q", format=".4f"),
                alt.Tooltip("std_rmsle:Q", format=".4f"),
                alt.Tooltip("fit_seconds:Q", format=".2f"),
                "run_datetime_text:N",
            ],
        )
        rmsle_heatmap = alt.layer(
            base_heatmap.mark_rect().encode(
                alt.Color("mean_rmsle:Q", title="Mean RMSLE", scale=alt.Scale(scheme="teals")),
            ),
            base_heatmap.mark_text(fontSize=11, color="#0f172a").encode(
                text=alt.Text("mean_rmsle:Q", format=".3f"),
            ),
        ).properties(width=720, height=max(240, 24 * len(chart_model_order)), title="Best logged RMSLE by feature view and model")

        delta_heatmap = alt.layer(
            base_heatmap.mark_rect().encode(
                alt.Color(
                    "delta_vs_best_in_view:Q",
                    title="Delta vs best in view",
                    scale=alt.Scale(scheme="oranges"),
                ),
            ),
            base_heatmap.mark_text(fontSize=11, color="#111827").encode(
                text=alt.Text("delta_vs_best_in_view:Q", format="+.3f"),
            ),
        ).properties(
            width=720,
            height=max(240, 24 * len(chart_model_order)),
            title="Penalty relative to the local best feature-view result",
        )

        instability_scatter = (
            alt.Chart(chart_data)
            .mark_circle(opacity=0.8)
            .encode(
                alt.X("mean_rmsle:Q", title="Mean RMSLE"),
                alt.Y("std_rmsle:Q", title="Std of fold RMSLE"),
                alt.Color("family:N", title="Family"),
                alt.Shape("feature_kind:N", title="Feature kind"),
                alt.Size("log10_fit_seconds:Q", title="log10 fit seconds"),
                tooltip=[
                    "machine:N",
                    "feature_label:N",
                    "model_name:N",
                    "family:N",
                    alt.Tooltip("mean_rmsle:Q", format=".4f"),
                    alt.Tooltip("std_rmsle:Q", format=".4f"),
                    alt.Tooltip("fit_seconds:Q", format=".2f"),
                ],
            )
            .properties(width=420, height=320, title="Performance vs instability")
        )

        fit_time_histogram = (
            alt.Chart(chart_data)
            .properties(width=180, height=260)
            .mark_bar(opacity=0.8)
            .encode(
                alt.X("log10_fit_seconds:Q", bin=alt.Bin(maxbins=20), title="log10 fit seconds"),
                alt.Y("count():Q", title="Deduped rows"),
                alt.Color("family:N", title="Family"),
                alt.Column("feature_kind:N", title=None, sort=["tabular", "cluster", "embedding"]),
                tooltip=[
                    "family:N",
                    "feature_kind:N",
                    alt.Tooltip("count():Q", title="Rows"),
                ],
            )
            .properties(title="Runtime distribution")
        )

        tabpfn_rows = selected_best_df[selected_best_df["family"] == "tabpfn"].copy()
        non_tabpfn_best = (
            selected_best_df[selected_best_df["family"] != "tabpfn"]
            .sort_values(["feature_view", "mean_rmsle", "fit_seconds"])
            .drop_duplicates("feature_view", keep="first")
            .loc[:, ["feature_view", "feature_label", "mean_rmsle", "fit_seconds", "model_name"]]
            .rename(
                columns={
                    "mean_rmsle": "best_non_tabpfn_rmsle",
                    "fit_seconds": "best_non_tabpfn_fit_seconds",
                    "model_name": "best_non_tabpfn_model",
                }
            )
        )
        tabpfn_compare = (
            tabpfn_rows.merge(non_tabpfn_best, on=["feature_view", "feature_label"], how="inner")
            .assign(
                gap=lambda d: d["mean_rmsle"] - d["best_non_tabpfn_rmsle"],
                runtime_ratio=lambda d: d["fit_seconds"] / d["best_non_tabpfn_fit_seconds"],
            )
            .sort_values("gap")
        )

        if tabpfn_compare.empty:
            tabpfn_panel = mo.callout(
                mo.md("No TabPFN rows are available for comparison in this scope."),
                kind="info",
            )
        else:
            tabpfn_chart_data = tabpfn_compare.where(tabpfn_compare.notna(), other=None)
            tabpfn_gap_chart = alt.layer(
                alt.Chart(tabpfn_chart_data)
                .mark_bar()
                .encode(
                    alt.X("gap:Q", title="TabPFN RMSLE gap vs best non-TabPFN"),
                    alt.Y("feature_label:N", title=None, sort=chart_feature_order),
                    alt.Color(
                        "gap:Q",
                        title="Gap",
                        scale=alt.Scale(scheme="redyellowgreen", reverse=True),
                    ),
                    tooltip=[
                        "feature_label:N",
                        "model_name:N",
                        "best_non_tabpfn_model:N",
                        alt.Tooltip("mean_rmsle:Q", title="TabPFN RMSLE", format=".4f"),
                        alt.Tooltip("best_non_tabpfn_rmsle:Q", format=".4f"),
                        alt.Tooltip("gap:Q", format="+.4f"),
                        alt.Tooltip("fit_seconds:Q", title="TabPFN fit seconds", format=".2f"),
                        alt.Tooltip("best_non_tabpfn_fit_seconds:Q", format=".2f"),
                        alt.Tooltip("runtime_ratio:Q", format=".1f"),
                    ],
                ),
                alt.Chart(tabpfn_chart_data)
                .mark_circle(color="#0f172a", opacity=0.9)
                .encode(
                    alt.X("gap:Q"),
                    alt.Y("feature_label:N", sort=chart_feature_order),
                    alt.Size("runtime_ratio:Q", title="Runtime ratio vs best non-TabPFN"),
                    tooltip=[
                        "feature_label:N",
                        alt.Tooltip("gap:Q", format="+.4f"),
                        alt.Tooltip("runtime_ratio:Q", format=".1f"),
                    ],
                ),
            ).properties(width=720, height=220, title="TabPFN competitiveness by feature view")
            tabpfn_panel = tabpfn_gap_chart

        charts_panel = mo.vstack(
            [
                mo.md("## Errors and Time"),
                mo.md(
                    "Here we compare the observed feature-view × model matrix, "
                    "runtime cost and tradeoffs using TabPFN."
                    f"Active validation filter: `{selected_validation_name}`."
                ),
                rmsle_heatmap,
                delta_heatmap,
                mo.hstack([instability_scatter, fit_time_histogram], justify="start"),
                tabpfn_panel,
            ]
        )

    charts_panel
    return


@app.cell(hide_code=True)
def _(
    PRIMARY_VALIDATION,
    alt,
    audit_best_df,
    audit_raw_df,
    build_validation_overlap,
    cv_mode_label,
    mo,
    summarize_validation_modes,
):
    if audit_raw_df.empty:
        audit_panel = mo.callout(
            mo.md("No rows are available for validation-mode diagnostics."),
            kind="warn",
        )
    else:
        coverage_df = summarize_validation_modes(audit_raw_df, audit_best_df)
        coverage_panel = mo.ui.table(
            coverage_df[
                [
                    column
                    for column in [
                        "cv_mode_label",
                        "raw_rows",
                        "deduped_rows",
                        "feature_views",
                        "models",
                        "best_rmsle",
                    ]
                    if column in coverage_df.columns
                ]
            ],
            label="Coverage by validation mode",
        )

        if audit_best_df.empty or coverage_df.empty:
            heatmap_panel = mo.callout(
                mo.md("No successful rows are available for validation-mode heatmaps."),
                kind="info",
            )
        else:
            audit_feature_order = (
                audit_best_df.groupby("feature_label")["mean_rmsle"]
                .min()
                .sort_values()
                .index.tolist()
            )
            audit_model_order = (
                audit_best_df.groupby("model_name")["mean_rmsle"]
                .min()
                .sort_values()
                .index.tolist()
            )
            audit_mode_order = coverage_df["cv_mode_label"].tolist()
            rmsle_domain = [
                float(audit_best_df["mean_rmsle"].min()),
                float(audit_best_df["mean_rmsle"].max()),
            ]
            audit_chart_data = audit_best_df.where(audit_best_df.notna(), other=None)
            audit_heatmap_base = alt.Chart(audit_chart_data).properties(
                width=220,
                height=max(220, 24 * len(audit_model_order)),
            ).encode(
                alt.X("feature_label:N", title=None, sort=audit_feature_order),
                alt.Y("model_name:N", title=None, sort=audit_model_order),
                tooltip=[
                    "cv_mode_label:N",
                    "feature_label:N",
                    "model_name:N",
                    "family:N",
                    alt.Tooltip("mean_rmsle:Q", format=".4f"),
                    alt.Tooltip("std_rmsle:Q", format=".4f"),
                    alt.Tooltip("fit_seconds:Q", format=".2f"),
                    "run_datetime_text:N",
                ],
            )
            heatmap_panel = alt.layer(
                audit_heatmap_base.mark_rect().encode(
                    alt.Color(
                        "mean_rmsle:Q",
                        title="Mean RMSLE",
                        scale=alt.Scale(scheme="teals", domain=rmsle_domain),
                    )
                ),
                audit_heatmap_base.mark_text(fontSize=10, color="#0f172a").encode(
                    text=alt.Text("mean_rmsle:Q", format=".3f")
                ),
            ).facet(
                column=alt.Column("cv_mode_label:N", title=None, sort=audit_mode_order),
            ).properties(
                title="Best logged RMSLE by validation mode",
            )

        overlap_df = build_validation_overlap(audit_best_df, baseline_mode=PRIMARY_VALIDATION)
        if coverage_df.empty or coverage_df["cv_mode_label"].nunique() <= 1:
            overlap_panel = mo.callout(
                mo.md("Only one validation mode is currently available in this scope."),
                kind="info",
            )
        elif overlap_df.empty:
            overlap_panel = mo.callout(
                mo.md(
                    f"No shared `(feature_view, model_name)` combinations were found against `{cv_mode_label(PRIMARY_VALIDATION)}`."
                ),
                kind="info",
            )
        else:
            overlap_order = (
                overlap_df.groupby("feature_model")["delta_vs_primary"]
                .mean()
                .sort_values()
                .index.tolist()
            )
            mode_order = overlap_df["cv_mode_label"].drop_duplicates().tolist()
            overlap_panel = (
                alt.Chart(overlap_df.where(overlap_df.notna(), other=None))
                .properties(width=220, height=max(120, 20 * len(overlap_order)))
                .mark_bar()
                .encode(
                    alt.X(
                        "delta_vs_primary:Q",
                        title=f"RMSLE delta vs {cv_mode_label(PRIMARY_VALIDATION)}",
                    ),
                    alt.Y("feature_model:N", title=None, sort=overlap_order),
                    alt.Color(
                        "direction:N",
                        title=None,
                        scale=alt.Scale(
                            domain=[
                                "Better than country-year holdout",
                                "Worse than country-year holdout",
                            ],
                            range=["#0f766e", "#c2410c"],
                        ),
                    ),
                    alt.Column("cv_mode_label:N", title=None, sort=mode_order),
                    tooltip=[
                        "cv_mode_label:N",
                        "feature_label:N",
                        "model_name:N",
                        alt.Tooltip("baseline_rmsle:Q", title="Country-year holdout RMSLE", format=".4f"),
                        alt.Tooltip("mean_rmsle:Q", title="Comparison RMSLE", format=".4f"),
                        alt.Tooltip("delta_vs_primary:Q", format="+.4f"),
                        alt.Tooltip("baseline_fit_seconds:Q", title="Country-year fit seconds", format=".2f"),
                        alt.Tooltip("fit_seconds:Q", title="Comparison fit seconds", format=".2f"),
                    ],
                )
                .properties(
                    title=f"Overlap delta vs {cv_mode_label(PRIMARY_VALIDATION)}",
                )
            )

        audit_panel = mo.vstack(
            [
                mo.md("## Validation Modes"),
                mo.md(
                    "Here we compare the three validation modes used. Missing cells indicate unfinished runs."
                ),
                coverage_panel,
                heatmap_panel,
                overlap_panel,
            ]
        )
    audit_panel
    return


@app.cell(hide_code=True)
def _(mo, selected_best_df, selected_raw_df, selected_validation_name):
    raw_columns = [
        "machine",
        "log_path",
        "timestamp",
        "feature_view",
        "cv_mode",
        "seed",
        "model_name",
        "family",
        "mean_rmsle",
        "std_rmsle",
        "fit_seconds",
        "pca_components",
        "status",
        "notes",
        "tuned_params",
    ]
    best_columns = [
        "machine",
        "cv_mode_label",
        "feature_label",
        "feature_kind",
        "feature_view",
        "model_name",
        "family",
        "mean_rmsle",
        "delta_vs_best_in_view",
        "std_rmsle",
        "fit_seconds",
        "within_view_rank",
        "pca_components",
        "run_datetime_text",
        "tuned_params",
    ]

    raw_table = mo.ui.table(
        selected_raw_df[[column for column in raw_columns if column in selected_raw_df.columns]],
        label="Raw log rows",
    )
    best_table = mo.ui.table(
        selected_best_df[[column for column in best_columns if column in selected_best_df.columns]],
        label="Best row per feature_view × model_name within selected validation scope",
    )
    mo.vstack(
        [
            mo.md("## Tables"),
            mo.md(
                "The first table preserves raw log rows. "
                f"The second applies the best-result collapse used by the charts under `{selected_validation_name}`."
            ),
            raw_table,
            best_table,
        ]
    )
    return


if __name__ == "__main__":
    app.run()
