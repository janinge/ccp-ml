# /// script
# [tool.marimo.opengraph]
# title = "Construction Cost EDA"
# description = "Explore tabular and satellite feature distributions for the construction-cost dataset."
# ///

import marimo

__generated_with = "0.23.3"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Construction Cost Prediction (EDA)
    """)
    return


@app.cell(hide_code=True)
def init():
    import marimo as mo
    import pandas as pd
    import numpy as np
    import altair as alt
    import duckdb
    from pathlib import Path

    _ = alt.data_transformers.enable("vegafusion")

    _con = duckdb.connect("inferred/workspace.duckdb", read_only=True)
    df = _con.sql(
        "SELECT b.*, s.* EXCLUDE (location_id, timestamp, split) "
        "FROM base_table b JOIN satellite_features s USING (location_id, timestamp)"
    ).df()
    _con.close()

    train_df = df[df["split"] == "train"].reset_index(drop=True)
    train_df["log_cost"] = np.log(train_df["construction_cost_per_m2_usd"])
    train_df["log_viirs"] = np.log1p(train_df["viirs_mean"])
    train_df["is_2020"] = train_df["year"] == 2020
    train_df["year_str"] = train_df["year"].astype(str)
    train_df["log_gdp"] = np.log(train_df["deflated_gdp_usd"])

    COUNTRY_COLORS = alt.Scale(
        domain=["Japan", "Philippines"], range=["#1565C0", "#E65100"]
    )

    mo.md(
        f"**Data loaded:** {len(df):,} total rows — "
        f"{len(train_df):,} train and {len(df) - len(train_df):,} eval. "
        f" DuckDB joined {train_df.shape[1]} features per row."
    )
    return COUNTRY_COLORS, alt, df, mo, np, pd, train_df


@app.cell(hide_code=True)
def intro(mo):
    mo.md(r"""
    # What exactly are we predicting?

    The target **construction cost per square metre (USD/m²)** is a target value dependent on labour markets, material prices, economic development, urbanisation, geographic challenges... The data covers **Japan** and the **Philippines** across all quarters from 2019 to 2024.

    **What do we have?**

    - **1024 labelled training observations** across 125 distinct locations
    - **Tabular metadata**: macroeconomic indicators (GDP, CPI), geographic attributes, climate zone, access to infrastructure measures
    - **Sentinel-2 satellite images** with 12 bands. All the same 1024x1024 pixel resolution, but optical resolution differ across bands. L2: Not raw data, but corrected for athmospheric disturbances. Clouds have been removed, but not by using the most modern and best performing model. All in all we derive from this 38 features based on summary statistics, including:
      - NDVI (Normalized Difference Vegetation Index)
      - NDBI (Normalized Difference Built-Up Index)
      - NDWI (Normalized Difference Water Index)
    - **Visible Infrared Imaging Radiometer Suite (VIIRS)** scaled to the same pixel resolution as Sentinel-2 (effective optical ends up being very low). We derived 11 features. These appear to work well as a proxy for human economic
      activity and urbanisation density

    The two satellite sources are displaying the same geographical areas for every location (same geotransform has been pre-applied for each location-date pair). Scaling (and hence optical resolution) is not the same across locations. It also varies hugely how much of the image deipicts the actual urbanized "administrative" area that the tabular data refers to.

    **Three questions to answer:**

    1. What is the underlying factors of the huge cost gap between Japan and the Philippines?
    2. Is 2020 somehow distinct? Did COVID-19 disrupt normal construction cost patterns?
    3. Which features carry the strongest signal, and does it differ between countries?
    """)
    return


@app.cell(hide_code=True)
def dataset_overview(df, mo, train_df):
    _n_train = len(train_df)
    _n_eval = len(df) - _n_train
    _n_locs = df["location_id"].nunique()
    _year_min = int(train_df["year"].min())
    _year_max = int(train_df["year"].max())
    _n_jp = train_df[train_df["country"] == "Japan"]["location_id"].nunique()
    _n_ph = train_df[train_df["country"] == "Philippines"]["location_id"].nunique()
    _n_sat_feats = len(
        [c for c in train_df.columns if c.startswith("s2_") or c.startswith("viirs_")]
    )

    mo.vstack([
        mo.md("## What are we working with?"),
        mo.hstack([
            mo.callout(
                mo.md(f"**{_n_train + _n_eval:,}** observations\n\n{_n_train:,} train · {_n_eval:,} eval"),
                kind="info",
            ),
            mo.callout(
                mo.md(f"**{_n_locs}** unique locations\n\n{_n_jp} Japan · {_n_ph} Philippines"),
                kind="info",
            ),
            mo.callout(
                mo.md(f"**6 years** of data\n\n{_year_min}–{_year_max}, quarterly"),
                kind="info",
            ),
            mo.callout(
                mo.md(f"**{_n_sat_feats}** satellite features\n\nS2 bands, indices, VIIRS"),
                kind="info",
            ),
        ]),
    ])
    return


@app.cell(hide_code=True)
def location_split_imbalance(COUNTRY_COLORS, alt, df, mo, pd):

    _loc_counts = (
        df.assign(
            train_flag=(df["split"] == "train").astype(int),
            eval_flag=(df["split"] == "eval").astype(int),
        )
        .groupby(["location_id", "geolocation_name", "country"], as_index=False)
        .agg(
            min_year=("year", "min"),
            max_year=("year", "max"),
            total_rows=("split", "size"),
            train_rows=("train_flag", "sum"),
            eval_rows=("eval_flag", "sum"),
        )
    )
    _loc_counts["train_share"] = _loc_counts["train_rows"] / _loc_counts["total_rows"]
    _loc_counts["eval_share"] = _loc_counts["eval_rows"] / _loc_counts["total_rows"]
    _loc_counts["gap"] = _loc_counts["eval_rows"] - _loc_counts["train_rows"]
    _loc_counts["eval_train_ratio"] = (
        _loc_counts["eval_rows"] / _loc_counts["train_rows"]
    ).round(2)
    _loc_counts["year_range"] = (
        _loc_counts["min_year"].astype(str) + "-" + _loc_counts["max_year"].astype(str)
    )

    _top_imbalanced = _loc_counts.sort_values(
        ["train_share", "eval_rows", "train_rows", "country", "geolocation_name"],
        ascending=[True, False, True, True, True],
    ).reset_index(drop=True)

    _totals = df["split"].value_counts()
    _n_partial_ph = int(
        ((_loc_counts["country"] == "Philippines") & (_loc_counts["total_rows"] < 12)).sum()
    )


    def _country_scatter(_country, _max_rows):
        _data = _loc_counts[_loc_counts["country"] == _country]
        _points = (
            alt.Chart(_data)
            .mark_circle(size=85, opacity=0.75)
            .encode(
                alt.X(
                    "train_rows:Q",
                    title="Train rows per location",
                    scale=alt.Scale(domain=[0, _max_rows], nice=False),
                ),
                alt.Y(
                    "eval_rows:Q",
                    title="Evaluation rows per location",
                    scale=alt.Scale(domain=[0, _max_rows], nice=False),
                ),
                alt.Color("country:N", scale=COUNTRY_COLORS, legend=None),
                tooltip=[
                    alt.Tooltip("geolocation_name:N", title="Location"),
                    alt.Tooltip("country:N"),
                    alt.Tooltip("year_range:N", title="Year range"),
                    alt.Tooltip("total_rows:Q", title="Total rows"),
                    alt.Tooltip("train_rows:Q", title="Train rows"),
                    alt.Tooltip("eval_rows:Q", title="Eval rows"),
                    alt.Tooltip("train_share:Q", title="Train share", format=".0%"),
                    alt.Tooltip("eval_share:Q", title="Eval share", format=".0%"),
                ],
            )
            .properties(width=250, height=240, title=_country)
        )
        _diag = (
            alt.Chart(pd.DataFrame({"train_rows": [0, _max_rows], "eval_rows": [0, _max_rows]}))
            .mark_line(color="#5F6368", strokeDash=[6, 4], opacity=0.9)
            .encode(x="train_rows:Q", y="eval_rows:Q")
        )
        return alt.layer(_points, _diag)


    _scatter = alt.hconcat(
        _country_scatter("Japan", 24),
        _country_scatter("Philippines", 12),
    ).properties(title="Per-location split counts")


    def _country_hist(_country):
        _data = _loc_counts[_loc_counts["country"] == _country]
        _bars = (
            alt.Chart(_data)
            .mark_bar(opacity=0.8, binSpacing=1)
            .encode(
                alt.X(
                    "train_share:Q",
                    bin=alt.Bin(step=0.1),
                    title="Train share of available rows",
                    scale=alt.Scale(domain=[0, 1]),
                ),
                alt.Y("count():Q", title="Locations"),
                alt.Color("country:N", scale=COUNTRY_COLORS, legend=None),
                tooltip=[alt.Tooltip("count():Q", title="Locations")],
            )
            .properties(width=250, height=180, title=_country)
        )
        _rule = (
            alt.Chart(pd.DataFrame({"train_share": [0.5]}))
            .mark_rule(color="#C62828", strokeDash=[5, 3], strokeWidth=2)
            .encode(x="train_share:Q")
        )
        return alt.layer(_bars, _rule)


    _hist = alt.hconcat(
        _country_hist("Japan"),
        _country_hist("Philippines"),
    ).properties(title="Train-share distribution by country")

    _table = mo.ui.table(
        _top_imbalanced.loc[
            :,
            [
                "geolocation_name",
                "country",
                "year_range",
                "total_rows",
                "train_rows",
                "eval_rows",
                "train_share",
                "gap",
                "eval_train_ratio",
            ],
        ].rename(
            columns={
                "geolocation_name": "location",
                "year_range": "years",
                "total_rows": "rows",
                "train_rows": "train",
                "eval_rows": "eval",
            }
        ),
        pagination=True,
        page_size=10,
        selection=None,
        show_download=False,
        format_mapping={
            "train_share": lambda x: f"{x:.0%}",
            "eval_train_ratio": lambda x: f"{x:.2f}x",
        },
        freeze_columns_left=["location"],
        label="Locations ranked by lowest train share",
    )

    mo.vstack([
        mo.md("## Imbalanced split?"),
        mo.callout(
            mo.md(
                f"The full dataset is balanced overall (as can be seen above; **{int(_totals['train']):,}** train and **{int(_totals['eval']):,}** eval rows), "
                "but this balance is not uniform across locations. Japan contributes 24 quarters per location (2019-2024), "
                "most Philippines locations contribute 12 (2019-2021), and "
                f"**{_n_partial_ph}** Philippines locations have even fewer training samples."
            ),
            kind="warn",
        ),
        mo.hstack([_scatter, _hist], justify="start"),
        mo.md("### Locations with the least training samples"),
        _table,
    ])
    return


@app.cell(hide_code=True)
def cost_by_country(COUNTRY_COLORS, alt, mo, train_df):
    _jp = train_df[train_df["country"] == "Japan"]
    _ph = train_df[train_df["country"] == "Philippines"]
    _jp_med = float(_jp["construction_cost_per_m2_usd"].median())
    _ph_med = float(_ph["construction_cost_per_m2_usd"].median())
    _ratio = _jp_med / _ph_med

    _hist = (
        alt.Chart(train_df)
        .mark_bar(opacity=0.75, binSpacing=1)
        .encode(
            alt.X(
                "log_cost:Q",
                bin=alt.Bin(maxbins=28),
                title="log(Construction cost per m²)",
            ),
            alt.Y("count():Q", title="Locations"),
            alt.Color("country:N", scale=COUNTRY_COLORS, legend=None),
        )
        .facet(facet=alt.Facet("country:N", title=None), columns=2)
        .resolve_scale(y="independent")
        .properties(title="Cost distribution by country (natural log scale)")
    )

    _box = (
        alt.Chart(train_df)
        .mark_boxplot(extent="min-max", size=40)
        .encode(
            alt.X("country:N", title=None),
            alt.Y(
                "construction_cost_per_m2_usd:Q",
                title="Construction cost (USD/m²)",
                scale=alt.Scale(type="log"),
            ),
            alt.Color("country:N", scale=COUNTRY_COLORS, legend=None),
        )
        .properties(width=220, height=300, title="Spread (log scale)")
    )

    mo.vstack([
        mo.md("## Cost in Japan vs Philippines"),
        mo.hstack([_hist, _box], justify="start"),
        mo.callout(
            mo.md(
                f"Japan's median construction cost is ${_jp_med:,.0f}/m², "
                f"vs. ${_ph_med:,.0f}/m² in the Philippines, which is a **{_ratio:.1f}× gap**. "
                "How constructions are made and the infrastructure behind construction, is "
                "likely structurally different between the countries. Do we need to modell "
                "them separately to allowed the model to learn country-specific signals?"
            ),
            kind="success",
        ),
    ])
    return


@app.cell(hide_code=True)
def temporal_trends(COUNTRY_COLORS, alt, mo, pd, train_df):
    _yearly = (
        train_df.groupby(["year", "country"])["construction_cost_per_m2_usd"]
        .agg(["median", "mean", "std"])
        .reset_index()
    )
    _yearly.columns = ["year", "country", "median_cost", "mean_cost", "std_cost"]
    _yearly["year"] = _yearly["year"].astype(int)

    _line = (
        alt.Chart(_yearly)
        .mark_line(point=alt.OverlayMarkDef(size=70), strokeWidth=2.5)
        .encode(
            alt.X("year:O", title="Year"),
            alt.Y("median_cost:Q", title="Median cost (USD/m²)"),
            alt.Color("country:N", scale=COUNTRY_COLORS, legend=alt.Legend(orient="top-left", title=None)),
            tooltip=[
                alt.Tooltip("year:O"),
                alt.Tooltip("country:N"),
                alt.Tooltip("median_cost:Q", title="Median cost", format=",.0f"),
                alt.Tooltip("mean_cost:Q", title="Mean cost", format=",.0f"),
            ],
        )
        .properties(width=580, height=300, title="Median construction cost per year")
    )

    _rule = (
        alt.Chart(pd.DataFrame({"year": [2020]}))
        .mark_rule(color="#E53935", strokeDash=[5, 3], strokeWidth=2, opacity=0.6)
        .encode(alt.X("year:O"))
    )

    _label = (
        alt.Chart(pd.DataFrame({"year": [2020], "label": ["COVID-19"]}))
        .mark_text(dy=-10, dx=6, color="#E53935", fontSize=11, align="left")
        .encode(
            x=alt.X("year:O"),
            y=alt.value(20),
            text=alt.Text("label:N"),
        )
    )

    mo.vstack([
        mo.md("## The start of COVID"),
        alt.layer(_line, _rule, _label),
        mo.callout(
            mo.md(
                "The dashed red line marks 2020. Do we ned to also treat 2020 as distinct, "
                "similarly to Philippines vs. Japan? Should we train separate modells handling "
                "this? If not, is just adding a `is_2020` binary flag worth anything?"
            ),
            kind="warn",
        ),
    ])
    return


@app.cell(hide_code=True)
def macro_features(COUNTRY_COLORS, alt, mo, np, train_df):
    _gdp_scatter = (
        alt.Chart(train_df)
        .mark_circle(size=55, opacity=0.55)
        .encode(
            alt.X("log_gdp:Q", title="log(Deflated GDP, USD)"),
            alt.Y("log_cost:Q", title="log(Construction cost per m²)"),
            alt.Color("country:N", scale=COUNTRY_COLORS, legend=None),
            alt.Shape("country:N", legend=alt.Legend(orient="top-left", title=None)),
            tooltip=[
                alt.Tooltip("geolocation_name:N", title="Location"),
                alt.Tooltip("country:N"),
                alt.Tooltip("year:O"),
                alt.Tooltip("construction_cost_per_m2_usd:Q", title="Cost", format=",.0f"),
                alt.Tooltip("deflated_gdp_usd:Q", title="GDP", format=".3s"),
            ],
        )
        .properties(width=320, height=280, title="GDP vs Construction Cost")
    )

    _cpi_scatter = (
        alt.Chart(train_df)
        .mark_circle(size=55, opacity=0.55)
        .encode(
            alt.X("us_cpi:Q", title="US CPI"),
            alt.Y("log_cost:Q", title="log(Construction cost per m²)"),
            alt.Color("country:N", scale=COUNTRY_COLORS, legend=None),
            alt.Shape("country:N", legend=alt.Legend(orient="top-left", title=None)),
            tooltip=[
                alt.Tooltip("geolocation_name:N", title="Location"),
                alt.Tooltip("country:N"),
                alt.Tooltip("year:O"),
                alt.Tooltip("us_cpi:Q", title="US CPI", format=".1f"),
                alt.Tooltip("construction_cost_per_m2_usd:Q", title="Cost", format=",.0f"),
            ],
        )
        .properties(width=320, height=280, title="US CPI vs Construction Cost")
    )

    _jp = train_df[train_df["country"] == "Japan"]
    _ph = train_df[train_df["country"] == "Philippines"]
    _jp_r = float(np.corrcoef(_jp["log_gdp"], _jp["log_cost"])[0, 1])
    _ph_r = float(np.corrcoef(_ph["log_gdp"], _ph["log_cost"])[0, 1])

    mo.vstack([
        mo.md("## Macroeconomics"),
        mo.md(
            "The competition allows us to pull in external datasources. Could one idea be "
            "to derive an external cost baseline from some historical construction cost "
            "database and modell a residual? Our two existing good proxies would be GDP "
            "(economic size) and US CPI (global price level). "
            "Figure out how much each location deviate from the macro trend? "
        ),
        mo.hstack([_gdp_scatter, _cpi_scatter], justify="start"),
        mo.callout(
            mo.md(
                f"Pearson r between log(GDP) and log(cost): "
                f"**{_jp_r:.2f}** (Japan), **{_ph_r:.2f}** (Philippines). "
                "The relationship is tighter in Japan, where economic variance across "
                "prefectures maps more directly to construction markets."
            ),
            kind="info",
        ),
    ])
    return


@app.cell(hide_code=True)
def viirs_deep_dive(COUNTRY_COLORS, alt, mo, np, pd, train_df):
    _scatter = (
        alt.Chart(train_df)
        .mark_circle(size=55, opacity=0.55)
        .encode(
            alt.X("log_viirs:Q", title="log(1 + VIIRS mean radiance)"),
            alt.Y("log_cost:Q", title="log(Construction cost per m²)"),
            alt.Color("country:N", scale=COUNTRY_COLORS, legend=alt.Legend(orient="top-left", title=None)),
            tooltip=[
                alt.Tooltip("geolocation_name:N", title="Location"),
                alt.Tooltip("country:N"),
                alt.Tooltip("year:O"),
                alt.Tooltip("viirs_mean:Q", title="VIIRS mean", format=".2f"),
                alt.Tooltip("construction_cost_per_m2_usd:Q", title="Cost", format=",.0f"),
            ],
        )
        .properties(width=360, height=300, title="VIIRS nighttime light vs cost")
    )

    _viirs_cols = [
        c for c in train_df.columns
        if c.startswith("viirs_") and train_df[c].dtype.kind == "f"
    ]
    with np.errstate(invalid="ignore", divide="ignore"):
        _corr_data = pd.DataFrame({
            "feature": _viirs_cols,
            "r": [
                float(np.corrcoef(train_df[c], train_df["log_cost"])[0, 1])
                for c in _viirs_cols
            ],
        }).sort_values("r", ascending=False)

    _bar = (
        alt.Chart(_corr_data)
        .mark_bar()
        .encode(
            alt.X("r:Q", title="Pearson r with log(cost)", scale=alt.Scale(domain=[-0.2, 0.8])),
            alt.Y("feature:N", sort="-x", title=None),
            color=alt.condition(
                alt.datum.r > 0,
                alt.value("#1565C0"),
                alt.value("#E65100"),
            ),
            tooltip=["feature:N", "r:Q"],
        )
        .properties(width=300, height=280, title="VIIRS feature correlations with log(cost)")
    )

    _top_r = float(_corr_data["r"].iloc[0])
    _top_feat = _corr_data["feature"].iloc[0]

    mo.vstack([
        mo.md("## VIIRS: Nighttime Light"),
        mo.md(
            "Nighttime light intensity is a direct proxy for economic activity and "
            "infrastructure density. Brighter pixels mean more electricity, more commerce, "
            "more density — all of which correlate with higher construction costs. "
        ),
        mo.hstack([_scatter, _bar], justify="start"),
        mo.callout(
            mo.md(
                f"**`{_top_feat}`** is the strongest VIIRS predictor "
                f"(r = {_top_r:.2f} with log cost). "
            ),
            kind="success",
        ),
    ])
    return


@app.cell(hide_code=True)
def threshold_slider(mo):
    from wigglystuff import TangleSlider as _TangleSlider

    threshold_slider = mo.ui.anywidget(
        _TangleSlider(
            amount=25,
            min_value=5,
            max_value=100,
            step=5,
            prefix="NTL > ",
            suffix=" W·cm⁻²·sr⁻¹",
            pixels_per_step=3,
        )
    )
    return (threshold_slider,)


@app.cell(hide_code=True)
def viirs_threshold_chart(COUNTRY_COLORS, alt, mo, threshold_slider, train_df):
    _t = threshold_slider.value["amount"]
    _col = f"viirs_ntl_frac_gt_{int(_t)}"
    _col = _col if _col in train_df.columns else "viirs_ntl_frac_gt_25"

    _chart = (
        alt.Chart(train_df)
        .mark_circle(size=60, opacity=0.6)
        .encode(
            alt.X(
                f"{_col}:Q",
                title=f"Fraction of pixels with NTL > {int(_t)} W·cm^2·sr",
            ),
            alt.Y("log_cost:Q", title="log(Construction cost per m²)"),
            alt.Color("country:N", scale=COUNTRY_COLORS, legend=alt.Legend(orient="top-left", title=None)),
            tooltip=[
                alt.Tooltip("geolocation_name:N", title="Location"),
                alt.Tooltip("country:N"),
                alt.Tooltip("year:O"),
                alt.Tooltip(f"{_col}:Q", title="Bright pixel fraction", format=".3f"),
                alt.Tooltip("construction_cost_per_m2_usd:Q", title="Cost", format=",.0f"),
            ],
        )
        .properties(width=560, height=340)
    )

    mo.vstack([
        mo.md("## How Bright?"),
        mo.md(
            f"When does a pixel value become bright enough to count as a bright pixel? "
            f"Use this slider to find out: **{threshold_slider}**. "
            "Higher thresholds should be better at finding just the bright urban cores; "
            "while lower thresholds shoudl equal broader/wider human activity."
        ),
        _chart,
    ])
    return


@app.cell(hide_code=True)
def s2_spectral_indices(COUNTRY_COLORS, alt, mo, train_df):
    _ndvi_box = (
        alt.Chart(train_df)
        .mark_boxplot(extent="min-max", size=40)
        .encode(
            alt.X("country:N", title=None),
            alt.Y("s2_ndvi_mean:Q", title="Mean NDVI"),
            alt.Color("country:N", scale=COUNTRY_COLORS, legend=None),
        )
        .properties(width=180, height=260, title="NDVI (vegetation)")
    )

    _ndbi_box = (
        alt.Chart(train_df)
        .mark_boxplot(extent="min-max", size=40)
        .encode(
            alt.X("country:N", title=None),
            alt.Y("s2_ndbi_mean:Q", title="Mean NDBI"),
            alt.Color("country:N", scale=COUNTRY_COLORS, legend=None),
        )
        .properties(width=180, height=260, title="NDBI (built-up)")
    )

    _builtup = (
        alt.Chart(train_df)
        .mark_circle(size=55, opacity=0.55)
        .encode(
            alt.X(
                "s2_builtup_ratio:Q",
                title="Built-up ratio (fraction of pixels with NDBI > NDVI)",
            ),
            alt.Y("log_cost:Q", title="log(Construction cost per m²)"),
            alt.Color("country:N", scale=COUNTRY_COLORS, legend=alt.Legend(orient="top-left", title=None)),
            tooltip=[
                alt.Tooltip("geolocation_name:N", title="Location"),
                alt.Tooltip("country:N"),
                alt.Tooltip("s2_builtup_ratio:Q", title="Built-up ratio", format=".2f"),
                alt.Tooltip("construction_cost_per_m2_usd:Q", title="Cost", format=",.0f"),
            ],
        )
        .properties(width=340, height=260, title="Built-up ratio vs cost")
    )

    _jp_ndvi = float(train_df[train_df["country"] == "Japan"]["s2_ndvi_mean"].median())
    _ph_ndvi = float(train_df[train_df["country"] == "Philippines"]["s2_ndvi_mean"].median())

    mo.vstack([
        mo.md("## Sentinel-2: Vegetation vs Urbanisation"),
        mo.md(
            "NDVI measures green vegetation coverage (more forest/agriculture if high), "
            "NDBI measures built-up surfaces (more concrete/steel if high), and "
            "`s2_builtup_ratio` becomes the fraction of pixels where NDBI > NDVI. "
        ),
        mo.hstack([_ndvi_box, _ndbi_box, _builtup], justify="start"),
        mo.callout(
            mo.md(
                f"Japan's median NDVI ({_jp_ndvi:.2f}) is lower than Philippines "
                f"({_ph_ndvi:.2f}) — Japanese locations skew to more urban. "
                "A higher built-up ratio correlates with higher costs, but the relationship "
                "is noisy. The VIIRS signal investigated earlier is clean in comparison."
            ),
            kind="info",
        ),
    ])
    return


@app.cell(hide_code=True)
def correlation_heatmap(alt, mo, np, pd, train_df):
    _feat_cols = [
        "log_gdp", "us_cpi", "straight_distance_to_capital_km",
        "developed_country", "landlocked", "access_to_airport",
        "access_to_port", "access_to_highway", "access_to_railway",
        "flood_risk_class", "log_viirs", "viirs_mean", "viirs_std",
        "viirs_p90", "viirs_p95", "viirs_bright_ratio_p75",
        "viirs_ntl_frac_gt_5", "viirs_ntl_frac_gt_10", "viirs_ntl_frac_gt_25",
        "viirs_ntl_frac_gt_50", "viirs_ntl_frac_gt_100",
        "s2_ndvi_mean", "s2_ndvi_std", "s2_ndbi_mean", "s2_ndbi_std",
        "s2_ndwi_mean", "s2_ndwi_std", "s2_builtup_ratio",
        "s2_ndbi_minus_ndvi_std",
        "s2_B4_mean", "s2_B8_mean", "s2_B11_mean", "s2_B12_mean",
    ]
    _feat_cols = [c for c in _feat_cols if c in train_df.columns]

    def _safe_corr(col, target):
        x = pd.to_numeric(col, errors="coerce").fillna(0).astype(float)
        with np.errstate(invalid="ignore", divide="ignore"):
            r = np.corrcoef(x, target)[0, 1]
        return float(0.0 if np.isnan(r) else r)

    _corr = pd.DataFrame({
        "feature": _feat_cols,
        "r": [_safe_corr(train_df[c], train_df["log_cost"]) for c in _feat_cols],
    })
    _corr["abs_r"] = _corr["r"].abs()
    _corr = _corr.sort_values("abs_r", ascending=False)

    _chart = (
        alt.Chart(_corr)
        .mark_bar()
        .encode(
            alt.X("r:Q", title="Pearson r with log(cost)", scale=alt.Scale(domain=[-0.8, 0.8])),
            alt.Y(
                "feature:N",
                sort=alt.EncodingSortField("abs_r", order="descending"),
                title=None,
            ),
            color=alt.condition(
                alt.datum.r > 0,
                alt.value("#1565C0"),
                alt.value("#E65100"),
            ),
            tooltip=[
                alt.Tooltip("feature:N"),
                alt.Tooltip("r:Q", format=".3f"),
            ],
        )
        .properties(width=500, height=500, title="Feature correlations with log(construction cost)")
    )

    _top5 = _corr.head(5)["feature"].tolist()

    mo.vstack([
        mo.md("## What Predicts Construction Cost?"),
        mo.md(
            "Pearson correlation with log(cost) across all 1,024 training rows. "
            "This is a univariate view (it doesn't get interactions), "
            "but does give a clean ranking of individual feature's importance."
        ),
        _chart,
        mo.callout(
            mo.md(
                f"Top 5 features by |r|: **{', '.join(f'`{f}`' for f in _top5)}**. "
                "VIIRS and macroeconomic features dominate; satellite spectral indices "
                "are meh."
            ),
            kind="success",
        ),
    ])
    return


@app.cell(hide_code=True)
def location_select(mo, train_df):
    _locations = sorted(train_df["geolocation_name"].unique().tolist())
    _default = next((l for l in _locations if "Tokyo" in l), _locations[0])
    location_select = mo.ui.dropdown(
        options=_locations,
        value=_default,
        label="Location",
    )
    return (location_select,)


@app.cell(hide_code=True)
def location_chart(alt, location_select, mo, train_df):
    _loc = location_select.value
    _loc_df = train_df[train_df["geolocation_name"] == _loc].sort_values("timestamp")
    _country = _loc_df["country"].iloc[0] if len(_loc_df) > 0 else "Japan"
    _color = "#1565C0" if _country == "Japan" else "#E65100"

    _cost_line = (
        alt.Chart(_loc_df)
        .mark_line(point=True, color=_color, strokeWidth=2)
        .encode(
            alt.X("timestamp:T", title="Quarter"),
            alt.Y("construction_cost_per_m2_usd:Q", title="Cost (USD/m²)"),
            tooltip=[
                alt.Tooltip("timestamp:T", title="Quarter", timeUnit="yearquarter"),
                alt.Tooltip("construction_cost_per_m2_usd:Q", title="Cost", format=",.0f"),
                alt.Tooltip("year:O"),
            ],
        )
        .properties(width=340, height=200, title=f"Construction cost — {_loc}")
    )

    _viirs_line = (
        alt.Chart(_loc_df)
        .mark_line(point=True, color=_color, strokeWidth=2)
        .encode(
            alt.X("timestamp:T", title="Quarter"),
            alt.Y("viirs_mean:Q", title="VIIRS mean radiance"),
            tooltip=[
                alt.Tooltip("timestamp:T", title="Quarter", timeUnit="yearquarter"),
                alt.Tooltip("viirs_mean:Q", title="VIIRS mean", format=".3f"),
                alt.Tooltip("year:O"),
            ],
        )
        .properties(width=340, height=200, title=f"VIIRS nighttime light — {_loc}")
    )

    _ndvi_line = (
        alt.Chart(_loc_df)
        .mark_line(point=True, color=_color, strokeWidth=2)
        .encode(
            alt.X("timestamp:T", title="Quarter"),
            alt.Y("s2_ndvi_mean:Q", title="Mean NDVI"),
            tooltip=[
                alt.Tooltip("timestamp:T", title="Quarter", timeUnit="yearquarter"),
                alt.Tooltip("s2_ndvi_mean:Q", title="NDVI mean", format=".3f"),
                alt.Tooltip("year:O"),
            ],
        )
        .properties(width=340, height=200, title=f"NDVI (vegetation) — {_loc}")
    )

    mo.vstack([
        mo.md("## Location Explorer"),
        mo.md(
            "How do signals evolve over time? "
            "Select a location to see how construction cost, nighttime light, and "
            "vegetation index have changed quarter-by-quarter. "
        ),
        location_select,
        mo.hstack([_cost_line, _viirs_line, _ndvi_line], justify="start"),
    ])
    return


@app.cell(hide_code=True)
def location_satellite_thumbnails(
    df,
    location_select,
    mo,
    read_s2_band_thumb,
    read_s2_rgb_thumb,
    read_viirs_thumb,
    resolve_tiff_path,
    s2_band_select,
    s2_band_to_index,
):

    loc = location_select.value
    loc_df = (
        df[df["geolocation_name"] == loc]
        .sort_values("timestamp")
        .reset_index(drop=True)
    )

    cards = []
    for _, row in loc_df.iterrows():
        ts = row["timestamp"]
        quarter = f"{ts.year}-Q{((ts.month - 1) // 3) + 1}"

        s2_path = resolve_tiff_path(row["split"], row["sentinel2_tiff_file_name"])
        v_path = resolve_tiff_path(row["split"], row["viirs_tiff_file_name"])

        if s2_path is None:
            s2_rgb_panel = mo.callout(mo.md("Sentinel-2 file not found."), kind="warn")
            s2_band_panel = mo.callout(mo.md("Sentinel-2 file not found."), kind="warn")
        else:
            try:
                rgb = read_s2_rgb_thumb(str(s2_path), 224)
                s2_rgb_panel = mo.image(rgb, width=260, caption=f"Sentinel-2 RGB ({s2_path.name})")
            except Exception as e:
                s2_rgb_panel = mo.callout(
                    mo.md(f"Sentinel-2 RGB read failed: `{type(e).__name__}: {e}`"),
                    kind="danger",
                )

            try:
                band_name = s2_band_select.value
                band_idx = s2_band_to_index[band_name]
                band = read_s2_band_thumb(str(s2_path), band_idx, 224)
                s2_band_panel = mo.image(
                    band,
                    width=260,
                    caption=f"Sentinel-2 {band_name} ({s2_path.name})",
                )
            except Exception as e:
                s2_band_panel = mo.callout(
                    mo.md(f"Sentinel-2 {s2_band_select.value} read failed: `{type(e).__name__}: {e}`"),
                    kind="danger",
                )

        try:
            if v_path is None:
                v_panel = mo.callout(mo.md("VIIRS file not found."), kind="warn")
            else:
                viirs = read_viirs_thumb(str(v_path), 224)
                v_panel = mo.image(viirs, width=260, caption=f"VIIRS ({v_path.name})")
        except Exception as e:
            v_panel = mo.callout(
                mo.md(f"VIIRS read failed: `{type(e).__name__}: {e}`"),
                kind="danger",
            )

        cards.append(
            mo.vstack([
                mo.md(f"**{quarter}** · split: `{row['split']}`"),
                mo.hstack([s2_rgb_panel, s2_band_panel, v_panel], justify="start"),
            ])
        )

    thumb_view = (
        mo.carousel(cards)
        if len(cards) > 1
        else (cards[0] if cards else mo.md("No rows for selected location."))
    )

    thumb_view
    return


@app.cell(hide_code=True)
def s2_band_select(mo, s2_bands):
    s2_band_select = mo.ui.dropdown(
        options=s2_bands,
        value="B5",
        label="Sentinel-2 band:",
    )
    s2_band_select
    return (s2_band_select,)


@app.cell(hide_code=True)
def satellite_thumbnail_helpers():

    from pathlib import Path as _Path
    from functools import lru_cache

    import numpy as _np
    try:
        import rasterio as _rasterio
        from rasterio.enums import Resampling as _Resampling
        _RASTERIO_AVAILABLE = True
    except ImportError:
        _RASTERIO_AVAILABLE = False

    s2_bands = ["B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B9", "B11", "B12"]
    s2_band_to_index = {band: idx for idx, band in enumerate(s2_bands, start=1)}


    def robust_scale(arr, p_low=2.0, p_high=98.0):
        arr = _np.asarray(arr, dtype="float32")
        mask = _np.isfinite(arr)
        out = _np.zeros_like(arr, dtype="float32")
        if not mask.any():
            return out

        vals = arr[mask]
        lo, hi = _np.percentile(vals, [p_low, p_high])
        if not _np.isfinite(lo) or not _np.isfinite(hi) or hi <= lo:
            lo = float(vals.min())
            hi = float(vals.max())
        den = max(hi - lo, 1e-6)
        out[mask] = _np.clip((arr[mask] - lo) / den, 0.0, 1.0)
        return out


    def resolve_tiff_path(split, filename):
        if split not in {"train", "eval"}:
            return None
        root = _Path("data/train_composite") if split == "train" else _Path("data/evaluation_composite")
        path = root / str(filename)
        return path if path.exists() else None


    def _read_with_retry(path_str, indexes, size):
        if not _RASTERIO_AVAILABLE:
            raise ImportError("rasterio not installed — install the 'eo' group to view thumbnails")
        with _rasterio.open(path_str) as ds:
            if isinstance(indexes, int):
                shape = (size, size)
            else:
                shape = (len(indexes), size, size)
            try:
                return ds.read(indexes, out_shape=shape, resampling=_Resampling.bilinear)
            except RuntimeError:
                return ds.read(indexes, out_shape=shape, resampling=_Resampling.nearest)


    @lru_cache(maxsize=512)
    def read_s2_rgb_thumb(path_str, size=224):
        rgb = _read_with_retry(path_str, [4, 3, 2], size)
        rgb = robust_scale(rgb)
        return _np.moveaxis(rgb, 0, -1)


    @lru_cache(maxsize=512)
    def read_s2_band_thumb(path_str, band_index, size=224):
        band = _read_with_retry(path_str, int(band_index), size)
        return robust_scale(band)


    @lru_cache(maxsize=512)
    def read_viirs_thumb(path_str, size=224):
        band = _read_with_retry(path_str, 1, size)
        return robust_scale(band)


    return (
        read_s2_band_thumb,
        read_s2_rgb_thumb,
        read_viirs_thumb,
        resolve_tiff_path,
        s2_band_to_index,
        s2_bands,
    )


@app.cell(hide_code=True)
def country_feature_comparison(mo, train_df):
    from wigglystuff import ParallelCoordinates as _ParallelCoords

    _feat_subset = [
        "country", "log_cost", "log_viirs", "viirs_std",
        "s2_ndvi_mean", "s2_ndbi_mean", "s2_builtup_ratio",
        "log_gdp", "us_cpi",
    ]
    _plot_df = train_df[[c for c in _feat_subset if c in train_df.columns]].copy()
    _plot_df = _plot_df.rename(columns={
        "log_cost": "log(cost)",
        "log_viirs": "log(VIIRS)",
        "viirs_std": "VIIRS std",
        "s2_ndvi_mean": "NDVI",
        "s2_ndbi_mean": "NDBI",
        "s2_builtup_ratio": "built-up",
        "log_gdp": "log(GDP)",
        "us_cpi": "CPI",
    })

    _pc = _ParallelCoords(
        data=_plot_df,
        color_by="country",
        color_map={"Japan": "#1565C0", "Philippines": "#E65100"},
        height=440,
    )

    mo.vstack([
        mo.md("## Comparing Features"),
        mo.md(
            "This is a parallel coordinates plot, showing above key features for all "
            "1024 training rows. Each line is one observation. "
            "**Drag to reorder axes. Brush on any axis to filter.** "
            "We see that Japan (blue) and Philippines (orange) occupy distinct regions "
            "of the feature space. The Philippines lines is narrower in VIIRS and cost, "
            "reflecting lower variance in economic density. "
        ),
        _pc,
    ])
    return


if __name__ == "__main__":
    app.run()
