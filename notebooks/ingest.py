# /// script
# [tool.marimo.opengraph]
# title = "Ingest And Feature Build"
# description = "Ingest competition tables, derive satellite features, and build the DuckDB workspace."
# ///

import marimo

__generated_with = "0.23.2"
app = marimo.App(width="medium")


@app.cell
def config():
    import marimo as mo
    from pathlib import Path

    DATA_DIR = Path("data")
    TRAIN_CSV = DATA_DIR / "train_tabular.csv"
    EVAL_CSV = DATA_DIR / "evaluation_tabular_no_target.csv"
    TRAIN_IMG_DIR = DATA_DIR / "train_composite"
    EVAL_IMG_DIR = DATA_DIR / "evaluation_composite"
    OUTPUT_DIR = Path("inferred")
    OUTPUT_DIR.mkdir(exist_ok=True)

    BASE_TABLE_PATH = OUTPUT_DIR / "base_table.parquet"
    SAT_FEATURES_PATH = OUTPUT_DIR / "satellite_features.parquet"
    WORKSPACE_DB_PATH = OUTPUT_DIR / "workspace.duckdb"

    VIIRS_THRESHOLDS = [5, 10, 25, 50, 100]

    S2_BAND_NAMES = ["B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B9", "B11", "B12"]

    BOOL_COLUMNS = [
        "developed_country", "landlocked", "access_to_airport",
        "access_to_port", "access_to_highway", "access_to_railway",
        "flood_risk_class",
    ]

    CATEGORICAL_COLUMNS = [
        "region_economic_classification", "koppen_climate_zone",
        "seismic_hazard_zone", "tropical_cyclone_wind_risk",
        "tornadoes_wind_risk",
    ]

    NUMERIC_COLUMNS = [
        "deflated_gdp_usd", "us_cpi", "straight_distance_to_capital_km",
    ]

    mo.md(
        f"**Config loaded**\n\n"
        f"- Train CSV: `{TRAIN_CSV}`\n"
        f"- Eval CSV: `{EVAL_CSV}`\n"
        f"- Output dir: `{OUTPUT_DIR}`\n"
        f"- S2 bands: {len(S2_BAND_NAMES)}, VIIRS thresholds: {VIIRS_THRESHOLDS}"
    )
    return (
        BASE_TABLE_PATH,
        BOOL_COLUMNS,
        CATEGORICAL_COLUMNS,
        EVAL_CSV,
        EVAL_IMG_DIR,
        NUMERIC_COLUMNS,
        Path,
        S2_BAND_NAMES,
        SAT_FEATURES_PATH,
        TRAIN_CSV,
        TRAIN_IMG_DIR,
        VIIRS_THRESHOLDS,
        WORKSPACE_DB_PATH,
        mo,
    )


@app.cell(hide_code=True)
def csv_ingest(
    BOOL_COLUMNS,
    CATEGORICAL_COLUMNS,
    EVAL_CSV,
    NUMERIC_COLUMNS,
    TRAIN_CSV,
    mo,
):
    import duckdb
    import pandas as pd

    train_df = duckdb.sql(f"SELECT * FROM read_csv_auto('{TRAIN_CSV}')").df()
    train_df["split"] = "train"

    eval_df = duckdb.sql(f"SELECT * FROM read_csv_auto('{EVAL_CSV}')").df()
    eval_df["split"] = "eval"
    eval_df["construction_cost_per_m2_usd"] = float("nan")

    raw_df = pd.concat([train_df, eval_df], ignore_index=True)

    def normalize_bool_like(series: pd.Series, column_name: str) -> pd.Series:
        normalized = series.astype("string").str.strip().str.lower()
        mapped = normalized.map(
            {
                "yes": 1,
                "no": 0,
                "true": 1,
                "false": 0,
                "1": 1,
                "0": 0,
            }
        )
        mapped = mapped.where(series.notna(), pd.NA)
        unknown_mask = series.notna() & mapped.isna()
        if unknown_mask.any():
            unknown_values = sorted(
                {
                    str(value).strip()
                    for value in series[unknown_mask].dropna().unique().tolist()
                }
            )
            raise ValueError(
                f"Unexpected boolean values in {column_name}: {unknown_values}"
            )
        return mapped.astype("Int64")

    # Normalize boolean-like columns to nullable integer 1/0.
    for col in BOOL_COLUMNS:
        raw_df[col] = normalize_bool_like(raw_df[col], col)

    # Enforce categorical columns as string
    for col in CATEGORICAL_COLUMNS:
        raw_df[col] = raw_df[col].astype("string")

    def add_ordinal_level_column(
        frame: pd.DataFrame,
        source_column: str,
        target_column: str,
        mapping: dict[str, int],
    ) -> None:
        normalized = frame[source_column].astype("string").str.strip().str.lower()
        mapped = normalized.map(mapping)
        mapped = mapped.where(frame[source_column].notna(), pd.NA)
        unknown_mask = frame[source_column].notna() & mapped.isna()
        if unknown_mask.any():
            unknown_values = sorted(
                {
                    str(value).strip()
                    for value in frame.loc[unknown_mask, source_column].dropna().unique().tolist()
                }
            )
            raise ValueError(
                f"Unexpected ordinal levels in {source_column}: {unknown_values}"
            )
        frame[target_column] = mapped.astype("Int64")

    add_ordinal_level_column(
        raw_df,
        "region_economic_classification",
        "region_economic_classification_level",
        {
            "low income": 1,
            "lower-middle income": 2,
            "upper-middle income": 3,
            "high income": 4,
        },
    )
    add_ordinal_level_column(
        raw_df,
        "seismic_hazard_zone",
        "seismic_hazard_zone_level",
        {
            "low": 1,
            "moderate": 2,
            "high": 3,
            "very high": 4,
        },
    )
    add_ordinal_level_column(
        raw_df,
        "tropical_cyclone_wind_risk",
        "tropical_cyclone_wind_risk_level",
        {
            "very low": 1,
            "low": 2,
            "moderate": 3,
            "high": 4,
            "very high": 5,
        },
    )
    add_ordinal_level_column(
        raw_df,
        "tornadoes_wind_risk",
        "tornadoes_wind_risk_level",
        {
            "very low": 1,
            "low": 2,
            "moderate": 3,
            "high": 4,
            "very high": 5,
        },
    )

    # Enforce numeric columns as float64
    for col in NUMERIC_COLUMNS:
        raw_df[col] = raw_df[col].astype("float64")

    assert raw_df.shape[0] == 2048, f"Expected 2048 rows, got {raw_df.shape[0]}"

    mo.vstack([
        mo.md(f"**Combined:** {len(raw_df):,} rows, {raw_df.shape[1]} columns"),
        mo.ui.table(raw_df.head(5), label="Raw combined sample"),
    ])
    return pd, raw_df


@app.cell(hide_code=True)
def key_normalization(mo, raw_df):
    from notebook_utils import make_location_id, parse_quarter

    keyed_df = raw_df.copy()
    keyed_df["location_id"] = keyed_df.apply(
        lambda r: make_location_id(r["country"], r["geolocation_name"]), axis=1
    )
    keyed_df["timestamp"] = keyed_df["quarter_label"].map(parse_quarter)

    n_locs = keyed_df["location_id"].nunique()
    assert n_locs == 125, f"Expected 125 unique locations, got {n_locs}"
    dupes = keyed_df.duplicated(subset=["location_id", "timestamp"]).sum()
    assert dupes == 0, f"Found {dupes} duplicate (location_id, timestamp) pairs"

    mo.md(
        f"**Keys added:** {n_locs} unique locations, "
        f"{keyed_df['timestamp'].nunique()} unique timestamps "
    )
    return (keyed_df,)


@app.cell(hide_code=True)
def write_base_table(
    BASE_TABLE_PATH,
    BOOL_COLUMNS,
    CATEGORICAL_COLUMNS,
    NUMERIC_COLUMNS,
    keyed_df,
    mo,
):
    ID_COLS = ["location_id", "timestamp", "split", "data_id", "geolocation_name", "country"]
    ordinal_feature_cols = sorted(
        [column for column in keyed_df.columns if column.endswith("_level")]
    )
    FEATURE_COLS = (
        ["year"] + NUMERIC_COLUMNS + BOOL_COLUMNS + CATEGORICAL_COLUMNS + ordinal_feature_cols
    )
    META_COLS = ["sentinel2_tiff_file_name", "viirs_tiff_file_name"]
    TARGET_COLS = ["construction_cost_per_m2_usd"]

    base_df = keyed_df[ID_COLS + FEATURE_COLS + META_COLS + TARGET_COLS].copy()
    base_df = base_df.sort_values(["location_id", "timestamp"]).reset_index(drop=True)
    base_df.to_parquet(BASE_TABLE_PATH, index=False, engine="pyarrow")

    size_mb = BASE_TABLE_PATH.stat().st_size / 1024 / 1024

    mo.vstack([
        mo.md(f"**{BASE_TABLE_PATH} written:** {len(base_df):,} rows, {base_df.shape[1]} cols, {size_mb:.2f} MB"),
        mo.ui.table(base_df.head(3), label="base_table sample"),
    ])
    return (base_df,)


@app.cell(hide_code=True)
def satellite_discovery(EVAL_IMG_DIR, Path, TRAIN_IMG_DIR, base_df, mo):
    def resolve_img_dir(split: str) -> Path:
        return TRAIN_IMG_DIR if split == "train" else EVAL_IMG_DIR

    raster_index = base_df[["location_id", "timestamp", "split",
                             "sentinel2_tiff_file_name", "viirs_tiff_file_name"]].copy()
    raster_index["s2_path"] = raster_index.apply(
        lambda r: resolve_img_dir(r["split"]) / r["sentinel2_tiff_file_name"], axis=1
    )
    raster_index["viirs_path"] = raster_index.apply(
        lambda r: resolve_img_dir(r["split"]) / r["viirs_tiff_file_name"], axis=1
    )

    s2_ok = raster_index["s2_path"].apply(lambda p: p.exists()).all()
    viirs_ok = raster_index["viirs_path"].apply(lambda p: p.exists()).all()
    assert s2_ok, "Some Sentinel-2 files missing"
    assert viirs_ok, "Some VIIRS files missing"

    mo.md(
        f"**Satellite discovery:** {len(raster_index):,} rows mapped,"
        f" all {len(raster_index)} S2 files found,"
        f" all {len(raster_index)} VIIRS files found"
    )
    return (raster_index,)


@app.cell(hide_code=True)
def raster_helpers(mo):
    import numpy as np
    import rasterio


    def load_raster(path) -> np.ndarray:
        with rasterio.open(path) as src:
            return src.read().astype(np.float64)


    def _safe_index(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where((a + b) == 0, np.nan, (a - b) / (a + b))


    def extract_s2_features(data: np.ndarray, band_names: list) -> dict:
        assert data.shape[0] == 12
        features = {}
        band_idx = {name: i for i, name in enumerate(band_names)}

        # Per-band mean, std
        for name, idx in band_idx.items():
            band = data[idx].ravel()
            features[f"s2_{name}_mean"] = float(np.nanmean(band))
            features[f"s2_{name}_std"] = float(np.nanstd(band))

        # Spectral indices
        b3 = data[band_idx["B3"]]
        b4 = data[band_idx["B4"]]
        b8 = data[band_idx["B8"]]
        b11 = data[band_idx["B11"]]

        indices = {
            "ndvi": _safe_index(b8, b4),
            "ndbi": _safe_index(b11, b8),
            "ndwi": _safe_index(b3, b8),
        }

        for idx_name, arr in indices.items():
            flat = arr.ravel()
            features[f"s2_{idx_name}_mean"] = float(np.nanmean(flat))
            features[f"s2_{idx_name}_std"] = float(np.nanstd(flat))
            features[f"s2_{idx_name}_p50"] = float(np.nanpercentile(flat, 50))
            features[f"s2_{idx_name}_p95"] = float(np.nanpercentile(flat, 95))

        # Derived: builtup_ratio, ndbi_minus_ndvi_std
        ndbi = indices["ndbi"]
        ndvi = indices["ndvi"]
        valid = ~(np.isnan(ndbi) | np.isnan(ndvi))
        if valid.any():
            features["s2_builtup_ratio"] = float(np.nanmean((ndbi > ndvi)[valid]))
            features["s2_ndbi_minus_ndvi_std"] = float(np.nanstd((ndbi - ndvi)[valid]))
        else:
            features["s2_builtup_ratio"] = float("nan")
            features["s2_ndbi_minus_ndvi_std"] = float("nan")

        return features


    def extract_viirs_features(data: np.ndarray, thresholds: list) -> dict:
        assert data.shape[0] == 1
        flat = data[0].ravel()
        valid = flat[~np.isnan(flat)]
        n_valid = len(valid)

        features = {
            "viirs_mean": float(np.nanmean(flat)),
            "viirs_median": float(np.nanmedian(flat)),
            "viirs_std": float(np.nanstd(flat)),
            "viirs_p90": float(np.nanpercentile(flat, 90)),
            "viirs_p95": float(np.nanpercentile(flat, 95)),
        }

        for t in thresholds:
            frac = float((valid > t).sum() / n_valid) if n_valid > 0 else float("nan")
            features[f"viirs_ntl_frac_gt_{t}"] = frac

        if n_valid > 0:
            p75 = float(np.percentile(valid, 75))
            features["viirs_bright_ratio_p75"] = float((valid > p75).sum() / n_valid)
        else:
            features["viirs_bright_ratio_p75"] = float("nan")

        return features


    mo.md(
        "**Raster helpers defined:** "
        "`load_raster`, `extract_s2_features` (38 features), "
        "`extract_viirs_features` (11 features)"
    )
    return extract_s2_features, extract_viirs_features, load_raster


@app.cell(hide_code=True)
def s2_extraction(
    S2_BAND_NAMES,
    extract_s2_features,
    load_raster,
    mo,
    pd,
    raster_index,
):
    from concurrent.futures import ThreadPoolExecutor, as_completed

    def _process_s2(row):
        data = load_raster(row.s2_path)
        feats = extract_s2_features(data, S2_BAND_NAMES)
        feats["location_id"] = row.location_id
        feats["timestamp"] = row.timestamp
        feats["split"] = row.split
        return feats

    _rows = list(raster_index.itertuples())
    _s2_records = [None] * len(_rows)

    with mo.status.progress_bar(total=len(_rows), title="Extracting Sentinel-2 features") as _bar:
        with ThreadPoolExecutor(max_workers=8) as _pool:
            _futures = {_pool.submit(_process_s2, r): i for i, r in enumerate(_rows)}
            for _fut in as_completed(_futures):
                _s2_records[_futures[_fut]] = _fut.result()
                _bar.update()

    s2_features_df = pd.DataFrame(_s2_records)

    mo.vstack([
        mo.md(f"**Sentinel-2 features:** {s2_features_df.shape[0]:,} rows, {s2_features_df.shape[1]} cols"),
        mo.ui.table(s2_features_df.head(3), label="S2 features sample"),
    ])
    return ThreadPoolExecutor, as_completed, s2_features_df


@app.cell(hide_code=True)
def viirs_extraction(
    ThreadPoolExecutor,
    VIIRS_THRESHOLDS,
    as_completed,
    extract_viirs_features,
    load_raster,
    mo,
    pd,
    raster_index,
):
    def _process_viirs(row):
        data = load_raster(row.viirs_path)
        feats = extract_viirs_features(data, VIIRS_THRESHOLDS)
        feats["location_id"] = row.location_id
        feats["timestamp"] = row.timestamp
        feats["split"] = row.split
        return feats

    _rows_v = list(raster_index.itertuples())
    _viirs_records = [None] * len(_rows_v)

    with mo.status.progress_bar(total=len(_rows_v), title="Extracting VIIRS features") as _bar_v:
        with ThreadPoolExecutor(max_workers=8) as _pool_v:
            _futs_v = {_pool_v.submit(_process_viirs, r): i for i, r in enumerate(_rows_v)}
            for _f in as_completed(_futs_v):
                _viirs_records[_futs_v[_f]] = _f.result()
                _bar_v.update()

    viirs_features_df = pd.DataFrame(_viirs_records)

    mo.vstack([
        mo.md(f"**VIIRS features:** {viirs_features_df.shape[0]:,} rows, {viirs_features_df.shape[1]} cols"),
        mo.ui.table(viirs_features_df.head(3), label="VIIRS features sample"),
    ])
    return (viirs_features_df,)


@app.cell(hide_code=True)
def write_satellite_features(
    SAT_FEATURES_PATH,
    mo,
    s2_features_df,
    viirs_features_df,
):
    sat_df = s2_features_df.merge(
        viirs_features_df,
        on=["location_id", "timestamp", "split"],
        how="outer",
        validate="1:1",
    )

    # Reorder columns: keys first, then Sentinel-2, then VIIRS
    _key_cols = ["location_id", "timestamp", "split"]
    _s2_cols = sorted([c for c in sat_df.columns if c.startswith("s2_")])
    _viirs_cols = sorted([c for c in sat_df.columns if c.startswith("viirs_")])
    sat_df = sat_df[_key_cols + _s2_cols + _viirs_cols]
    sat_df = sat_df.sort_values(["location_id", "timestamp"]).reset_index(drop=True)

    sat_df.to_parquet(SAT_FEATURES_PATH, index=False, engine="pyarrow")

    _size_mb = SAT_FEATURES_PATH.stat().st_size / 1024 / 1024
    mo.vstack([
        mo.md(
            f"**{SAT_FEATURES_PATH} written:** "
            f"{len(sat_df):,} rows, {sat_df.shape[1]} cols, {_size_mb:.2f} MB"
        ),
        mo.md(f"Feature columns ({len(_s2_cols) + len(_viirs_cols)}): `{_s2_cols + _viirs_cols}`"),
    ])
    return (sat_df,)


@app.cell(hide_code=True)
def validation(base_df, mo, sat_df):
    _checks = []

    # Key coverage
    _merged = base_df[["location_id", "timestamp"]].merge(
        sat_df[["location_id", "timestamp"]],
        how="left",
        indicator=True,
    )
    _missing = (_merged["_merge"] != "both").sum()
    _checks.append(("Key coverage (base -> sat)", _missing == 0, f"{_missing} unmatched rows"))

    # Duplicate keys in satellite features
    _dup_sat = sat_df.duplicated(subset=["location_id", "timestamp"]).sum()
    _checks.append(("No duplicate keys in sat_df", _dup_sat == 0, f"{_dup_sat} duplicates"))

    # No all-NaN feature columns
    _feat_cols = [c for c in sat_df.columns if c.startswith("s2_") or c.startswith("viirs_")]
    _all_nan_cols = [c for c in _feat_cols if sat_df[c].isna().all()]
    _checks.append(("No all-NaN feature columns", len(_all_nan_cols) == 0, f"{_all_nan_cols}"))

    # NDVI/NDBI/NDWI stats inside [-1, 1]
    _idx_cols = [c for c in _feat_cols if any(x in c for x in ["ndvi", "ndbi", "ndwi"])]
    _out_of_range = []
    for _c in _idx_cols:
        _vals = sat_df[_c].dropna()
        if len(_vals) > 0 and (_vals.min() < -1.01 or _vals.max() > 1.01):
            _out_of_range.append(f"{_c}: [{_vals.min():.3f}, {_vals.max():.3f}]")
    _checks.append(("Index values in [-1, 1]", len(_out_of_range) == 0, f"{_out_of_range}"))

    # VIIRS fractions inside [0, 1]
    _frac_cols = [c for c in _feat_cols if "frac" in c or "ratio" in c]
    _frac_bad = []
    for _c in _frac_cols:
        _vals = sat_df[_c].dropna()
        if len(_vals) > 0 and (_vals.min() < -0.01 or _vals.max() > 1.01):
            _frac_bad.append(f"{_c}: [{_vals.min():.3f}, {_vals.max():.3f}]")
    _checks.append(("Fractions in [0, 1]", len(_frac_bad) == 0, f"{_frac_bad}"))

    # Row counts
    _checks.append(("base_table rows == 2048", len(base_df) == 2048, f"got {len(base_df)}"))
    _checks.append(("satellite_features rows == 2048", len(sat_df) == 2048, f"got {len(sat_df)}"))

    _items = []
    for _label, _ok, _detail in _checks:
        if _ok:
            _items.append(mo.callout(mo.md(f"**{_label}**"), kind="success"))
        else:
            _items.append(mo.callout(mo.md(f"**{_label}** -- {_detail}"), kind="danger"))

    mo.vstack(_items)
    return


@app.cell(hide_code=True)
def duckdb_workspace(
    BASE_TABLE_PATH,
    SAT_FEATURES_PATH,
    WORKSPACE_DB_PATH,
    mo,
):
    import duckdb as _ddb

    _con = _ddb.connect(str(WORKSPACE_DB_PATH))
    _con.execute(f"CREATE OR REPLACE VIEW base_table AS SELECT * FROM read_parquet('{BASE_TABLE_PATH}')")
    _con.execute(f"CREATE OR REPLACE VIEW satellite_features AS SELECT * FROM read_parquet('{SAT_FEATURES_PATH}')")

    _sample = _con.sql("""
        SELECT
            b.location_id,
            b.timestamp,
            b.country,
            b.geolocation_name,
            b.construction_cost_per_m2_usd,
            s.s2_ndvi_mean,
            s.viirs_mean
        FROM base_table b
        JOIN satellite_features s USING (location_id, timestamp)
        WHERE b.split = 'train'
        ORDER BY b.construction_cost_per_m2_usd DESC
        LIMIT 10
    """).df()
    _con.close()

    mo.vstack([
        mo.md(f"**DuckDB workspace written:** `{WORKSPACE_DB_PATH}`"),
        mo.ui.table(_sample, label="Top 10 by construction cost (joined)"),
    ])
    return


if __name__ == "__main__":
    app.run()
