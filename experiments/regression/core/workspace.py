from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


JOIN_KEYS = ["location_id", "timestamp", "split"]
DEAD_COLUMNS = [
    "access_to_airport",
    "access_to_port",
    "access_to_highway",
    "access_to_railway",
    "flood_risk_class",
    "developed_country",
    "landlocked",
]
DEFAULT_VIEW_ORDER = [
    "tabular_core",
    "tabular_sat",
    "tabular_core_plus_viirs_s2_products",
    "tabular_core_plus_implisat",
    "clay_pca",
    "satmae_pca",
    "tabular_core_plus_clay_cluster",
    "tabular_core_plus_satmae_cluster",
]
EMBEDDING_SOURCE_LABELS = {
    "clay": "CLAY",
    "satmae": "SatMAE",
}
DEFAULT_BASE_TABLE_PATH = Path("inferred") / "base_table.parquet"
DEFAULT_SATELLITE_FEATURES_PATH = Path("inferred") / "satellite_features.parquet"
DEFAULT_CLAY_EMBEDDINGS_PATH = Path("inferred") / "sentinel2_embeddings.parquet"
DEFAULT_SATMAE_EMBEDDINGS_PATH = Path("inferred") / "satmae_embeddings.parquet"
DEFAULT_IMPLISAT_FEATURES_PATH = Path("inferred") / "implisat_features.parquet"


@dataclass
class WorkspaceBundle:
    base: pd.DataFrame
    satellite: pd.DataFrame
    embedding_tables: dict[str, pd.DataFrame]
    full: pd.DataFrame
    train: pd.DataFrame
    eval: pd.DataFrame
    dead_columns: list[str]
    satellite_columns: list[str]
    embedding_columns_by_source: dict[str, list[str]]
    embedding_dimensions_by_source: dict[str, int]
    implisat_columns: list[str]
    feature_views: dict[str, dict[str, object]]


def _assert_unique_keys(frame: pd.DataFrame, keys: list[str], label: str) -> None:
    dup_count = int(frame.duplicated(keys).sum())
    if dup_count:
        raise ValueError(f"{label} has {dup_count} duplicated join keys")


def _expand_satmae_embeddings(frame: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    if frame["embedding"].isna().any():
        missing = int(frame["embedding"].isna().sum())
        raise ValueError(f"satmae_embeddings has {missing} missing embedding rows")

    lengths = frame["embedding"].map(len)
    unique_lengths = sorted({int(length) for length in lengths.unique()})
    if len(unique_lengths) != 1:
        raise ValueError(
            "SatMAE embeddings must all have the same length, got "
            f"{unique_lengths}"
        )

    width = unique_lengths[0]
    matrix = np.vstack(frame["embedding"].map(lambda x: np.asarray(x, dtype=float)).to_numpy())
    columns = [f"satmae_embedding_{idx:04d}" for idx in range(width)]
    expanded = pd.DataFrame(matrix, columns=columns, index=frame.index)
    normalized = pd.concat(
        [frame[["location_id", "timestamp"]].reset_index(drop=True), expanded.reset_index(drop=True)],
        axis=1,
    )
    return normalized, columns


def _normalize_clay_embeddings(frame: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    columns = [column for column in frame.columns if column.startswith("clay_embedding_")]
    if not columns:
        raise ValueError("No CLAY embedding columns were found")
    return frame[JOIN_KEYS + columns].copy(), columns


def _load_embedding_sources(
    *,
    clay_embeddings_path: Path,
    satmae_embeddings_path: Path,
) -> tuple[dict[str, pd.DataFrame], dict[str, list[str]], dict[str, int]]:
    clay = pd.read_parquet(clay_embeddings_path).copy()
    satmae_raw = pd.read_parquet(satmae_embeddings_path).copy()

    _assert_unique_keys(clay, JOIN_KEYS, "sentinel2_embeddings")
    _assert_unique_keys(satmae_raw, ["location_id", "timestamp"], "satmae_embeddings")

    clay_normalized, clay_columns = _normalize_clay_embeddings(clay)
    satmae_normalized, satmae_columns = _expand_satmae_embeddings(satmae_raw)

    embedding_tables = {
        "clay": clay_normalized,
        "satmae": satmae_normalized,
    }
    embedding_columns_by_source = {
        "clay": clay_columns,
        "satmae": satmae_columns,
    }
    embedding_dimensions_by_source = {
        source: len(columns)
        for source, columns in embedding_columns_by_source.items()
    }
    return embedding_tables, embedding_columns_by_source, embedding_dimensions_by_source


def _load_implisat_features(path: Path) -> tuple[pd.DataFrame, list[str]]:
    frame = pd.read_parquet(path).copy()
    if "location_id" not in frame.columns:
        raise ValueError("implisat_features parquet is missing 'location_id'")
    columns = [column for column in frame.columns if column.startswith("inr_psnr_")]
    if not columns:
        raise ValueError("No ImpliSat feature columns (inr_psnr_*) were found")
    _assert_unique_keys(frame, ["location_id"], "implisat_features")
    return frame[["location_id", *columns]], columns


def _tabular_core_columns(base: pd.DataFrame) -> list[str]:
    excluded = {
        "location_id",
        "timestamp",
        "split",
        "data_id",
        "sentinel2_tiff_file_name",
        "viirs_tiff_file_name",
        "construction_cost_per_m2_usd",
        "log_target",
        "country_year",
    }
    return [column for column in base.columns if column not in excluded]


def _build_feature_views(
    *,
    tabular_core: list[str],
    satellite_columns: list[str],
    embedding_columns_by_source: dict[str, list[str]],
    implisat_columns: list[str],
) -> dict[str, dict[str, object]]:
    s2_product_column_names = {"s2_builtup_ratio", "s2_ndbi_minus_ndvi_std"}
    s2_product_prefixes = ("s2_ndvi_", "s2_ndbi_", "s2_ndwi_")
    viirs_plus_s2_product_columns = [
        column
        for column in satellite_columns
        if column.startswith("viirs_")
        or column.startswith(s2_product_prefixes)
        or column in s2_product_column_names
    ]
    feature_views = {
        "tabular_core": {
            "label": "Tabular Baseline",
            "kind": "tabular",
            "columns": tabular_core,
            "feature_count": len(tabular_core),
        },
        "tabular_sat": {
            "label": "Tabular + Engineered Satellite",
            "kind": "tabular",
            "columns": tabular_core + satellite_columns,
            "feature_count": len(tabular_core) + len(satellite_columns),
        },
        "tabular_core_plus_viirs_s2_products": {
            "label": "Tabular + VIIRS + S2 Products",
            "kind": "tabular",
            "columns": tabular_core + viirs_plus_s2_product_columns,
            "feature_count": len(tabular_core) + len(viirs_plus_s2_product_columns),
        },
        "tabular_core_plus_implisat": {
            "label": "Tabular + ImpliSat PSNR",
            "kind": "tabular",
            "columns": tabular_core + implisat_columns,
            "feature_count": len(tabular_core) + len(implisat_columns),
        },
    }

    for source, label in EMBEDDING_SOURCE_LABELS.items():
        embedding_columns = embedding_columns_by_source[source]
        feature_views[f"{source}_pca"] = {
            "label": f"{label} Embeddings",
            "kind": "embedding",
            "columns": embedding_columns,
            "embedding_source": source,
            "feature_count": len(embedding_columns),
        }
        feature_views[f"tabular_core_plus_{source}_cluster"] = {
            "label": f"Tabular + {label} EVoC Cluster",
            "kind": "cluster",
            "tabular_columns": tabular_core,
            "embedding_columns": embedding_columns,
            "embedding_source": source,
            "feature_count": len(tabular_core) + 1,
        }
    return feature_views


def load_workspace_bundle(
    *,
    base_path: Path,
    satellite_path: Path,
    clay_embeddings_path: Path,
    satmae_embeddings_path: Path,
    implisat_features_path: Path = DEFAULT_IMPLISAT_FEATURES_PATH,
) -> WorkspaceBundle:
    base = pd.read_parquet(base_path).copy()
    satellite = pd.read_parquet(satellite_path).copy()

    _assert_unique_keys(base, JOIN_KEYS, "base_table")
    _assert_unique_keys(satellite, JOIN_KEYS, "satellite_features")

    embedding_tables, embedding_columns_by_source, embedding_dimensions_by_source = (
        _load_embedding_sources(
            clay_embeddings_path=clay_embeddings_path,
            satmae_embeddings_path=satmae_embeddings_path,
        )
    )
    implisat_frame, implisat_columns = _load_implisat_features(implisat_features_path)

    dead_columns = [
        column
        for column in DEAD_COLUMNS
        if column in base.columns and base[column].isna().all()
    ]
    base = base.drop(columns=dead_columns)
    base["quarter"] = base["timestamp"].dt.quarter.astype("Int64").astype("string")
    base["is_2020"] = base["year"].eq(2020).astype(int)
    base["country_year"] = (
        base["country"].astype(str) + "_" + base["year"].astype(str)
    )
    base["log_target"] = np.where(
        base["construction_cost_per_m2_usd"].notna(),
        np.log1p(base["construction_cost_per_m2_usd"].clip(lower=0)),
        np.nan,
    )

    satellite_columns = [column for column in satellite.columns if column not in JOIN_KEYS]

    full = (
        base.merge(
            satellite[JOIN_KEYS + satellite_columns],
            on=JOIN_KEYS,
            how="left",
            validate="one_to_one",
        )
        .merge(
            embedding_tables["clay"],
            on=JOIN_KEYS,
            how="left",
            validate="one_to_one",
        )
        .merge(
            embedding_tables["satmae"],
            on=["location_id", "timestamp"],
            how="left",
            validate="many_to_one",
        )
        .merge(
            implisat_frame,
            on=["location_id"],
            how="left",
            validate="many_to_one",
        )
        .reset_index(drop=True)
    )
    train = full[full["split"] == "train"].reset_index(drop=True)
    eval_frame = full[full["split"] == "eval"].reset_index(drop=True)

    tabular_core = _tabular_core_columns(base)
    feature_views = _build_feature_views(
        tabular_core=tabular_core,
        satellite_columns=satellite_columns,
        embedding_columns_by_source=embedding_columns_by_source,
        implisat_columns=implisat_columns,
    )

    return WorkspaceBundle(
        base=base,
        satellite=satellite,
        embedding_tables=embedding_tables,
        full=full,
        train=train,
        eval=eval_frame,
        dead_columns=dead_columns,
        satellite_columns=satellite_columns,
        embedding_columns_by_source=embedding_columns_by_source,
        embedding_dimensions_by_source=embedding_dimensions_by_source,
        implisat_columns=implisat_columns,
        feature_views=feature_views,
    )
