# /// script
# [tool.marimo.opengraph]
# title = "Embedding Geometry Explorer"
# description = "Inspect CLAY and SatMAE embedding geometry on the training split."
# ///

import marimo

__generated_with = "0.23.3"
app = marimo.App(width="full", auto_download=["html"])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Embedding Geometry Explorer

    Inspect embedding geometry on the training split for either:
    - `CLAY` (`inferred/sentinel2_embeddings.parquet`)
    - `SatMAE` (`inferred/satmae_embeddings.parquet`)

    This notebook is independent from benchmark/model results.
    """)
    return


@app.cell(hide_code=True)
def init():
    import altair as alt
    from dataclasses import dataclass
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

    from experiments.regression.core import EVoCClusterFeaturizer

    JOIN_KEYS = ["location_id", "timestamp", "split"]
    BASE_TABLE_PATH = Path("inferred/base_table.parquet")
    CLAY_EMBEDDINGS_PATH = Path("inferred/sentinel2_embeddings.parquet")
    SATMAE_EMBEDDINGS_PATH = Path("inferred/satmae_embeddings.parquet")
    OUTPUT_DIR = Path("inferred")
    DEFAULT_SEED = 42

    @dataclass
    class EmbeddingGeometryBundle:
        embedding_source: str
        train: pd.DataFrame
        embedding_matrix: np.ndarray
        embedding_dim: int

    def _assert_unique_keys(frame, label):
        dup_count = int(frame.duplicated(JOIN_KEYS).sum())
        if dup_count:
            raise ValueError(f"{label} has {dup_count} duplicated join keys")

    def _load_clay_bundle(base, embeddings_path: Path):
        embeddings = pd.read_parquet(embeddings_path).copy()
        _assert_unique_keys(embeddings, "sentinel2_embeddings")

        embedding_columns = [
            column for column in embeddings.columns if column.startswith("clay_embedding_")
        ]
        full = (
            base.merge(
                embeddings[JOIN_KEYS + embedding_columns],
                on=JOIN_KEYS,
                how="left",
                validate="one_to_one",
            )
            .reset_index(drop=True)
        )
        train = full[full["split"] == "train"].reset_index(drop=True)
        matrix = train[embedding_columns].to_numpy(dtype=float)
        return EmbeddingGeometryBundle(
            embedding_source="clay",
            train=train,
            embedding_matrix=matrix,
            embedding_dim=int(matrix.shape[1]),
        )

    def _load_satmae_bundle(base, embeddings_path: Path):
        satmae = pd.read_parquet(embeddings_path).copy()
        if satmae.duplicated(subset=["location_id", "timestamp"]).any():
            dup_count = int(satmae.duplicated(subset=["location_id", "timestamp"]).sum())
            raise ValueError(
                f"satmae_embeddings has {dup_count} duplicated location_id/timestamp keys"
            )

        full = (
            base.merge(
                satmae[["location_id", "timestamp", "embedding"]],
                on=["location_id", "timestamp"],
                how="left",
                validate="many_to_one",
            )
            .reset_index(drop=True)
        )
        train = full[full["split"] == "train"].reset_index(drop=True)

        missing = int(train["embedding"].isna().sum())
        if missing:
            raise ValueError(f"SatMAE train rows missing embeddings: {missing}")

        matrix = np.vstack(
            train["embedding"].map(lambda x: np.asarray(x, dtype=float)).to_numpy()
        )
        return EmbeddingGeometryBundle(
            embedding_source="satmae",
            train=train,
            embedding_matrix=matrix,
            embedding_dim=int(matrix.shape[1]),
        )

    def load_embedding_geometry_bundle(
        *,
        embedding_source: str,
        base_path=BASE_TABLE_PATH,
        clay_embeddings_path=CLAY_EMBEDDINGS_PATH,
        satmae_embeddings_path=SATMAE_EMBEDDINGS_PATH,
    ):
        base = pd.read_parquet(base_path).copy()
        _assert_unique_keys(base, "base_table")

        if embedding_source == "clay":
            return _load_clay_bundle(base, clay_embeddings_path)
        if embedding_source == "satmae":
            return _load_satmae_bundle(base, satmae_embeddings_path)
        raise ValueError(f"Unknown embedding_source: {embedding_source}")

    def preview_embedding_map(bundle, *, seed=DEFAULT_SEED):
        import umap
        from sklearn.impute import SimpleImputer
        from sklearn.preprocessing import StandardScaler

        train = bundle.train.reset_index(drop=True)
        imputer = SimpleImputer(strategy="median")
        scaler = StandardScaler()
        scaled = scaler.fit_transform(imputer.fit_transform(bundle.embedding_matrix))
        reducer = umap.UMAP(
            n_neighbors=25,
            min_dist=0.15,
            # Parallel runs or deterministic runs with a warning?
            # random_state=seed,
        )
        coordinates = reducer.fit_transform(scaled)
        clusterer = EVoCClusterFeaturizer(random_state=seed, output_dir=OUTPUT_DIR)
        clusters = clusterer.fit_transform(bundle.embedding_matrix).ravel()
        return pd.DataFrame(
            {
                "row_id": train.index,
                "umap_1": coordinates[:, 0],
                "umap_2": coordinates[:, 1],
                "country": train["country"].to_numpy(),
                "year": train["year"].to_numpy(),
                "construction_cost_per_m2_usd": train[
                    "construction_cost_per_m2_usd"
                ].to_numpy(),
                "geolocation_name": train["geolocation_name"].to_numpy(),
                "evoc_cluster_preview": clusters,
            }
        )

    _ = alt.data_transformers.enable("vegafusion")
    return (
        DEFAULT_SEED,
        alt,
        load_embedding_geometry_bundle,
        mo,
        preview_embedding_map,
    )


@app.cell(hide_code=True)
def controls(DEFAULT_SEED, mo):
    embedding_source = mo.ui.dropdown(
        options={
            "CLAY": "clay",
            "SatMAE": "satmae",
        },
        value="CLAY",
        label="Embedding source",
    )
    seed = mo.ui.number(
        start=0,
        stop=10_000,
        step=1,
        value=DEFAULT_SEED,
        label="Random seed",
    )
    embedding_color = mo.ui.dropdown(
        options={
            "Country": "country",
            "Year": "year",
            "Construction cost": "construction_cost_per_m2_usd",
            "Preview EVoC cluster": "evoc_cluster_preview",
        },
        value="Country",
        label="UMAP color",
    )
    mo.hstack([embedding_source, seed, embedding_color], justify="start")
    return embedding_color, embedding_source, seed


@app.cell(hide_code=True)
def bundle_view(embedding_source, load_embedding_geometry_bundle, mo):
    try:
        bundle = load_embedding_geometry_bundle(
            embedding_source=embedding_source.value,
        )
        source_label = "CLAY" if bundle.embedding_source == "clay" else "SatMAE"
        mo.callout(
            mo.md(
                f"**Source:** {source_label}  \n"
                f"**Train rows:** {len(bundle.train):,}  \n"
                f"**Embedding dimensions:** {bundle.embedding_dim:,}"
            ),
            kind="info",
        )
    except Exception as exc:
        bundle = None
        mo.callout(
            mo.md(f"Could not load embeddings for `{embedding_source.value}`: `{exc}`"),
            kind="danger",
        )
    return (bundle,)


@app.cell(hide_code=True)
def chart(alt, bundle, embedding_color, mo, preview_embedding_map, seed):
    if bundle is None:
        mo.stop(
            True,
            mo.callout(mo.md("No embedding bundle available to visualize."), kind="info"),
        )

    embedding_map = preview_embedding_map(bundle, seed=int(seed.value))
    color_field = embedding_color.value
    if color_field in {"country", "evoc_cluster_preview"}:
        color = alt.Color(f"{color_field}:N", title=color_field.replace("_", " "))
    else:
        color = alt.Color(f"{color_field}:Q", title=color_field.replace("_", " "))

    chart = (
        alt.Chart(embedding_map)
        .mark_circle(size=65, opacity=0.85)
        .encode(
            alt.X("umap_1:Q", title="UMAP-1"),
            alt.Y("umap_2:Q", title="UMAP-2"),
            color,
            tooltip=[
                "geolocation_name:N",
                "country:N",
                "year:O",
                alt.Tooltip("construction_cost_per_m2_usd:Q", format=",.0f"),
                "evoc_cluster_preview:N",
            ],
        )
        .properties(
            width=760,
            height=420,
            title=f"{'CLAY' if bundle.embedding_source == 'clay' else 'SatMAE'} embedding map colored by {color_field.replace('_', ' ')}",
        )
    )

    mo.vstack(
        [
            mo.md(
                "UMAP is used here for inspection only. It helps answer whether embedding geometry aligns with country, year, and target magnitude."
            ),
            chart,
        ]
    )
    return


if __name__ == "__main__":
    app.run()
