# /// script
# [tool.marimo.opengraph]
# title = "CLAY Embeddings"
# description = "Generate CLAY Sentinel-2 embeddings and write them to Parquet."
# ///

import marimo

__generated_with = "0.23.2"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # CLAY embeddings from Sentinel-2 TIFFs

    This notebook builds a raster index from the tabular metadata, generates one CLAY embedding row per 12-band Sentinel-2 TIFF, and writes the result to a Parquet file.
    """)
    return


@app.cell(hide_code=True)
def config():
    import marimo as mo
    import os
    from pathlib import Path
    import duckdb

    TRAIN_IMG_DIR = Path("data") / "train_composite"
    EVAL_IMG_DIR = Path("data") / "evaluation_composite"

    OUTPUT_DIR = Path("inferred")
    OUTPUT_DIR.mkdir(exist_ok=True)
    ASSETS_DIR = OUTPUT_DIR / "assets"
    ASSETS_DIR.mkdir(exist_ok=True)

    BASE_TABLE_PATH = OUTPUT_DIR / "base_table.parquet"
    WORKSPACE_DB_PATH = OUTPUT_DIR / "workspace.duckdb"

    engine = duckdb.connect(WORKSPACE_DB_PATH, read_only=False)

    EMBEDDINGS_PATH = OUTPUT_DIR / "sentinel2_embeddings.parquet"
    CLAY_CHECKPOINT_PATH = Path(
        os.environ.get(
            "CLAY_CHECKPOINT_PATH",
            str(Path.home() / ".cache" / "clay" / "clay-v1.5.ckpt"),
        )
    )
    CLAY_METADATA_PATH = Path(
        os.environ.get("CLAY_METADATA_PATH", str(ASSETS_DIR / "clay_metadata.yaml"))
    )
    CLAY_CHECKPOINT_URL = (
        "https://huggingface.co/made-with-clay/Clay/resolve/main/v1.5/clay-v1.5.ckpt"
    )
    CLAY_METADATA_URL = (
        "https://raw.githubusercontent.com/Clay-foundation/model/v1.0.1/configs/metadata.yaml"
    )
    CLAY_SENSOR = "sentinel-2-l2a"
    CLAY_INPUT_SIZE = 256
    EMBEDDING_BATCH_SIZE = int(os.environ.get("CLAY_BATCH_SIZE", "8"))

    S2_BAND_NAMES = ["B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B9", "B11", "B12"]
    CLAY_S2_BAND_NAMES = ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12"]

    mo.md(
        f"**Config loaded**\n\n"
        f"- Base table parquet: `{BASE_TABLE_PATH}`\n"
        f"- DuckDB workspace: `{WORKSPACE_DB_PATH}`\n"
        f"- Train imagery dir: `{TRAIN_IMG_DIR}`\n"
        f"- Eval imagery dir: `{EVAL_IMG_DIR}`\n"
        f"- Embeddings parquet: `{EMBEDDINGS_PATH}`\n"
        f"- CLAY checkpoint: `{CLAY_CHECKPOINT_PATH}`\n"
        f"- CLAY metadata: `{CLAY_METADATA_PATH}`\n"
        f"- CLAY input size: `{CLAY_INPUT_SIZE}`\n"
        f"- Batch size: `{EMBEDDING_BATCH_SIZE}`"
    )
    return (
        ASSETS_DIR,
        CLAY_CHECKPOINT_PATH,
        CLAY_CHECKPOINT_URL,
        CLAY_INPUT_SIZE,
        CLAY_METADATA_PATH,
        CLAY_METADATA_URL,
        CLAY_S2_BAND_NAMES,
        CLAY_SENSOR,
        EMBEDDINGS_PATH,
        EMBEDDING_BATCH_SIZE,
        EVAL_IMG_DIR,
        Path,
        S2_BAND_NAMES,
        TRAIN_IMG_DIR,
        engine,
        mo,
    )


@app.cell(hide_code=True)
def _(engine, mo):
    base_table = mo.sql(
        f"""
        SELECT
            location_id,
            timestamp,
            split,
            country,
            geolocation_name,
            sentinel2_tiff_file_name
        FROM base_table
        ORDER BY location_id, timestamp
        """,
        engine=engine
    )
    return (base_table,)


@app.cell(hide_code=True)
def raster_index_cell(EVAL_IMG_DIR, Path, TRAIN_IMG_DIR, base_table, mo):
    def resolve_img_dir(split: str) -> Path:
        return TRAIN_IMG_DIR if split == "train" else EVAL_IMG_DIR

    columns = [
        "location_id",
        "timestamp",
        "split",
        "country",
        "geolocation_name",
        "sentinel2_tiff_file_name",
    ]
    if hasattr(base_table, "to_pandas"):
        raster_index = base_table.select(columns).to_pandas()
    else:
        raster_index = base_table[columns].copy()

    raster_index["s2_path"] = [
        resolve_img_dir(split) / filename
        for split, filename in zip(
            raster_index["split"],
            raster_index["sentinel2_tiff_file_name"],
            strict=False,
        )
    ]

    missing = raster_index.loc[~raster_index["s2_path"].map(lambda p: p.exists())]
    assert missing.empty, "Some Sentinel-2 TIFFs are missing"

    mo.vstack(
        [
            mo.md(f"**Raster index built:** {len(raster_index):,} rows"),
            mo.ui.table(
                raster_index[["location_id", "timestamp", "split", "sentinel2_tiff_file_name"]].head(5),
                label="Raster index sample",
            ),
        ]
    )
    return (raster_index,)


@app.cell(hide_code=True)
def clay_asset_helpers(ASSETS_DIR, CLAY_METADATA_URL, Path, mo):
    import textwrap as _textwrap
    import urllib.request as _urllib_request

    default_clay_metadata = _textwrap.dedent(
        """
        sentinel-2-l2a:
          gsd: 10.0
          rgb_indices: [2, 1, 0]
          bands:
            wavelength:
              B2: 0.490
              B3: 0.560
              B4: 0.665
              B5: 0.705
              B6: 0.740
              B7: 0.783
              B8: 0.842
              B8A: 0.865
              B11: 1.610
              B12: 2.190
        """
    ).strip() + "\n"

    def ensure_parent(path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)

    def download_file(url: str, destination: Path) -> Path:
        ensure_parent(destination)
        _urllib_request.urlretrieve(url, destination)
        return destination

    def ensure_clay_metadata(metadata_path: Path) -> Path:
        ensure_parent(metadata_path)
        if metadata_path.exists():
            return metadata_path
        try:
            return download_file(CLAY_METADATA_URL, metadata_path)
        except Exception:
            metadata_path.write_text(default_clay_metadata, encoding="utf-8")
            return metadata_path

    mo.md(
        f"**CLAY asset helpers ready** using `{ASSETS_DIR}` for cached metadata/checkpoints."
    )
    return download_file, ensure_clay_metadata


@app.cell(hide_code=True)
def clay_embedding_helpers(
    CLAY_INPUT_SIZE,
    CLAY_S2_BAND_NAMES,
    CLAY_SENSOR,
    S2_BAND_NAMES,
    mo,
):
    import numpy as _np
    import pandas as _pd
    import rasterio as _rasterio
    import torch as _torch
    from rasterio.enums import Resampling as _Resampling
    from rasterio.warp import transform as _transform

    band_index = {name: i for i, name in enumerate(S2_BAND_NAMES)}
    clay_band_indexes = [band_index[name] for name in CLAY_S2_BAND_NAMES]

    def cyclical_pair(value: float, period: float) -> _np.ndarray:
        angle = 2 * _np.pi * (value / period)
        return _np.array([_np.sin(angle), _np.cos(angle)], dtype=_np.float32)

    def timestamp_to_time_features(timestamp) -> _np.ndarray:
        ts = _pd.Timestamp(timestamp)
        iso_week = float(ts.isocalendar().week)
        hour = 12.0
        return _np.concatenate([cyclical_pair(iso_week, 52.0), cyclical_pair(hour, 24.0)])

    def latlon_to_features(lat: float, lon: float) -> _np.ndarray:
        lat_rad = _np.deg2rad(lat)
        lon_rad = _np.deg2rad(lon)
        return _np.array(
            [_np.sin(lat_rad), _np.cos(lat_rad), _np.sin(lon_rad), _np.cos(lon_rad)],
            dtype=_np.float32,
        )

    def prepare_clay_chip(path, input_size: int):
        with _rasterio.open(path) as src:
            if src.count < len(S2_BAND_NAMES):
                raise ValueError(
                    f"Expected at least {len(S2_BAND_NAMES)} bands in {path}, got {src.count}"
                )
            data = src.read(
                out_shape=(src.count, input_size, input_size),
                resampling=_Resampling.bilinear,
            ).astype(_np.float32)
            bounds = src.bounds
            if src.crs is not None:
                lon, lat = _transform(
                    src.crs,
                    "EPSG:4326",
                    [(bounds.left + bounds.right) / 2],
                    [(bounds.bottom + bounds.top) / 2],
                )
                center_lat = float(lat[0])
                center_lon = float(lon[0])
            else:
                center_lat = 0.0
                center_lon = 0.0

        chip = data[clay_band_indexes]
        chip = _np.nan_to_num(chip, nan=0.0, posinf=0.0, neginf=0.0)
        chip = _np.clip(chip / 10000.0, 0.0, 1.0)
        return chip, latlon_to_features(center_lat, center_lon), _np.array(
            [center_lat, center_lon], dtype=_np.float32
        )

    def build_embedding_batch(rows_df, device, input_size: int):
        chips = []
        times = []
        latlons = []
        centers = []
        for row in rows_df.itertuples():
            chip, latlon_features, center = prepare_clay_chip(row.s2_path, input_size)
            chips.append(chip)
            times.append(timestamp_to_time_features(row.timestamp))
            latlons.append(latlon_features)
            centers.append(center)

        datacube = {
            "pixels": _torch.from_numpy(_np.stack(chips)).to(device=device, dtype=_torch.float32),
            "time": _torch.from_numpy(_np.stack(times)).to(device=device, dtype=_torch.float32),
            "latlon": _torch.from_numpy(_np.stack(latlons)).to(device=device, dtype=_torch.float32),
            "platform": [CLAY_SENSOR] * len(chips),
        }
        return datacube, _np.stack(centers)

    def infer_embeddings(model, datacube):
        platform = CLAY_SENSOR
        waves = _torch.tensor(
            list(model.metadata[platform].bands.wavelength.values()),
            device=datacube["pixels"].device,
            dtype=_torch.float32,
        )
        gsd = _torch.tensor(
            float(model.metadata[platform].gsd),
            device=datacube["pixels"].device,
            dtype=_torch.float32,
        )

        encoder = model.model.encoder
        previous_mask_ratio = encoder.mask_ratio
        previous_shuffle = encoder.shuffle
        encoder.mask_ratio = 0.0
        encoder.shuffle = False
        try:
            encoded, _, _, _ = encoder(
                {
                    "pixels": datacube["pixels"],
                    "time": datacube["time"],
                    "latlon": datacube["latlon"],
                    "gsd": gsd,
                    "waves": waves,
                }
            )
            embeddings = model.model.proj(encoded[:, 0, :])
        finally:
            encoder.mask_ratio = previous_mask_ratio
            encoder.shuffle = previous_shuffle
        return embeddings

    def embedding_columns(dimension: int) -> list[str]:
        return [f"clay_embedding_{i:04d}" for i in range(dimension)]

    mo.md(
        f"**CLAY embedding helpers ready** for `{CLAY_SENSOR}` with "
        f"{len(CLAY_S2_BAND_NAMES)} selected bands and `{CLAY_INPUT_SIZE}x{CLAY_INPUT_SIZE}` chips."
    )
    return build_embedding_batch, embedding_columns, infer_embeddings


@app.cell(hide_code=True)
def clay_model_setup(
    CLAY_CHECKPOINT_PATH,
    CLAY_CHECKPOINT_URL,
    CLAY_METADATA_PATH,
    download_file,
    ensure_clay_metadata,
    mo,
):
    import torch as _torch_setup
    from claymodel.module import ClayMAEModule

    metadata_path = ensure_clay_metadata(CLAY_METADATA_PATH)
    checkpoint_path = CLAY_CHECKPOINT_PATH
    if not checkpoint_path.exists():
        try:
            download_file(CLAY_CHECKPOINT_URL, checkpoint_path)
        except Exception as exc:
            raise FileNotFoundError(
                "CLAY checkpoint not found and auto-download failed. "
                "Set CLAY_CHECKPOINT_PATH to a valid local checkpoint."
            ) from exc

    device = _torch_setup.device("cuda" if _torch_setup.cuda.is_available() else "cpu")
    model = ClayMAEModule.load_from_checkpoint(
        str(checkpoint_path),
        metadata_path=str(metadata_path),
        map_location=device,
    )
    model.eval()
    model.to(device)

    mo.md(
        f"**CLAY model ready** on `{device}` using checkpoint `{checkpoint_path}`."
    )
    return device, model


@app.cell(hide_code=True)
def clay_embedding_extraction(
    CLAY_INPUT_SIZE,
    EMBEDDINGS_PATH,
    EMBEDDING_BATCH_SIZE,
    build_embedding_batch,
    device,
    embedding_columns,
    infer_embeddings,
    mo,
    model,
    raster_index,
):
    import numpy as _np
    import pandas as _pd
    import torch as _torch_embed

    def summarize_embeddings(_embeddings_df):
        _embedding_dim = len(
            [col for col in _embeddings_df.columns if col.startswith("clay_embedding_")]
        )
        _size_mb = EMBEDDINGS_PATH.stat().st_size / 1024 / 1024
        return _embedding_dim, _size_mb

    rows_df = raster_index.copy()

    batches = []
    with mo.status.progress_bar(total=len(rows_df), title="Generating CLAY embeddings") as bar:
        for start in range(0, len(rows_df), EMBEDDING_BATCH_SIZE):
            batch_df = rows_df.iloc[start : start + EMBEDDING_BATCH_SIZE].copy()
            datacube, centers = build_embedding_batch(batch_df, device, CLAY_INPUT_SIZE)
            with _torch_embed.inference_mode():
                embedding_tensor = infer_embeddings(model, datacube)
            embedding_array = embedding_tensor.detach().cpu().numpy().astype(_np.float32)
            cols = embedding_columns(embedding_array.shape[1])
            chunk = batch_df[
                ["location_id", "timestamp", "split", "country", "geolocation_name", "sentinel2_tiff_file_name"]
            ].reset_index(drop=True)
            chunk["center_lat"] = centers[:, 0].astype(_np.float32)
            chunk["center_lon"] = centers[:, 1].astype(_np.float32)
            chunk = _pd.concat([chunk, _pd.DataFrame(embedding_array, columns=cols)], axis=1)
            batches.append(chunk)
            bar.update(len(batch_df))

    embeddings_df = _pd.concat(batches, ignore_index=True)
    embeddings_df = embeddings_df.sort_values(["location_id", "timestamp"]).reset_index(drop=True)
    embeddings_df.to_parquet(EMBEDDINGS_PATH, index=False, engine="pyarrow")

    extraction_embedding_dim, size_mb = summarize_embeddings(embeddings_df)
    mo.vstack(
        [
            mo.md(
                f"**{EMBEDDINGS_PATH} written:** "
                f"{len(embeddings_df):,} rows, {embeddings_df.shape[1]} cols, {size_mb:.2f} MB"
            ),
            mo.md(f"Embedding dimension: `{extraction_embedding_dim}`"),
            mo.ui.table(embeddings_df.iloc[:3, : min(10, embeddings_df.shape[1])], label="Embeddings sample"),
        ]
    )
    return (embeddings_df,)


@app.cell(hide_code=True)
def validation(embeddings_df, mo, raster_index):
    def embedding_dimension(_embeddings_df):
        _embedding_cols = [
            col for col in _embeddings_df.columns if col.startswith("clay_embedding_")
        ]
        return _embedding_cols, _embeddings_df[_embedding_cols].shape[1] if _embedding_cols else 0

    checks = []

    merged_embeddings = raster_index[["location_id", "timestamp"]].merge(
        embeddings_df[["location_id", "timestamp"]],
        how="left",
        indicator=True,
    )
    missing_embeddings = (merged_embeddings["_merge"] != "both").sum()
    checks.append(
        (
            "Key coverage (raster index -> embeddings)",
            missing_embeddings == 0,
            f"{missing_embeddings} unmatched rows",
        )
    )

    dup_embeddings = embeddings_df.duplicated(subset=["location_id", "timestamp"]).sum()
    checks.append(
        ("No duplicate keys in embeddings_df", dup_embeddings == 0, f"{dup_embeddings} duplicates")
    )

    embedding_cols, validation_embedding_dim = embedding_dimension(embeddings_df)
    all_nan_embedding_cols = [c for c in embedding_cols if embeddings_df[c].isna().all()]
    checks.append(
        (
            "No all-NaN embedding columns",
            len(all_nan_embedding_cols) == 0,
            f"{all_nan_embedding_cols[:5]}",
        )
    )

    if embedding_cols:
        checks.append(
            (
                "Embedding dimension > 0",
                validation_embedding_dim > 0,
                f"got {validation_embedding_dim}",
            )
        )

    checks.append(
        (
            "embedding rows == expected",
            len(embeddings_df) == len(raster_index),
            f"got {len(embeddings_df)} expected {len(raster_index)}",
        )
    )

    items = []
    for label, ok, detail in checks:
        if ok:
            items.append(mo.callout(mo.md(f"**{label}**"), kind="success"))
        else:
            items.append(mo.callout(mo.md(f"**{label}** -- {detail}"), kind="danger"))

    mo.vstack(items)
    return


if __name__ == "__main__":
    app.run()
