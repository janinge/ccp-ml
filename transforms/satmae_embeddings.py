from __future__ import annotations

import argparse
import json
import math
import os
import tempfile
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Iterable

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file as load_safetensors_file
from timm.models.vision_transformer import Block, PatchEmbed
from tqdm.auto import tqdm

try:
    from huggingface_hub import hf_hub_download
except ImportError:  # pragma: no cover - handled at runtime with a clear error.
    hf_hub_download = None


RAW_S2_BAND_NAMES = [
    "B1",
    "B2",
    "B3",
    "B4",
    "B5",
    "B6",
    "B7",
    "B8",
    "B8A",
    "B9",
    "B11",
    "B12",
]
RAW_S2_BAND_INDEX = {name: index for index, name in enumerate(RAW_S2_BAND_NAMES)}
SATMAE_INPUT_BANDS = ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12"]
SATMAE_INPUT_INDEXES = [RAW_S2_BAND_INDEX[band_name] for band_name in SATMAE_INPUT_BANDS]

OUTPUT_SCHEMA = pa.schema(
    [
        pa.field("location_id", pa.string(), nullable=False),
        pa.field("timestamp", pa.timestamp("ns"), nullable=False),
        pa.field("embedding", pa.list_(pa.float32()), nullable=False),
    ]
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract SatMAE embeddings from Sentinel-2 TIFFs into a schema-stable Parquet file."
    )
    parser.add_argument(
        "--base-table-path",
        type=Path,
        default=Path("inferred") / "base_table.parquet",
        help="Parquet written by the ingest notebook.",
    )
    parser.add_argument(
        "--workspace-db-path",
        type=Path,
        default=Path("inferred") / "workspace.duckdb",
        help="DuckDB workspace written by the ingest notebook.",
    )
    parser.add_argument(
        "--train-img-dir",
        type=Path,
        default=Path("data") / "train_composite",
        help="Directory containing train Sentinel-2 TIFFs.",
    )
    parser.add_argument(
        "--eval-img-dir",
        type=Path,
        default=Path("data") / "evaluation_composite",
        help="Directory containing evaluation Sentinel-2 TIFFs.",
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=Path("inferred") / "satmae_embeddings.parquet",
        help="Destination Parquet file.",
    )
    parser.add_argument(
        "--stats-path",
        type=Path,
        default=Path("inferred") / "assets" / "satmae_band_stats.json",
        help="JSON cache for per-band dataset normalization statistics.",
    )
    parser.add_argument(
        "--model-id",
        default="MVRL/satmae-vitbase-multispec-pretrain",
        help="Hugging Face model repository ID.",
    )
    parser.add_argument(
        "--checkpoint-path",
        type=Path,
        default=None,
        help="Optional local path to a SatMAE safetensors checkpoint.",
    )
    parser.add_argument(
        "--config-path",
        type=Path,
        default=None,
        help="Optional local path to the checkpoint config JSON.",
    )
    parser.add_argument(
        "--image-size",
        type=int,
        default=224,
        help="Target chip size after resizing. The default follows the requested output contract.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="Embedding inference batch size.",
    )
    parser.add_argument(
        "--pooling",
        choices=("cls", "mean"),
        default="mean",
        help="Use the final CLS token or mean pooled patch tokens as the embedding.",
    )
    parser.add_argument(
        "--mode",
        choices=("per_timestamp", "temporal_stack"),
        default="per_timestamp",
        help=(
            "Mode A embeds each timestamp independently. "
            "Mode B groups timestamps by location and processes each temporal stack in timestamp order."
        ),
    )
    parser.add_argument(
        "--normalization",
        choices=("dataset", "imagenet_fallback"),
        default="dataset",
        help="Use dataset-derived per-band stats when available, otherwise an ImageNet-style fallback.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional row limit for smoke testing.",
    )
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="Do not hit Hugging Face; only use local checkpoint/config files or the existing HF cache.",
    )
    return parser.parse_args()


def set_determinism() -> None:
    torch.manual_seed(0)
    np.random.seed(0)
    torch.use_deterministic_algorithms(True, warn_only=True)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_1d_sincos_pos_embed(embed_dim: int, positions: np.ndarray) -> np.ndarray:
    if embed_dim % 2 != 0:
        raise ValueError(f"Expected an even embedding size, got {embed_dim}")
    omega = np.arange(embed_dim // 2, dtype=np.float64)
    omega /= embed_dim / 2.0
    omega = 1.0 / (10000**omega)
    out = np.outer(positions.reshape(-1), omega)
    return np.concatenate([np.sin(out), np.cos(out)], axis=1)


def get_2d_sincos_pos_embed(embed_dim: int, grid_size: int, cls_token: bool) -> np.ndarray:
    if embed_dim % 2 != 0:
        raise ValueError(f"Expected an even embedding size, got {embed_dim}")
    grid_h = np.arange(grid_size, dtype=np.float64)
    grid_w = np.arange(grid_size, dtype=np.float64)
    grid = np.meshgrid(grid_w, grid_h)
    grid = np.stack(grid, axis=0).reshape(2, 1, grid_size, grid_size)
    pos_embed_h = get_1d_sincos_pos_embed(embed_dim // 2, grid[0].reshape(-1))
    pos_embed_w = get_1d_sincos_pos_embed(embed_dim // 2, grid[1].reshape(-1))
    pos_embed = np.concatenate([pos_embed_h, pos_embed_w], axis=1)
    if cls_token:
        pos_embed = np.concatenate([np.zeros((1, embed_dim), dtype=np.float64), pos_embed], axis=0)
    return pos_embed


@dataclass(frozen=True)
class NormalizationStats:
    mean: np.ndarray
    std: np.ndarray

    def as_json(self) -> dict[str, object]:
        return {
            "bands": SATMAE_INPUT_BANDS,
            "mean": [float(x) for x in self.mean.tolist()],
            "std": [float(x) for x in self.std.tolist()],
        }

    @classmethod
    def from_json(cls, payload: dict[str, object]) -> "NormalizationStats":
        bands = payload.get("bands")
        if bands != SATMAE_INPUT_BANDS:
            raise ValueError(f"Expected stats for {SATMAE_INPUT_BANDS}, got {bands}")
        mean = np.asarray(payload["mean"], dtype=np.float32)
        std = np.asarray(payload["std"], dtype=np.float32)
        if mean.shape != (len(SATMAE_INPUT_BANDS),) or std.shape != (len(SATMAE_INPUT_BANDS),):
            raise ValueError("Unexpected stats shape in cached normalization JSON")
        return cls(mean=mean, std=np.clip(std, 1e-6, None))

    @classmethod
    def imagenet_fallback(cls) -> "NormalizationStats":
        mean = np.zeros(len(SATMAE_INPUT_BANDS), dtype=np.float32)
        std = np.ones(len(SATMAE_INPUT_BANDS), dtype=np.float32)

        fallback_map = {
            "B2": (0.485, 0.229),
            "B3": (0.456, 0.224),
            "B4": (0.406, 0.225),
            "B8": (0.5, 0.25),
            "B11": (0.5, 0.25),
            "B12": (0.5, 0.25),
        }
        for band_name, (band_mean, band_std) in fallback_map.items():
            index = SATMAE_INPUT_BANDS.index(band_name)
            mean[index] = band_mean
            std[index] = band_std
        return cls(mean=mean, std=std)


class DatasetLoader:
    def __init__(
        self,
        *,
        base_table_path: Path,
        workspace_db_path: Path,
        train_img_dir: Path,
        eval_img_dir: Path,
        image_size: int,
    ) -> None:
        self.base_table_path = base_table_path
        self.workspace_db_path = workspace_db_path
        self.train_img_dir = train_img_dir
        self.eval_img_dir = eval_img_dir
        self.image_size = image_size

    def load_parquet(self, limit: int | None = None) -> pd.DataFrame:
        columns = [
            "location_id",
            "timestamp",
            "split",
            "country",
            "geolocation_name",
            "sentinel2_tiff_file_name",
        ]

        if self.base_table_path.exists():
            metadata = pd.read_parquet(self.base_table_path, columns=columns)
        elif self.workspace_db_path.exists():
            with duckdb.connect(self.workspace_db_path, read_only=False) as connection:
                limit_sql = f"LIMIT {int(limit)}" if limit is not None else ""
                metadata = connection.execute(
                    f"""
                    SELECT
                        location_id,
                        timestamp,
                        split,
                        country,
                        geolocation_name,
                        sentinel2_tiff_file_name
                    FROM base_table
                    ORDER BY location_id, timestamp, split, sentinel2_tiff_file_name
                    {limit_sql}
                    """
                ).fetchdf()
        else:
            raise FileNotFoundError(
                f"Neither {self.base_table_path} nor {self.workspace_db_path} is available."
            )

        metadata["location_id"] = metadata["location_id"].astype("string").astype(str)
        metadata["timestamp"] = pd.to_datetime(metadata["timestamp"], utc=False).astype("datetime64[ns]")
        metadata["split"] = metadata["split"].astype("string").astype(str)
        metadata["s2_path"] = metadata.apply(self._resolve_s2_path, axis=1)
        metadata = metadata.sort_values(
            ["location_id", "timestamp", "split", "sentinel2_tiff_file_name"]
        ).reset_index(drop=True)
        if limit is not None:
            metadata = metadata.head(limit).reset_index(drop=True)
        return metadata

    def load_patch(self, row: pd.Series | object) -> np.ndarray:
        path = Path(getattr(row, "s2_path") if hasattr(row, "s2_path") else row["s2_path"])
        data = self._read_raster(path)
        if data.ndim != 3:
            raise ValueError(f"Expected a 3D raster at {path}, got shape {data.shape}")

        if data.shape[0] < len(RAW_S2_BAND_NAMES) and data.shape[-1] >= len(RAW_S2_BAND_NAMES):
            data = np.moveaxis(data, -1, 0)
        elif data.shape[0] < len(RAW_S2_BAND_NAMES):
            raise ValueError(
                f"Expected at least {len(RAW_S2_BAND_NAMES)} bands in {path}, got shape {data.shape}"
            )

        chip = data[SATMAE_INPUT_INDEXES].astype(np.float32, copy=False)
        chip = np.nan_to_num(chip, nan=0.0, posinf=0.0, neginf=0.0)
        chip = np.clip(chip / 10000.0, 0.0, 1.0)
        return self._resize_chip(chip)

    def compute_dataset_stats(self, metadata: pd.DataFrame) -> NormalizationStats:
        total_sum = np.zeros(len(SATMAE_INPUT_BANDS), dtype=np.float64)
        total_sumsq = np.zeros(len(SATMAE_INPUT_BANDS), dtype=np.float64)
        total_count = 0

        for row in tqdm(
            metadata.itertuples(index=False),
            total=len(metadata),
            desc="Computing normalization stats",
            unit="sample",
        ):
            chip = self.load_patch(row)
            flat = chip.reshape(chip.shape[0], -1)
            total_sum += flat.sum(axis=1)
            total_sumsq += np.square(flat, dtype=np.float64).sum(axis=1)
            total_count += flat.shape[1]

        if total_count == 0:
            raise RuntimeError("Cannot compute dataset stats with zero pixels.")

        mean = total_sum / total_count
        variance = np.maximum(total_sumsq / total_count - np.square(mean), 1e-12)
        std = np.sqrt(variance)
        return NormalizationStats(mean=mean.astype(np.float32), std=std.astype(np.float32))

    def count_missing_patches(self, metadata: pd.DataFrame) -> int:
        return int((~metadata["s2_path"].map(Path.exists)).sum())

    def _resolve_s2_path(self, row: pd.Series) -> Path:
        split = str(row["split"])
        if split == "train":
            base_dir = self.train_img_dir
        elif split == "eval":
            base_dir = self.eval_img_dir
        else:
            raise ValueError(f"Unexpected split {split!r}")
        return base_dir / str(row["sentinel2_tiff_file_name"])

    def _read_raster(self, path: Path) -> np.ndarray:
        try:
            import rasterio

            with rasterio.open(path) as src:
                return src.read().astype(np.float32)
        except ImportError:
            try:
                import tifffile

                return tifffile.imread(path).astype(np.float32)
            except ValueError as exc:
                raise RuntimeError(
                    "Reading TIFFs without rasterio requires tifffile+imagecodecs. "
                    "Install the repo's `eo` dependency group or add `imagecodecs`."
                ) from exc

    def _resize_chip(self, chip: np.ndarray) -> np.ndarray:
        if chip.shape[1] == self.image_size and chip.shape[2] == self.image_size:
            return chip.astype(np.float32, copy=False)

        tensor = torch.from_numpy(chip).unsqueeze(0)
        resized = F.interpolate(
            tensor,
            size=(self.image_size, self.image_size),
            mode="bilinear",
            align_corners=False,
        )
        return resized.squeeze(0).numpy().astype(np.float32)


class SatMAEGroupChannelEncoder(nn.Module):
    def __init__(
        self,
        *,
        img_size: int,
        patch_size: int,
        channel_groups: tuple[tuple[int, ...], ...],
        channel_embed: int,
        embed_dim: int,
        depth: int,
        num_heads: int,
        mlp_ratio: float,
    ) -> None:
        super().__init__()
        self.channel_groups = channel_groups
        self.patch_embed = nn.ModuleList(
            [PatchEmbed(img_size, patch_size, len(group), embed_dim) for group in channel_groups]
        )
        num_patches = self.patch_embed[0].num_patches
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(
            torch.zeros(1, num_patches + 1, embed_dim - channel_embed), requires_grad=False
        )
        self.channel_embed = nn.Parameter(
            torch.zeros(1, len(channel_groups), channel_embed), requires_grad=False
        )
        self.blocks = nn.ModuleList(
            [
                Block(
                    embed_dim,
                    num_heads,
                    mlp_ratio,
                    qkv_bias=True,
                    norm_layer=partial(nn.LayerNorm, eps=1e-6),
                )
                for _ in range(depth)
            ]
        )
        self.norm = nn.LayerNorm(embed_dim, eps=1e-6)
        self._initialize_fixed_embeddings()

    def _initialize_fixed_embeddings(self) -> None:
        pos_embed = get_2d_sincos_pos_embed(
            self.pos_embed.shape[-1],
            int(self.patch_embed[0].num_patches ** 0.5),
            cls_token=True,
        )
        channel_positions = np.arange(len(self.channel_groups), dtype=np.float64)
        channel_embed = get_1d_sincos_pos_embed(self.channel_embed.shape[-1], channel_positions)
        self.pos_embed.data.copy_(torch.from_numpy(pos_embed).float().unsqueeze(0))
        self.channel_embed.data.copy_(torch.from_numpy(channel_embed).float().unsqueeze(0))

    def forward_tokens(self, x: torch.Tensor) -> torch.Tensor:
        batch_size = x.shape[0]
        channel_embeddings = []
        for patch_embed, group in zip(self.patch_embed, self.channel_groups, strict=True):
            channel_embeddings.append(patch_embed(x[:, group, :, :]))

        tokens = torch.stack(channel_embeddings, dim=1)
        _, num_groups, num_patches, embed_dim = tokens.shape

        channel_embed = self.channel_embed.unsqueeze(2)
        pos_embed = self.pos_embed[:, 1:, :].unsqueeze(1)
        channel_embed = channel_embed.expand(-1, -1, pos_embed.shape[2], -1)
        pos_embed = pos_embed.expand(-1, channel_embed.shape[1], -1, -1)
        pos_channel = torch.cat((pos_embed, channel_embed), dim=-1)
        tokens = tokens + pos_channel
        tokens = tokens.view(batch_size, num_groups * num_patches, embed_dim)

        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        tokens = torch.cat((cls_tokens, tokens), dim=1)
        for block in self.blocks:
            tokens = block(tokens)
        return self.norm(tokens)


class SatMAEEmbedder:
    def __init__(
        self,
        *,
        model_id: str,
        image_size: int,
        pooling: str,
        checkpoint_path: Path | None,
        config_path: Path | None,
        local_files_only: bool,
        stats: NormalizationStats,
    ) -> None:
        self.model_id = model_id
        self.image_size = image_size
        self.pooling = pooling
        self.checkpoint_path = checkpoint_path
        self.config_path = config_path
        self.local_files_only = local_files_only
        self.stats = stats
        self.device = torch.device("cpu")
        self.model: SatMAEGroupChannelEncoder | None = None

    def load_model(self) -> None:
        config_path, checkpoint_path = self._resolve_model_files()
        with open(config_path, "r", encoding="utf-8") as handle:
            config = json.load(handle)
        if self.image_size % int(config["patch_size"]) != 0:
            raise ValueError(
                f"image_size={self.image_size} must be divisible by patch_size={config['patch_size']}"
            )

        model = SatMAEGroupChannelEncoder(
            img_size=self.image_size,
            patch_size=int(config["patch_size"]),
            channel_groups=tuple(tuple(group) for group in config["channel_groups"]),
            channel_embed=int(config["channel_embed"]),
            embed_dim=int(config["embed_dim"]),
            depth=int(config["depth"]),
            num_heads=int(config["num_heads"]),
            mlp_ratio=float(config["mlp_ratio"]),
        )

        state_dict = load_safetensors_file(str(checkpoint_path), device="cpu")
        filtered_state_dict = {}
        for key, value in state_dict.items():
            if key.startswith("decoder_") or key.startswith("mask_token"):
                continue
            if key == "pos_embed" and value.shape != model.pos_embed.shape:
                continue
            filtered_state_dict[key] = value

        missing_keys, unexpected_keys = model.load_state_dict(filtered_state_dict, strict=False)
        allowed_missing = {"pos_embed"}
        unexpected_encoder_keys = [key for key in unexpected_keys if not key.startswith("decoder_")]
        missing_encoder_keys = [key for key in missing_keys if key not in allowed_missing]
        if missing_encoder_keys or unexpected_encoder_keys:
            raise RuntimeError(
                "Failed to load SatMAE encoder weights cleanly. "
                f"Missing: {missing_encoder_keys}; unexpected: {unexpected_encoder_keys}"
            )

        model.eval()
        model.to(self.device)
        for parameter in model.parameters():
            parameter.requires_grad = False
        self.model = model

    def preprocess(self, chip: np.ndarray) -> torch.Tensor:
        if chip.shape != (len(SATMAE_INPUT_BANDS), self.image_size, self.image_size):
            raise ValueError(
                f"Expected chip shape {(len(SATMAE_INPUT_BANDS), self.image_size, self.image_size)}, "
                f"got {chip.shape}"
            )

        tensor = torch.from_numpy(chip).to(dtype=torch.float32, device=self.device)
        mean = torch.from_numpy(self.stats.mean).to(dtype=torch.float32, device=self.device)[:, None, None]
        std = torch.from_numpy(self.stats.std).to(dtype=torch.float32, device=self.device)[:, None, None]
        return (tensor - mean) / std

    def embed_batch(self, batch: torch.Tensor) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Model has not been loaded.")
        with torch.inference_mode():
            tokens = self.model.forward_tokens(batch)
            if self.pooling == "cls":
                embedding = tokens[:, 0, :]
            else:
                embedding = tokens[:, 1:, :].mean(dim=1)
        return embedding.cpu().numpy().astype(np.float32)

    def _resolve_model_files(self) -> tuple[Path, Path]:
        config_path = self.config_path
        checkpoint_path = self.checkpoint_path

        if config_path is None or checkpoint_path is None:
            if hf_hub_download is None:
                raise ImportError(
                    "huggingface_hub is required to download the SatMAE checkpoint. "
                    "Install it or pass local --config-path and --checkpoint-path values."
                )
            if config_path is None:
                config_path = Path(
                    hf_hub_download(
                        repo_id=self.model_id,
                        filename="config.json",
                        local_files_only=self.local_files_only,
                    )
                )
            if checkpoint_path is None:
                checkpoint_path = Path(
                    hf_hub_download(
                        repo_id=self.model_id,
                        filename="model.safetensors",
                        local_files_only=self.local_files_only,
                    )
                )

        if not config_path.exists():
            raise FileNotFoundError(f"SatMAE config not found: {config_path}")
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"SatMAE checkpoint not found: {checkpoint_path}")
        return config_path, checkpoint_path


class Pipeline:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.loader = DatasetLoader(
            base_table_path=args.base_table_path,
            workspace_db_path=args.workspace_db_path,
            train_img_dir=args.train_img_dir,
            eval_img_dir=args.eval_img_dir,
            image_size=args.image_size,
        )

    def run(self) -> None:
        set_determinism()
        metadata = self.loader.load_parquet(limit=self.args.limit)
        missing_patches = self.loader.count_missing_patches(metadata)
        print(f"samples discovered: {len(metadata)}")
        print(f"missing patches: {missing_patches}")
        if missing_patches:
            missing_rows = metadata.loc[~metadata["s2_path"].map(Path.exists), ["location_id", "timestamp", "s2_path"]]
            raise FileNotFoundError(f"Found missing Sentinel-2 patches:\n{missing_rows.head(10).to_string(index=False)}")

        stats = self._resolve_normalization_stats(metadata)
        embedder = SatMAEEmbedder(
            model_id=self.args.model_id,
            image_size=self.args.image_size,
            pooling=self.args.pooling,
            checkpoint_path=self.args.checkpoint_path,
            config_path=self.args.config_path,
            local_files_only=self.args.local_files_only,
            stats=stats,
        )
        embedder.load_model()

        self.args.output_path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            suffix=".parquet",
            prefix="satmae_embeddings_",
            dir=self.args.output_path.parent,
            delete=False,
        ) as handle:
            tmp_output_path = Path(handle.name)

        processed = 0
        embedding_dim: int | None = None
        sum_embeddings: np.ndarray | None = None
        sumsq_embeddings: np.ndarray | None = None
        n_embeddings = 0

        try:
            with pq.ParquetWriter(tmp_output_path, schema=OUTPUT_SCHEMA, compression="zstd") as writer:
                batch_iterator = self._iter_metadata_batches(metadata)
                total_batches = math.ceil(len(metadata) / self.args.batch_size)
                if self.args.mode == "per_timestamp":
                    progress_total = total_batches
                    progress_desc = "Generating embeddings"
                    progress_unit = "batch"
                else:
                    progress_total = metadata["location_id"].nunique()
                    progress_desc = "Generating temporal embeddings"
                    progress_unit = "location"

                for batch_df in tqdm(
                    batch_iterator,
                    total=progress_total,
                    desc=progress_desc,
                    unit=progress_unit,
                ):
                    batch_tensor = self._load_batch_tensor(batch_df, embedder)
                    batch_embeddings = embedder.embed_batch(batch_tensor)

                    if embedding_dim is None:
                        embedding_dim = int(batch_embeddings.shape[1])
                        sum_embeddings = np.zeros(embedding_dim, dtype=np.float64)
                        sumsq_embeddings = np.zeros(embedding_dim, dtype=np.float64)
                    elif batch_embeddings.shape[1] != embedding_dim:
                        raise RuntimeError(
                            f"Inconsistent embedding width: expected {embedding_dim}, got {batch_embeddings.shape[1]}"
                        )

                    if np.isnan(batch_embeddings).any():
                        raise RuntimeError("Encountered NaN values in SatMAE embeddings.")

                    sum_embeddings += batch_embeddings.sum(axis=0)
                    sumsq_embeddings += np.square(batch_embeddings, dtype=np.float64).sum(axis=0)
                    n_embeddings += batch_embeddings.shape[0]

                    table = pa.Table.from_arrays(
                        [
                            pa.array(batch_df["location_id"].astype(str).tolist(), type=pa.string()),
                            pa.array(batch_df["timestamp"].tolist(), type=pa.timestamp("ns")),
                            pa.array(batch_embeddings.tolist(), type=pa.list_(pa.float32())),
                        ],
                        schema=OUTPUT_SCHEMA,
                    )
                    writer.write_table(table)
                    processed += len(batch_df)

            if processed != len(metadata):
                raise RuntimeError(f"Processed {processed} rows but expected {len(metadata)}")
            if n_embeddings == 0 or embedding_dim is None or sum_embeddings is None or sumsq_embeddings is None:
                raise RuntimeError("No embeddings were generated.")

            variance = np.maximum(sumsq_embeddings / n_embeddings - np.square(sum_embeddings / n_embeddings), 0.0)
            if not np.any(variance > 0):
                raise RuntimeError("Embedding variance is zero across the full output.")

            os.replace(tmp_output_path, self.args.output_path)
            print(f"samples processed: {processed}")
            print(f"embedding shape: ({processed}, {embedding_dim})")
            print(f"output written: {self.args.output_path}")
        except Exception:
            tmp_output_path.unlink(missing_ok=True)
            raise

    def _resolve_normalization_stats(self, metadata: pd.DataFrame) -> NormalizationStats:
        self.args.stats_path.parent.mkdir(parents=True, exist_ok=True)

        if self.args.normalization == "dataset":
            if self.args.stats_path.exists():
                with open(self.args.stats_path, "r", encoding="utf-8") as handle:
                    cached_stats = json.load(handle)
                stats = NormalizationStats.from_json(cached_stats)
                print(f"normalization: dataset stats from {self.args.stats_path}")
                return stats

            print("normalization: computing dataset stats")
            stats = self.loader.compute_dataset_stats(metadata)
            with open(self.args.stats_path, "w", encoding="utf-8") as handle:
                json.dump(stats.as_json(), handle, indent=2)
            print(f"normalization stats cached: {self.args.stats_path}")
            return stats

        print("normalization: ImageNet-style fallback")
        return NormalizationStats.imagenet_fallback()

    def _iter_metadata_batches(self, metadata: pd.DataFrame) -> Iterable[pd.DataFrame]:
        if self.args.mode == "per_timestamp":
            for start in range(0, len(metadata), self.args.batch_size):
                yield metadata.iloc[start : start + self.args.batch_size].reset_index(drop=True)
            return

        for _, location_df in metadata.groupby("location_id", sort=True):
            yield location_df.sort_values("timestamp").reset_index(drop=True)

    def _load_batch_tensor(self, batch_df: pd.DataFrame, embedder: SatMAEEmbedder) -> torch.Tensor:
        chips = []
        for row in batch_df.itertuples(index=False):
            chip = self.loader.load_patch(row)
            chips.append(embedder.preprocess(chip))
        return torch.stack(chips, dim=0)


def main() -> None:
    args = parse_args()
    pipeline = Pipeline(args)
    pipeline.run()


if __name__ == "__main__":
    main()
