"""Generate per-location ImpliSat PSNR features from Sentinel-2 composites.

"""
from __future__ import annotations

import argparse
import math
import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.optim as optim
import tqdm

try:
    import rasterio
except ImportError:
    rasterio = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Extract ImpliSat (Fourier-modulated INR) PSNR features from "
            "Sentinel-2 training composites into a per-location Parquet file."
        )
    )
    parser.add_argument(
        "--base-table-path",
        type=Path,
        default=Path("inferred") / "base_table.parquet",
        help="Parquet written by the ingest notebook.",
    )
    parser.add_argument(
        "--train-composite-dir",
        type=Path,
        default=Path("data") / "train_composite",
        help="Directory containing train Sentinel-2 TIFFs.",
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=Path("inferred") / "implisat_features.parquet",
        help="Destination Parquet file.",
    )
    parser.add_argument(
        "--n-pretrain-iters",
        type=int,
        default=300,
        help="Gradient-descent iterations per (image, band) during hypernetwork pretraining.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Seed for torch / numpy / python RNGs.",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="Override the compute device. ``auto`` mirrors the verbatim default.",
    )
    return parser.parse_args()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(choice: str) -> torch.device:
    if choice == "cpu":
        return torch.device("cpu")
    if choice == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("--device cuda requested but CUDA is not available")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_location_representatives(base_path: Path) -> pd.DataFrame:
    """One representative row per geolocation: the most recent train observation."""
    columns = ["location_id", "data_id", "geolocation_name", "split", "year",
               "sentinel2_tiff_file_name"]
    base = pd.read_parquet(base_path, columns=columns)
    train = base[base["split"] == "train"].copy()
    reps = (
        train.sort_values("year")
        .drop_duplicates(subset="geolocation_name", keep="last")
        .reset_index(drop=True)
    )
    return reps[["location_id", "data_id", "geolocation_name",
                 "sentinel2_tiff_file_name"]]


# # Julian's Implementation of ImpliSat
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

BAND_NAMES = ["B1","B2","B3","B4","B5","B6","B7","B8","B8A","B9","B11","B12"]
GSD_MAP    = {"B1":60,"B2":10,"B3":10,"B4":10,"B5":20,"B6":20,
              "B7":20,"B8":10,"B8A":20,"B9":60,"B11":20,"B12":20}  # resolution in metres per band
PSNR_BANDS = ["B2", "B5", "B1"]   # one representative band per GSD tier: 10m, 20m, 60m

N          = 32    #backbone hidden width (paper uses 256, reduced for CPU)
M          = 8     #low-rank / Fourier dim (paper uses 32, reduced for CPU)
L          = 6     #number of backbone layers
PATCH_SIZE = 32    #spatial patch size in pixels
N_GRID     = 4     #4x4 = 16 patches evenly distributed across the image
N_ITERS    = 50    #gradient descent iterations per patch fit
LR         = 3e-3
NUM_MOD    = L - 2  #layers 2 to L-1 are modulated (first and last are fixed)

class Hypernetwork(nn.Module):
    def __init__(self, num_ch=12, hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1 + num_ch, hidden), nn.ReLU(),  #input: [eta, psi] concatenated
            nn.Linear(hidden, hidden),     nn.ReLU(),
            nn.Linear(hidden, hidden),     nn.ReLU(),
        )
        #outputs NUM_MOD pairs of (Omega, Phi) matrices each of size M x M
        self.head = nn.Linear(hidden, NUM_MOD * 2 * M * M)

    def forward(self, eta, psi):
        x   = torch.cat([(eta - 10.0) / 50.0, psi], dim=-1)  #normalise eta to roughly [-1, 1]
        out = self.head(self.net(x))
        chunk = 2 * M * M  #each layer contributes one Omega and one Phi
        omega_list, phi_list = [], []
        for i in range(NUM_MOD):
            block = out[:, i*chunk:(i+1)*chunk]
            omega_list.append(block[:, :M*M].view(M, M))   #first half is Omega
            phi_list.append(block[:, M*M:].view(M, M))     #second half is Phi
        return omega_list, phi_list


class FourierModulatedINR(nn.Module):
    def __init__(self, omega_0=30.0):
        super().__init__()
        self.omega_0 = omega_0  #frequency scaling for sinusoidal activations
        self.first   = nn.Linear(2, N)  #maps 2D coordinates to hidden space
        self.W_alpha = nn.ParameterList(
            [nn.Parameter(torch.empty(N, M)) for _ in range(NUM_MOD)])  #left low-rank factor
        self.W_beta  = nn.ParameterList(
            [nn.Parameter(torch.empty(M, N)) for _ in range(NUM_MOD)])  #right low-rank factor
        self.biases  = nn.ParameterList(
            [nn.Parameter(torch.zeros(N)) for _ in range(NUM_MOD)])
        self.last    = nn.Linear(N, 1)  #maps hidden state to scalar pixel value

        nn.init.uniform_(self.first.weight, -1/2, 1/2)  #SIREN initialisation for first layer
        for i in range(NUM_MOD):
            nn.init.kaiming_uniform_(self.W_alpha[i], a=math.sqrt(5))
            nn.init.kaiming_uniform_(self.W_beta[i],  a=math.sqrt(5))

    def forward(self, coords, f_mod_list):
        h = torch.sin(self.omega_0 * self.first(coords))  #sinusoidal first layer (SIREN)
        for i, f_mod in enumerate(f_mod_list):
            W = self.W_alpha[i] @ f_mod @ self.W_beta[i]  #reconstruct weight matrix (Eq. 3)
            h = torch.sin(self.omega_0 * (h @ W.T + self.biases[i]))
        return self.last(h)


def _band_conditioning(band_name):
    eta = torch.tensor([[float(GSD_MAP[band_name])]], dtype=torch.float32, device=DEVICE)  #GSD scalar
    psi = torch.zeros(1, 12, dtype=torch.float32, device=DEVICE)
    psi[0, BAND_NAMES.index(band_name)] = 1.0  #one-hot band identifier
    return eta, psi


def pretrain_hypernetwork(df, composite_dir, n_pretrain_iters=300, id_col="data_id"):
    print(f"[ImpliSat] Pre-training hypernetwork on {len(df)} representative images ...")

    hyper = Hypernetwork().to(DEVICE)

    for _, row in tqdm.tqdm(df.iterrows(), total=len(df), desc="  hyper pre-train"):
        try:
            fpath = os.path.join(composite_dir, row["sentinel2_tiff_file_name"])
            with rasterio.open(fpath) as src:
                img = np.nan_to_num(src.read(), nan=0.0).astype(np.float32)
        except Exception as e:
            print(f"  [warn pretrain] {row[id_col]}: {e}")
            continue

        for b in range(img.shape[0]):
            lo, hi = img[b].min(), img[b].max()
            img[b] = (img[b] - lo) / (hi - lo + 1e-6)  #normalise each band to [0, 1]

        for band_name in PSNR_BANDS:
            bi    = BAND_NAMES.index(band_name)
            H, W  = img[bi].shape
            y0    = (H - PATCH_SIZE) // 2
            x0    = (W - PATCH_SIZE) // 2
            patch = img[bi, y0:y0+PATCH_SIZE, x0:x0+PATCH_SIZE]

            ys, xs = (torch.linspace(-1, 1, PATCH_SIZE, device=DEVICE),
                      torch.linspace(-1, 1, PATCH_SIZE, device=DEVICE))
            gy, gx = torch.meshgrid(ys, xs, indexing="ij")
            coords  = torch.stack([gx.flatten(), gy.flatten()], dim=-1)  #(P, 2) coordinate grid
            target  = torch.tensor(patch.flatten(),
                                   dtype=torch.float32, device=DEVICE).unsqueeze(-1)

            eta, psi = _band_conditioning(band_name)

            #Z fixed per (image, band) not re-sampled during training
            Z_list = [
                torch.empty(M, M, device=DEVICE).uniform_(-2*math.pi, 2*math.pi)
                for _ in range(NUM_MOD)
            ]

            #reset backbone per (image, band)
            backbone = FourierModulatedINR().to(DEVICE)
            opt      = optim.Adam(
                list(hyper.parameters()) + list(backbone.parameters()), lr=LR)

            for _ in range(n_pretrain_iters):
                opt.zero_grad()
                omega_list, phi_list = hyper(eta, psi)
                f_mod_list = [
                    torch.cos(omega * Z + phi)  #fourier modulation (Eq. 2)
                    for omega, phi, Z in zip(omega_list, phi_list, Z_list)
                ]
                loss = nn.functional.mse_loss(backbone(coords, f_mod_list), target)
                loss.backward()
                opt.step()

    #freeze hypernetwork
    hyper.eval()
    for p in hyper.parameters():
        p.requires_grad_(False)

    print("[ImpliSat] Pre-training complete.")
    return hyper


def cache_modulations(hyper):
    cache = {}
    with torch.no_grad():
        for band_name in BAND_NAMES:
            eta, psi = _band_conditioning(band_name)
            omega_list, phi_list = hyper(eta, psi)
            #Z fixed once per band ensures that PSNR values are comparable across locations
            Z_list = [
                torch.empty(M, M, device=DEVICE).uniform_(-2*math.pi, 2*math.pi)
                for _ in range(NUM_MOD)
            ]
            #compute and cache f_mod for each modulated layer (Eq. 2)
            cache[band_name] = [
                torch.cos(omega * Z + phi)
                for omega, phi, Z in zip(omega_list, phi_list, Z_list)
            ]
    return cache


def compute_patch_psnr(patch, f_mod_list, n_iters=N_ITERS, lr=LR):
    ys, xs = (torch.linspace(-1, 1, PATCH_SIZE, device=DEVICE),
              torch.linspace(-1, 1, PATCH_SIZE, device=DEVICE))
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    coords  = torch.stack([gx.flatten(), gy.flatten()], dim=-1)  #(P, 2) coordinate grid
    target  = torch.tensor(patch.flatten(),
                           dtype=torch.float32, device=DEVICE).unsqueeze(-1)

    backbone = FourierModulatedINR().to(DEVICE)  #fresh backbone per patch
    opt      = optim.Adam(backbone.parameters(), lr=lr)

    backbone.train()
    for _ in range(n_iters):
        opt.zero_grad()
        nn.functional.mse_loss(backbone(coords, f_mod_list), target).backward()
        opt.step()

    backbone.eval()
    with torch.no_grad():
        mse = nn.functional.mse_loss(
            backbone(coords, f_mod_list), target).item()
    return 10 * math.log10(1.0 / (mse + 1e-10))  #convert MSE to PSNR in dB


def get_patch_grid(H, W, n_grid, patch_size):
    #evenly spaced top-left coordinates for an n_grid x n_grid patch grid
    y_starts = np.linspace(0, H - patch_size, n_grid, dtype=int)
    x_starts = np.linspace(0, W - patch_size, n_grid, dtype=int)
    return [(y, x) for y in y_starts for x in x_starts]


def extract_psnr_features(band_img, band_name, f_mod_list):
    H, W = band_img.shape
    patch_coords = get_patch_grid(H, W, N_GRID, PATCH_SIZE)

    psnr_values = []
    for (y0, x0) in patch_coords:
        patch = band_img[y0:y0+PATCH_SIZE, x0:x0+PATCH_SIZE]
        psnr  = compute_patch_psnr(patch, f_mod_list)
        psnr_values.append(psnr)

    #summarise PSNR distribution across patches
    return {
        f"inr_psnr_{band_name}_mean": float(np.mean(psnr_values)),
        f"inr_psnr_{band_name}_std" : float(np.std(psnr_values)),
        f"inr_psnr_{band_name}_min" : float(np.min(psnr_values)),
        f"inr_psnr_{band_name}_max" : float(np.max(psnr_values)),
    }


def build_psnr_feature_df(df, composite_dir, mod_cache, id_col="data_id"):
    records = []
    for _, row in tqdm.tqdm(df.iterrows(), total=len(df),
                            desc="PSNR grid extraction"):
        record = {
            id_col             : row[id_col],
            "geolocation_name" : row["geolocation_name"]
        }
        try:
            fpath = os.path.join(composite_dir, row["sentinel2_tiff_file_name"])
            with rasterio.open(fpath) as src:
                img = np.nan_to_num(src.read(), nan=0.0).astype(np.float32)

            for b in range(img.shape[0]):
                lo, hi = img[b].min(), img[b].max()
                img[b] = (img[b] - lo) / (hi - lo + 1e-6)  # normalise each band to [0, 1]

            for band_name in PSNR_BANDS:
                feats = extract_psnr_features(
                    img[BAND_NAMES.index(band_name)],
                    band_name,
                    mod_cache[band_name],
                )
                record.update(feats)

        except Exception as e:
            print(f"  [warn] {row[id_col]}: {e}")

        records.append(record)

    return pd.DataFrame(records)

# # End of Julian's implementation


PSNR_FEATURE_COLUMNS = [
    f"inr_psnr_{band}_{stat}"
    for band in PSNR_BANDS
    for stat in ("mean", "std", "min", "max")
]


def write_features_parquet(frame: pd.DataFrame, output_path: Path) -> None:
    missing = [column for column in PSNR_FEATURE_COLUMNS if column not in frame.columns]
    if missing:
        raise RuntimeError(f"Feature frame is missing expected columns: {missing}")
    duplicate_count = int(frame.duplicated(["location_id"]).sum())
    if duplicate_count:
        raise RuntimeError(f"Per-location frame has {duplicate_count} duplicated location_id rows")

    ordered = frame[["location_id", *PSNR_FEATURE_COLUMNS]].reset_index(drop=True)
    schema = pa.schema(
        [pa.field("location_id", pa.string(), nullable=False)]
        + [pa.field(column, pa.float32(), nullable=True) for column in PSNR_FEATURE_COLUMNS]
    )
    arrays = [pa.array(ordered["location_id"].astype(str).tolist(), type=pa.string())]
    for column in PSNR_FEATURE_COLUMNS:
        arrays.append(pa.array(ordered[column].astype("float32").to_numpy(), type=pa.float32()))
    table = pa.Table.from_arrays(arrays, schema=schema)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, output_path, compression="zstd")


def main() -> None:
    global DEVICE

    args = parse_args()
    if rasterio is None:
        raise ImportError(
            "rasterio is required to read Sentinel-2 images. "
            "Enter the nix `eo` shell and install the `eo` dependency group."
        )

    seed_everything(args.seed)
    DEVICE = resolve_device(args.device)
    print(f"[ImpliSat] device = {DEVICE}")

    reps = build_location_representatives(args.base_table_path)
    print(f"[ImpliSat] representatives = {len(reps)} locations")

    missing = [
        name
        for name in reps["sentinel2_tiff_file_name"]
        if not (args.train_composite_dir / str(name)).exists()
    ]
    if missing:
        raise FileNotFoundError(
            f"Missing {len(missing)} Sentinel-2 composites under {args.train_composite_dir}; "
            f"first: {missing[:3]}"
        )

    hyper = pretrain_hypernetwork(
        reps, str(args.train_composite_dir), n_pretrain_iters=args.n_pretrain_iters
    )
    mod_cache = cache_modulations(hyper)
    psnr_location_df = build_psnr_feature_df(reps, str(args.train_composite_dir), mod_cache)

    features = reps[["location_id", "data_id"]].merge(
        psnr_location_df.drop(columns=["geolocation_name"]),
        on="data_id",
        how="left",
    ).drop(columns=["data_id"])

    write_features_parquet(features, args.output_path)
    print(f"[ImpliSat] wrote {len(features)} rows × {len(PSNR_FEATURE_COLUMNS)} features to "
          f"{args.output_path}")


if __name__ == "__main__":
    main()
