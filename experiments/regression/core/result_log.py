from __future__ import annotations

import json
import socket
import time
from pathlib import Path

import pandas as pd


def _log_path(output_dir: Path) -> Path:
    hostname = socket.gethostname()
    return output_dir / f"benchmark_log_{hostname}.parquet"


def append_run_results(
    output_dir: Path,
    *,
    view_name: str,
    cv_mode: str,
    seed: int,
    results: pd.DataFrame,
    tuned_params_by_family: dict,
) -> Path:
    """Append one row per model from a completed benchmark run to the per-host log."""
    ts = int(time.time())
    rows = []
    for _, r in results.iterrows():
        family = r.get("family", "")
        tuned = tuned_params_by_family.get(family) if tuned_params_by_family else None
        rows.append(
            {
                "timestamp": ts,
                "feature_view": view_name,
                "cv_mode": cv_mode,
                "seed": seed,
                "model_name": r.get("model_name"),
                "family": family,
                "mean_rmsle": r.get("mean_rmsle"),
                "std_rmsle": r.get("std_rmsle"),
                "fit_seconds": r.get("fit_seconds"),
                "pca_components": r.get("pca_components"),
                "status": r.get("status"),
                "notes": r.get("notes", ""),
                "tuned_params": json.dumps(tuned) if tuned is not None else None,
            }
        )

    new_df = pd.DataFrame(rows)
    path = _log_path(output_dir)
    if path.exists():
        existing = pd.read_parquet(path)
        combined = pd.concat([existing, new_df], ignore_index=True)
    else:
        combined = new_df

    path.parent.mkdir(parents=True, exist_ok=True)
    combined.to_parquet(path, index=False)
    return path
