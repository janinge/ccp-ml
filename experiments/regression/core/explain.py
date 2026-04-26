from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from .features import prepare_inputs
from .interfaces import RegressionPipeline


def fit_model_for_application(
    train_frame: pd.DataFrame,
    apply_frame: pd.DataFrame,
    *,
    view_meta,
    pipeline: RegressionPipeline,
    seed: int,
    default_seed: int,
    output_dir: Path,
    tuned_params: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    train_frame = train_frame.reset_index(drop=True)
    apply_frame = apply_frame.reset_index(drop=True)
    (X_train, X_apply), fit_context = prepare_inputs(
        train_frame,
        apply_frame,
        view_meta=view_meta,
        prepare_mode=pipeline.spec.prepare_mode,
        seed=seed,
        default_seed=default_seed,
        output_dir=output_dir,
        pca_components=pipeline.spec.pca_components,
    )
    estimator = pipeline.build_estimator(seed=seed, tuned_params=tuned_params)
    y_train = train_frame["log_target"].to_numpy()
    pipeline.fit(estimator, X_train, y_train, fit_context=fit_context)
    predicted_log = np.asarray(pipeline.predict(estimator, X_apply), dtype=float).ravel()
    return {
        "estimator": estimator,
        "fit_context": fit_context,
        "pipeline": pipeline,
        "predicted_log": predicted_log,
        "X_apply": X_apply,
    }


def compute_catboost_shap_values(
    estimator,
    X_apply: pd.DataFrame,
    *,
    cat_features,
) -> tuple[pd.DataFrame, np.ndarray]:
    from catboost import EFstrType, Pool

    if not isinstance(X_apply, pd.DataFrame):
        raise TypeError("CatBoost SHAP explanations require a pandas DataFrame")

    pool = Pool(X_apply, cat_features=cat_features)
    raw_shap = np.asarray(
        estimator.get_feature_importance(pool, type=EFstrType.ShapValues),
        dtype=float,
    )
    expected_width = X_apply.shape[1] + 1
    if raw_shap.ndim != 2 or raw_shap.shape[1] != expected_width:
        raise ValueError(
            "Unexpected CatBoost SHAP output shape: "
            f"expected (_, {expected_width}), got {raw_shap.shape}"
        )

    shap_frame = pd.DataFrame(
        raw_shap[:, :-1],
        columns=X_apply.columns.tolist(),
        index=X_apply.index,
    )
    base_value = raw_shap[:, -1]
    return shap_frame, base_value
