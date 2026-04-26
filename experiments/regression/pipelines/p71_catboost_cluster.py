from __future__ import annotations

from experiments.regression.core.interfaces import PipelineSpec
from experiments.regression.core.pipeline_impl import BaseRegressionPipeline


class CatBoostClusterPipeline(BaseRegressionPipeline):
    """## CatBoost on tabular features + EVoC cluster labels

    This pipeline augments the core tabular features with an EVoC cluster label
    derived from one embedding source, then fits CatBoost on the mixed feature table.

    ### How this pipeline is wired

    1. The benchmark view clusters either the CLAY or SatMAE embeddings with EVoC.
    2. Each row receives an `evoc_cluster` label describing its nearest learned
       visual cluster.
    3. That label is appended to the tabular core dataframe.
    4. Categorical columns, including the cluster label, are normalized to
       strings and their positions are recorded.
    5. `CatBoostRegressor` fits directly on the mixed numeric/categorical table.
    6. During cross-validation, CatBoost receives the validation fold for early
       stopping.

    ### Why?

    - This keeps the embedding contribution compact: one cluster label instead of
      hundreds of embedding dimensions.
    - CatBoost is a strong fit because it can treat the cluster label as a
      native categorical feature instead of forcing one-hot encoding first.
    - Early stopping is retained here for the same reason as the standard
      CatBoost pipeline: the dataset is small enough that overfitting is a real
      risk.

    First we sort locations into a few visually similar buckets using the image
    embeddings. Then we tell CatBoost both the normal table columns and which
    bucket each location belongs to, so it can use that visual shorthand when making
    the cost prediction.
    """

    def __init__(self):
        super().__init__(
            PipelineSpec(
                name="catboost_cluster",
                family="catboost",
                supported_views=(
                    "tabular_core_plus_clay_cluster",
                    "tabular_core_plus_satmae_cluster",
                ),
                prepare_mode="catboost_native",
            )
        )

    def build_estimator(self, *, seed: int, tuned_params=None):
        from catboost import CatBoostRegressor

        tuned_params = tuned_params or {}
        return CatBoostRegressor(
            loss_function="RMSE",
            random_seed=seed,
            verbose=False,
            allow_writing_files=False,
            depth=int(tuned_params.get("depth", 6)),
            learning_rate=float(tuned_params.get("learning_rate", 0.05)),
            l2_leaf_reg=float(tuned_params.get("l2_leaf_reg", 5.0)),
            iterations=int(tuned_params.get("iterations", 1000)),
        )

    def fit(
        self,
        estimator,
        X_train,
        y_train,
        *,
        fit_context,
        X_valid=None,
        y_valid=None,
    ):
        if X_valid is not None and y_valid is not None:
            estimator.fit(
                X_train,
                y_train,
                cat_features=fit_context["cat_features"],
                eval_set=(X_valid, y_valid),
                early_stopping_rounds=100,
                use_best_model=True,
            )
            return
        estimator.fit(
            X_train,
            y_train,
            cat_features=fit_context["cat_features"],
            verbose=False,
        )


PIPELINE = CatBoostClusterPipeline()
