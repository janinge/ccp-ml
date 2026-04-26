from __future__ import annotations

from sklearn.ensemble import RandomForestRegressor

from experiments.regression.core.interfaces import PipelineSpec
from experiments.regression.core.pipeline_impl import BaseRegressionPipeline


class RandomForestClusterPipeline(BaseRegressionPipeline):
    """## Random Forest on tabular features + EVoC cluster labels

    This pipeline appends the EVoC cluster label to tabular features and then
    fits a Random Forest on the dense transformed feature matrix.

    ### How this pipeline is wired

    1. The selected embedding source is clustered into an `evoc_cluster` label.
    2. The label is added to the core tabular feature table.
    3. Numeric columns are scaled and categorical columns are one-hot encoded.
    4. `RandomForestRegressor` trains on the resulting dense matrix.

    ### Why?

    - This offers a tree-ensemble alternative to `ridge_cluster` and
      `catboost_cluster`.
    - It keeps the cluster feature representation compact while still allowing
      nonlinear interactions between cluster and tabular signals.
    """

    def __init__(self):
        super().__init__(
            PipelineSpec(
                name="random_forest_cluster",
                family="random_forest",
                supported_views=(
                    "tabular_core_plus_clay_cluster",
                    "tabular_core_plus_satmae_cluster",
                ),
            )
        )

    def build_estimator(self, *, seed: int, tuned_params=None):
        tuned_params = tuned_params or {}
        return RandomForestRegressor(
            n_estimators=int(tuned_params.get("n_estimators", 800)),
            criterion=str(tuned_params.get("criterion", "squared_error")),
            max_depth=int(tuned_params.get("max_depth", 12)),
            min_samples_split=int(tuned_params.get("min_samples_split", 8)),
            min_samples_leaf=int(tuned_params.get("min_samples_leaf", 3)),
            max_features=float(tuned_params.get("max_features", 0.4)),
            bootstrap=bool(tuned_params.get("bootstrap", True)),
            max_samples=float(tuned_params.get("max_samples", 0.8)),
            oob_score=bool(tuned_params.get("oob_score", False)),
            n_jobs=int(tuned_params.get("n_jobs", -1)),
            random_state=int(tuned_params.get("random_state", 42)),
            ccp_alpha=float(tuned_params.get("ccp_alpha", 0.0)),
        )


PIPELINE = RandomForestClusterPipeline()
