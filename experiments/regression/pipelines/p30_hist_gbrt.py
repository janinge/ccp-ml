from __future__ import annotations

from sklearn.ensemble import HistGradientBoostingRegressor

from experiments.regression.core.interfaces import PipelineSpec
from experiments.regression.core.pipeline_impl import BaseRegressionPipeline


class HistGBRTPipeline(BaseRegressionPipeline):
    """## Histogram Gradient Boosted Trees on engineered satellite features

    This pipeline uses the richer tabular + satellite feature view and fits a
    boosted tree ensemble.

    ### How the pipeline is wired

    1. Notebook builds the tabular + satellite matrix.
    2. Numeric columns are median-imputed and standardized.
    3. Categorical columns are filled and one-hot encoded.
    4. The dense feature matrix is passed to
       `HistGradientBoostingRegressor`.

    ### Why?

    - Boosted trees can model nonlinear interactions, which should be useful
      with engineered satellite summary statistics.
    - The histogram implementation is chosen because it is faster and more
      memory-efficient than a plain gradient boosting implementation.
    - This pipeline is limited to the tabular views that include engineered
      satellite signals, where nonlinear interactions are most likely to
      matter.
    """

    def __init__(self):
        super().__init__(
            PipelineSpec(
                name="hist_gbrt",
                family="hist_gbrt",
                supported_views=(
                    "tabular_sat",
                    "tabular_core_plus_viirs_s2_products",
                    "tabular_core_plus_implisat",
                ),
            )
        )

    def build_estimator(self, *, seed: int, tuned_params=None):
        tuned_params = tuned_params or {}
        return HistGradientBoostingRegressor(
            random_state=seed,
            learning_rate=float(tuned_params.get("learning_rate", 0.05)),
            max_depth=int(tuned_params.get("max_depth", 6)),
            max_leaf_nodes=int(tuned_params.get("max_leaf_nodes", 31)),
        )


PIPELINE = HistGBRTPipeline()
