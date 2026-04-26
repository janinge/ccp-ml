from __future__ import annotations

from sklearn.dummy import DummyRegressor

from experiments.regression.core.interfaces import PipelineSpec
from experiments.regression.core.pipeline_impl import BaseRegressionPipeline


class DummyMeanPipeline(BaseRegressionPipeline):
    """## Dummy Mean Baseline
    The simplest possible benchmark: ignore all input features and
    predict the same average for every row
    ### How the pipeline is wired
    1. The notebook chooses a feature view, but this pipeline does not use it.
    2. The training target is the log-transformed construction cost.
    3. `DummyRegressor(strategy="mean")` learns the average training target.
    4. Every validation or evaluation row receives that same average prediction.

    ### What's the point?
    We need a floor. If a more advanced model cannot beat this constant-mean
    baseline, then there's no point in the extra complexity.
    """

    def __init__(self):
        super().__init__(
            PipelineSpec(
                name="dummy_mean",
                family="dummy",
                supported_views=(
                    "tabular_core",
                    "tabular_sat",
                    "tabular_core_plus_viirs_s2_products",
                    "tabular_core_plus_implisat",
                    "clay_pca",
                    "satmae_pca",
                    "tabular_core_plus_clay_cluster",
                    "tabular_core_plus_satmae_cluster",
                ),
            )
        )

    def build_estimator(self, *, seed: int, tuned_params=None):
        return DummyRegressor(strategy="mean")


PIPELINE = DummyMeanPipeline()
