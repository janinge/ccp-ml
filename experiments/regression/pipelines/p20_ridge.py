from __future__ import annotations

from sklearn.linear_model import Ridge

from experiments.regression.core.interfaces import PipelineSpec
from experiments.regression.core.pipeline_impl import BaseRegressionPipeline


class RidgePipeline(BaseRegressionPipeline):
    """## Ridge on tabular features

    This pipeline uses the hand-built tabular features provided by Solafune,
    and fits a regularized linear model.

    ### How the pipeline is wired

    1. `prepare_inputs` takes the selected tabular columns.
    2. Numeric columns are median-imputed and standardized.
    3. Categorical columns are filled with the most common value and one-hot
       encoded.
    4. The transformed matrix is passed to `Ridge`.

    ### Why?

    - The model is kept linear because it is easy to interpret and hard to
      overfit on a small dataset.
    - Ridge regularization shrinks unstable coefficients, which matters when
      one-hot encoding creates many sparse indicators.
    - This pipeline supports all tabular variants in the benchmark, so it gives
      us a linear read on whether each satellite feature bundle helps before we
      move to more complex models.
    """

    def __init__(self):
        super().__init__(
            PipelineSpec(
                name="ridge",
                family="ridge",
                supported_views=(
                    "tabular_core",
                    "tabular_sat",
                    "tabular_core_plus_viirs_s2_products",
                    "tabular_core_plus_implisat",
                ),
            )
        )

    def build_estimator(self, *, seed: int, tuned_params=None):
        tuned_params = tuned_params or {}
        return Ridge(alpha=float(tuned_params.get("alpha", 1.0)))


PIPELINE = RidgePipeline()
