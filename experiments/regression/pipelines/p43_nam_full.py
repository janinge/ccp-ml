from __future__ import annotations

from experiments.regression.core.interfaces import PipelineSpec
from experiments.regression.core.pipeline_impl import BaseRegressionPipeline
from experiments.regression.pipelines.p42_nam import NAMRegressor, _ALL_VIEWS


class NAMFullPipeline(BaseRegressionPipeline):
    """## Neural Additive Model — Full (50 epochs)

    Trains a Neural Additive Model where each input feature gets its own
    small neural network (FeatureNet), and predictions are the sum of all
    per-feature outputs plus a global bias. This makes the model interpretable
    by design — each feature's contribution can be read out individually.

    This variant runs 50 training epochs for a more converged result. Use NAM
    Fast for quick iteration.

    ### How the pipeline is wired

    1. `prepare_inputs` (prepare_mode="auto") median-imputes and standardizes
       all numeric columns and one-hot encodes categoricals, producing a dense
       float matrix.
    2. The dense matrix is passed directly to `NAMRegressor`, which wraps the
       PyTorch NAM as a scikit-learn estimator.

    ### Why?

    - NAMs offer additive interpretability without the linearity constraint of
      Ridge, making them a transparent alternative to black-box tree models.
    - The sklearn wrapper means the pipeline drops in without any special
      prepare_mode or fit hooks.
    - Supporting all feature views lets us assess whether satellite-derived or
      embedding features improve the additive fit.
    """

    def __init__(self):
        super().__init__(
            PipelineSpec(
                name="nam_full",
                family="nam",
                supported_views=_ALL_VIEWS,
                nam_mode="full",
            )
        )

    def build_estimator(self, *, seed: int, tuned_params=None):
        tuned_params = tuned_params or {}
        return NAMRegressor(
            epochs=int(tuned_params.get("epochs", 50)),
            lr=float(tuned_params.get("lr", 1e-3)),
            batch_size=int(tuned_params.get("batch_size", 32)),
            device=tuned_params.get("device", "auto"),
        )


PIPELINE = NAMFullPipeline()
