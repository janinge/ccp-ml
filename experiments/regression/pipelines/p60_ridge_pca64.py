from __future__ import annotations

from sklearn.linear_model import Ridge

from experiments.regression.core.interfaces import PipelineSpec
from experiments.regression.core.pipeline_impl import BaseRegressionPipeline


class RidgePCA64Pipeline(BaseRegressionPipeline):
    """## Ridge on 64-dimensional embeddings

    This pipeline uses one learned satellite embedding source at a time,
    compresses it with PCA, and fits a regularized linear model.

    ### Wiring

    1. The benchmark view selects either the CLAY or SatMAE embedding columns.
    2. Missing values are median-imputed.
    3. Embedding dimensions are standardized.
    4. PCA compresses the embedding vector down to 64 components.
    5. Ridge fits on the compressed components.

    ### Why?

    - Raw embeddings are high-dimensional, so PCA is used to keep the model more
      stable and reduce noise.
    - Ridge is a good match after PCA because it is fast, regularized, and works
      well on dense continuous features.
    - This pipeline isolates the image representation from the hand-built tabular
      features, so we can judge whether embeddings alone provide any signal.
    """

    def __init__(self):
        super().__init__(
            PipelineSpec(
                name="ridge_pca64",
                family="ridge",
                supported_views=("clay_pca", "satmae_pca"),
                pca_components=64,
            )
        )

    def build_estimator(self, *, seed: int, tuned_params=None):
        tuned_params = tuned_params or {}
        return Ridge(alpha=float(tuned_params.get("alpha", 1.0)))


PIPELINE = RidgePCA64Pipeline()
