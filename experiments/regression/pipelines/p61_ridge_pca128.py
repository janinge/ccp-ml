from __future__ import annotations

from sklearn.linear_model import Ridge

from experiments.regression.core.interfaces import PipelineSpec
from experiments.regression.core.pipeline_impl import BaseRegressionPipeline


class RidgePCA128Pipeline(BaseRegressionPipeline):
    """## Ridge on 128-dimensional embeddings

    This is the same basic recipe as `ridge_pca64`, but it keeps more embedding
    information by using 128 principal components instead of 64.

    ### How the pipeline is wired

    1. Selects the embedding columns for the active source view.
    2. Impute missing values and standardize the embedding dimensions.
    3. Run PCA to 128 components.
    4. Fit `Ridge` on the compressed embedding matrix.

    ### Key decisions and why

    - The 128-component version tests whether the 64-component bottleneck is too
      aggressive.
    - Keeping a second PCA width is useful because there is a bias-variance
      tradeoff: fewer components are simpler, more components may retain more
      signal.
    - The estimator stays linear so the comparison is mostly about the PCA width,
      not about changing both the representation size and the model family.
    """

    def __init__(self):
        super().__init__(
            PipelineSpec(
                name="ridge_pca128",
                family="ridge",
                supported_views=("clay_pca", "satmae_pca"),
                pca_components=128,
            )
        )

    def build_estimator(self, *, seed: int, tuned_params=None):
        tuned_params = tuned_params or {}
        return Ridge(alpha=float(tuned_params.get("alpha", 1.0)))


PIPELINE = RidgePCA128Pipeline()
