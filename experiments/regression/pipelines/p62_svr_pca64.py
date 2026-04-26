from __future__ import annotations

from sklearn.svm import SVR

from experiments.regression.core.interfaces import PipelineSpec
from experiments.regression.core.pipeline_impl import BaseRegressionPipeline


class SVRPCA64Pipeline(BaseRegressionPipeline):
    """## SVR on 64-dimensional embeddings

    This pipeline uses just embeddings with PCA compression, then applies a
    support vector regressor with an RBF kernel.

    ### How the pipeline is wired

    1. Select the embedding columns for the active source view.
    2. Median-impute and standardize the embedding dimensions.
    3. Reduce the embedding vector to 64 PCA components.
    4. Fit `SVR` on the compressed representation.

    ### Key decisions and why

    - SVR gives the embedding-only experiments a nonlinear estimator, which Ridge
      does not.
    - PCA is still important because kernel methods become harder to train and
      easier to destabilize as dimensionality grows.
    - The default RBF kernel is used because it can capture curved relationships
      in the embedding space without hand-designing interactions.
    """

    def __init__(self):
        super().__init__(
            PipelineSpec(
                name="svr_pca64",
                family="svr",
                supported_views=("clay_pca", "satmae_pca"),
                pca_components=64,
            )
        )

    def build_estimator(self, *, seed: int, tuned_params=None):
        tuned_params = tuned_params or {}
        return SVR(
            C=float(tuned_params.get("C", 10.0)),
            epsilon=float(tuned_params.get("epsilon", 0.05)),
            kernel=tuned_params.get("kernel", "rbf"),
        )


PIPELINE = SVRPCA64Pipeline()
