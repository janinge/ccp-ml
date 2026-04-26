from __future__ import annotations

from sklearn.linear_model import Ridge

from experiments.regression.core.interfaces import PipelineSpec
from experiments.regression.core.pipeline_impl import BaseRegressionPipeline


class RidgeClusterPipeline(BaseRegressionPipeline):
    """## Ridge on tabular features + EVoC cluster labels

    This pipeline combines the regular tabular features with a single categorical
    feature derived from one embedding source.

    ### How the pipeline is wired

    1. The benchmark view takes the tabular core columns and either the CLAY or
       SatMAE embeddings.
    2. The embeddings are imputed, standardized, and clustered with EVoC.
    3. Each row receives an `evoc_cluster` label based on the nearest learned
       cluster centroid.
    4. That cluster label is appended to the tabular dataframe.
    5. Numeric columns are scaled, categorical columns are one-hot encoded, and
       `Ridge` fits on the resulting matrix.

    ### Why?

    - The cluster label gives the tabular model a compact summary of image
      structure without making it ingest the full embedding vector.
    - Using Ridge keeps the experiment focused on whether the cluster feature
      helps, rather than mixing in a more complex estimator at the same time.
    - EVoC is a useful middle ground between ignoring the embeddings, and including
      the whole embedding space directly.

    Instead of handing the model the whole image embedding, first ask: "which
    visual neighborhood does this location belong to?" The answer becomes a new
    category in the tabular table, and Ridge uses that extra hint alongside the
    normal structured features.
    """

    def __init__(self):
        super().__init__(
            PipelineSpec(
                name="ridge_cluster",
                family="ridge",
                supported_views=(
                    "tabular_core_plus_clay_cluster",
                    "tabular_core_plus_satmae_cluster",
                ),
            )
        )

    def build_estimator(self, *, seed: int, tuned_params=None):
        tuned_params = tuned_params or {}
        return Ridge(alpha=float(tuned_params.get("alpha", 1.0)))


PIPELINE = RidgeClusterPipeline()
