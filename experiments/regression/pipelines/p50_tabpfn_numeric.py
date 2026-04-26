from __future__ import annotations

from experiments.regression.core.interfaces import PipelineSpec
from experiments.regression.core.pipeline_impl import BaseRegressionPipeline


class TabPFNNumericPipeline(BaseRegressionPipeline):
    """## TabPFN on the numeric slice of the selected feature view

    This pipeline runs TabPFN on the numeric portion of whichever feature view
    is selected in the benchmark.

    ### How the pipeline is wired

    1. Start from the full selected view.
    2. If the view is cluster-augmented, derive the `evoc_cluster` feature first,
       then drop all categorical columns.
    3. Keep only numeric and boolean columns.
    4. Median-impute missing numeric values and standardize them.
    5. Pass the dense numeric matrix to `TabPFNRegressor`.

    ### Why?

    - This gives us the closest analogue to the older numeric-only TabPFN setup
      while still letting the benchmark compare every feature view.
    - Embedding views are already numeric, so they now flow through directly
      instead of using a separate PCA-only TabPFN branch.
    - The scaling step is kept here because this is explicitly the numeric-only
      variant, intended to test a conventional dense numeric TabPFN input.

    This version is the conservative TabPFN baseline: use every numeric signal
    in the chosen view, discard categoricals, and let the model operate on a
    standardized dense matrix.
    """

    def __init__(self):
        super().__init__(
            PipelineSpec(
                name="tabpfn_numeric",
                family="tabpfn",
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
                prepare_mode="tabpfn_numeric",
                tabpfn_mode="numeric",
            )
        )

    def build_estimator(self, *, seed: int, tuned_params=None):
        from tabpfn import TabPFNRegressor

        tuned_params = tuned_params or {}
        return TabPFNRegressor(
            n_estimators=int(tuned_params.get("n_estimators", 8)),
            device=tuned_params.get("device", "auto"),
            fit_mode=tuned_params.get("fit_mode", "fit_preprocessors"),
            random_state=seed,
        )


PIPELINE = TabPFNNumericPipeline()
