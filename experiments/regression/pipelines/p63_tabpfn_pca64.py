from __future__ import annotations

from experiments.regression.core.interfaces import PipelineSpec
from experiments.regression.core.pipeline_impl import BaseRegressionPipeline


class TabPFNFullPipeline(BaseRegressionPipeline):
    """## TabPFN on the full selected feature view

    This pipeline passes the entire selected feature view into TabPFN, including
    categorical variables when they are present.

    ### How the pipeline is wired

    1. Build the currently selected feature view exactly as the benchmark uses it.
    2. If the view is cluster-augmented, derive the `evoc_cluster` feature first.
    3. Pass the resulting pandas dataframe directly to `TabPFNRegressor`.
    4. Record the positions of categorical columns and hand them to TabPFN via
       `categorical_features_indices`.

    ### Why?

    - TabPFN v2 supposedly handles mixed numeric and categorical data, so we don't
      want to drop or one-hot encode categorical features.
    - We here give the model the exact same information as the selected view,
      instead of doing any shrinking or transformations
    - Embedding views stay dense and numeric, while tabular and cluster views can
      retain their categorical columns.
    """

    def __init__(self):
        super().__init__(
            PipelineSpec(
                name="tabpfn_full",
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
                prepare_mode="tabpfn_full",
                tabpfn_mode="full",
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

    def fit(
        self,
        estimator,
        X_train,
        y_train,
        *,
        fit_context,
        X_valid=None,
        y_valid=None,
    ):
        estimator.categorical_features_indices = fit_context.get("categorical_features")
        estimator.fit(X_train, y_train)


PIPELINE = TabPFNFullPipeline()
