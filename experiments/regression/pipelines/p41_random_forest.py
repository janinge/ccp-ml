from __future__ import annotations

from sklearn.ensemble import RandomForestRegressor

from experiments.regression.core.interfaces import PipelineSpec
from experiments.regression.core.pipeline_impl import BaseRegressionPipeline


class RandomForestPipeline(BaseRegressionPipeline):
    """## Random Forest on mixed tabular features

    This pipeline uses the same tabular feature views as CatBoost, but trains a
    scikit-learn random forest on the dense preprocessed matrix.

    ### How the pipeline is wired

    1. `prepare_inputs` builds the selected tabular view.
    2. Numeric columns are median-imputed and standardized.
    3. Categorical columns are normalized and one-hot encoded.
    4. The resulting dense matrix is passed to `RandomForestRegressor`.

    ### Why?

    - Random Forest is a robust nonlinear baseline with low tuning overhead.
    - It complements boosted trees and linear models when interactions matter.
    - Using the same views as CatBoost makes comparison across model families
      straightforward in this benchmark.
    """

    def __init__(self):
        super().__init__(
            PipelineSpec(
                name="random_forest",
                family="random_forest",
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
        return RandomForestRegressor(
            n_estimators=int(tuned_params.get("n_estimators", 800)),
            criterion=str(tuned_params.get("criterion", "squared_error")),
            max_depth=int(tuned_params.get("max_depth", 12)),
            min_samples_split=int(tuned_params.get("min_samples_split", 8)),
            min_samples_leaf=int(tuned_params.get("min_samples_leaf", 3)),
            max_features=float(tuned_params.get("max_features", 0.4)),
            bootstrap=bool(tuned_params.get("bootstrap", True)),
            max_samples=float(tuned_params.get("max_samples", 0.8)),
            oob_score=bool(tuned_params.get("oob_score", False)),
            n_jobs=int(tuned_params.get("n_jobs", -1)),
            random_state=int(tuned_params.get("random_state", 42)),
            ccp_alpha=float(tuned_params.get("ccp_alpha", 0.0)),
        )


PIPELINE = RandomForestPipeline()
