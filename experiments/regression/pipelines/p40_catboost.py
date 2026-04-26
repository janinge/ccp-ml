from __future__ import annotations

from experiments.regression.core.interfaces import PipelineSpec
from experiments.regression.core.pipeline_impl import BaseRegressionPipeline


class CatBoostPipeline(BaseRegressionPipeline):
    """## CatBoost on mixed tabular features

    This pipeline keeps numeric and categorical columns close to their original
    form and just lets CatBoost handle the interaction learning.

    ### How the pipeline is wired

    1. `prepare_inputs` selects the current tabular view without one-hot
       encoding it.
    2. Categorical columns are normalized into explicit strings, including a
       `__missing__` token when needed.
    3. The pipeline records the categorical column indices in `fit_context`.
    4. `CatBoostRegressor` fits on the mixed dataframe directly.
    5. During cross-validation, the validation fold is passed in so CatBoost can
       use early stopping and keep the best iteration.

    ### Why?

    - We avoid one-hot encoding because CatBoost can usually handle categorical
      variables more efficiently on small tabular datasets.
    - Early stopping matters because the dataset is not large. It reduces the
      chance of running too many boosting rounds and overfitting a fold.
    - This pipeline supports all tabular benchmark views, making it the main
      nonlinear baseline across feature-set variants.
    """

    def __init__(self):
        super().__init__(
            PipelineSpec(
                name="catboost",
                family="catboost",
                supported_views=(
                    "tabular_core",
                    "tabular_sat",
                    "tabular_core_plus_viirs_s2_products",
                    "tabular_core_plus_implisat",
                ),
                prepare_mode="catboost_native",
            )
        )

    def build_estimator(self, *, seed: int, tuned_params=None):
        from catboost import CatBoostRegressor

        tuned_params = tuned_params or {}
        return CatBoostRegressor(
            loss_function="RMSE",
            random_seed=seed,
            verbose=False,
            allow_writing_files=False,
            depth=int(tuned_params.get("depth", 6)),
            learning_rate=float(tuned_params.get("learning_rate", 0.05)),
            l2_leaf_reg=float(tuned_params.get("l2_leaf_reg", 5.0)),
            iterations=int(tuned_params.get("iterations", 1000)),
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
        if X_valid is not None and y_valid is not None:
            estimator.fit(
                X_train,
                y_train,
                cat_features=fit_context["cat_features"],
                eval_set=(X_valid, y_valid),
                early_stopping_rounds=100,
                use_best_model=True,
            )
            return
        estimator.fit(
            X_train,
            y_train,
            cat_features=fit_context["cat_features"],
            verbose=False,
        )


PIPELINE = CatBoostPipeline()
