from __future__ import annotations

import inspect
from typing import Any, Mapping

import numpy as np

from .interfaces import PipelineSpec


class BaseRegressionPipeline:
    def __init__(self, spec: PipelineSpec):
        self.spec = spec

    @property
    def explanation_markdown(self) -> str:
        doc = inspect.getdoc(self.__class__)
        if doc:
            return doc
        return (
            f"## `{self.spec.name}`\n\n"
            "No pipeline explanation has been written yet."
        )

    def build_estimator(
        self,
        *,
        seed: int,
        tuned_params: Mapping[str, Any] | None = None,
    ) -> Any:
        raise NotImplementedError

    def fit(
        self,
        estimator: Any,
        X_train: Any,
        y_train: Any,
        *,
        fit_context: Mapping[str, Any],
        X_valid: Any | None = None,
        y_valid: Any | None = None,
    ) -> None:
        estimator.fit(X_train, y_train)

    def predict(self, estimator: Any, X: Any) -> np.ndarray:
        return np.asarray(estimator.predict(X), dtype=float).ravel()
