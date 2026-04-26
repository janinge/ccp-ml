from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Mapping, Protocol


@dataclass(frozen=True)
class PipelineSpec:
    name: str
    family: str
    supported_views: tuple[str, ...]
    requires_opt_in: bool = False
    pca_components: int | None = None
    prepare_mode: str = "auto"
    tabpfn_mode: str | None = None
    nam_mode: str | None = None


@dataclass(frozen=True)
class ProgressEvent:
    completed: int
    total: int
    phase: str
    pipeline_name: str
    fold_label: str
    trial_index: int | None = None


ProgressCallback = Callable[[ProgressEvent], None]


class RegressionPipeline(Protocol):
    spec: PipelineSpec
    explanation_markdown: str

    def build_estimator(
        self,
        *,
        seed: int,
        tuned_params: Mapping[str, Any] | None = None,
    ) -> Any: ...

    def fit(
        self,
        estimator: Any,
        X_train: Any,
        y_train: Any,
        *,
        fit_context: Mapping[str, Any],
        X_valid: Any | None = None,
        y_valid: Any | None = None,
    ) -> None: ...

    def predict(self, estimator: Any, X: Any) -> Any: ...
