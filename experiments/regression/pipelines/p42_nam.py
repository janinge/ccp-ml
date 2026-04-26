from __future__ import annotations

import numpy as np  # required by the NAM implementation below

from experiments.regression.core.interfaces import PipelineSpec
from experiments.regression.core.pipeline_impl import BaseRegressionPipeline

# ── Verbatim NAM implementation (from Construction_cost_prediction.ipynb) ──────
import torch
import torch.nn as nn
from sklearn.base import BaseEstimator, RegressorMixin

class FeatureNet(nn.Module):
    def __init__(self, hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, hidden),   #1 input → hidden layer
            nn.ReLU(),              #non-linear activation
            nn.Linear(hidden, hidden),
            nn.ReLU(),              #more flexibility
            nn.Linear(hidden, 1)    #output single value
        )

    def forward(self, x):
        return self.net(x)          #forward pass

class NAM(nn.Module):
    def __init__(self, num_features):
        super().__init__()
        self.feature_nets = nn.ModuleList([
            FeatureNet() for _ in range(num_features)  #one net per feature
        ])
        self.bias = nn.Parameter(torch.zeros(1))  #global bias


    def forward(self, x):
        outputs = []
        for i, net in enumerate(self.feature_nets):
            xi = x[:, i].unsqueeze(1)  # take feature i
            outputs.append(net(xi))    # pass through its network
        return torch.sum(torch.cat(outputs, dim=1), dim=1) + self.bias  # sum all

class NAMRegressor(BaseEstimator, RegressorMixin):
    def __init__(self, epochs=50, lr=1e-3, batch_size=32, device="auto"):
        self.epochs = epochs
        self.lr = lr
        self.batch_size = batch_size
        self.device = device

    def fit(self, X, y):
        X = np.array(X, dtype=np.float32)  # convert to numpy
        y = np.array(y, dtype=np.float32)
        self.num_features_ = X.shape[1]
        if self.device == "auto":
            self.device_ = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        elif self.device in ("cuda", "cpu"):
            if self.device == "cuda" and not torch.cuda.is_available():
                raise RuntimeError("NAMRegressor device='cuda' requested but CUDA is not available")
            self.device_ = torch.device(self.device)
        else:
            raise ValueError("NAMRegressor device must be one of: 'auto', 'cpu', 'cuda'")

        self.model = NAM(self.num_features_).to(self.device_)  # create model
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)  # optimizer
        loss_fn = nn.MSELoss()  # loss function
        dataset = torch.utils.data.TensorDataset(
            torch.tensor(X), torch.tensor(y)
        )
        loader = torch.utils.data.DataLoader(
            dataset, batch_size=self.batch_size, shuffle=True  # batching
        )
        self.model.train()
        for _ in range(self.epochs):
            for xb, yb in loader:
                xb = xb.to(self.device_)
                yb = yb.to(self.device_)
                pred = self.model(xb).squeeze()  # predict
                loss = loss_fn(pred, yb)         # compute loss
                optimizer.zero_grad()  # reset gradients
                loss.backward()        # backprop
                optimizer.step()       # update weights
        return self


    def predict(self, X):
        X = torch.tensor(np.array(X, dtype=np.float32), device=self.device_)  # convert input
        self.model.eval()
        with torch.no_grad():  # no gradients needed
            preds = self.model(X).detach().cpu().numpy()
        return preds

# ── End of verbatim NAM implementation ─────────────────────────────────────────


_ALL_VIEWS = (
    "tabular_core",
    "tabular_sat",
    "tabular_core_plus_viirs_s2_products",
    "tabular_core_plus_implisat",
    "clay_pca",
    "satmae_pca",
    "tabular_core_plus_clay_cluster",
    "tabular_core_plus_satmae_cluster",
)


class NAMFastPipeline(BaseRegressionPipeline):
    """## Neural Additive Model — Fast (20 epochs)

    Trains a Neural Additive Model where each input feature gets its own
    small neural network (FeatureNet), and predictions are the sum of all
    per-feature outputs plus a global bias. This makes the model interpretable
    by design — each feature's contribution can be read out individually.

    This variant runs 20 training epochs for quick iteration. Use NAM Full
    for a more converged result.

    ### How the pipeline is wired

    1. `prepare_inputs` (prepare_mode="auto") median-imputes and standardizes
       all numeric columns and one-hot encodes categoricals, producing a dense
       float matrix.
    2. The dense matrix is passed directly to `NAMRegressor`, which wraps the
       PyTorch NAM as a scikit-learn estimator.

    ### Why?

    - NAMs offer additive interpretability without the linearity constraint of
      Ridge, making them a transparent alternative to black-box tree models.
    - The sklearn wrapper means the pipeline drops in without any special
      prepare_mode or fit hooks.
    - Supporting all feature views lets us assess whether satellite-derived or
      embedding features improve the additive fit.
    """

    def __init__(self):
        super().__init__(
            PipelineSpec(
                name="nam_fast",
                family="nam",
                supported_views=_ALL_VIEWS,
                nam_mode="fast",
            )
        )

    def build_estimator(self, *, seed: int, tuned_params=None):
        tuned_params = tuned_params or {}
        return NAMRegressor(
            epochs=int(tuned_params.get("epochs", 20)),
            lr=float(tuned_params.get("lr", 1e-3)),
            batch_size=int(tuned_params.get("batch_size", 32)),
            device=tuned_params.get("device", "auto"),
        )


PIPELINE = NAMFastPipeline()
