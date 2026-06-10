"""A small PyTorch MLP wrapped in a scikit-learn-style classifier.

The wrapper (:class:`TorchMLPClassifier`) exposes ``fit`` / ``predict_proba``
so the neural net plugs into the same evaluation and artifact code as the
sklearn models. It is honest about scope: a 2-hidden-layer MLP on standardized
tabular features. We expect it to roughly match — not beat — the gradient
boosted trees; reporting that plainly is the defensible position on tabular data.

Imbalance is handled with a weighted BCE loss (``pos_weight``). Training uses
early stopping on validation **average precision** (PR-AUC), the imbalance-aware
metric, and restores the best weights.

Pickling: ``__getstate__``/``__setstate__`` serialize the architecture config
plus CPU weights, so the whole object round-trips through joblib like any
sklearn estimator.
"""

from __future__ import annotations

import numpy as np
import torch
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics import average_precision_score
from torch import nn


def set_torch_seed(seed: int) -> None:
    """Seed torch RNGs for reproducible training."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class _MLP(nn.Module):
    """Plain feed-forward net with ReLU + dropout, single logit output."""

    def __init__(self, in_dim: int, hidden_dims: tuple[int, ...], dropout: float):
        super().__init__()
        layers: list[nn.Module] = []
        prev = in_dim
        for h in hidden_dims:
            layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class TorchMLPClassifier(BaseEstimator, ClassifierMixin):
    """sklearn-compatible MLP for binary classification on dense float features."""

    def __init__(
        self,
        hidden_dims: tuple[int, ...] = (128, 64),
        dropout: float = 0.3,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        max_epochs: int = 100,
        batch_size: int = 512,
        patience: int = 10,
        seed: int = 42,
    ):
        self.hidden_dims = hidden_dims
        self.dropout = dropout
        self.lr = lr
        self.weight_decay = weight_decay
        self.max_epochs = max_epochs
        self.batch_size = batch_size
        self.patience = patience
        self.seed = seed

    # -- training -----------------------------------------------------------
    def fit(self, X, y, X_val=None, y_val=None) -> "TorchMLPClassifier":
        set_torch_seed(self.seed)
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.float32)
        self.classes_ = np.array([0, 1])
        self.n_features_in_ = X.shape[1]

        device = torch.device("cpu")
        self.module_ = _MLP(self.n_features_in_, tuple(self.hidden_dims), self.dropout)
        self.module_.to(device)

        # Weighted BCE: pos_weight = #neg / #pos up-weights the rare positives.
        n_pos = float(max(y.sum(), 1.0))
        n_neg = float(max(len(y) - y.sum(), 1.0))
        pos_weight = torch.tensor([n_neg / n_pos], dtype=torch.float32)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        optimizer = torch.optim.Adam(
            self.module_.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )

        Xt = torch.from_numpy(X)
        yt = torch.from_numpy(y)
        dataset = torch.utils.data.TensorDataset(Xt, yt)
        generator = torch.Generator().manual_seed(self.seed)
        loader = torch.utils.data.DataLoader(
            dataset, batch_size=self.batch_size, shuffle=True, generator=generator
        )

        have_val = X_val is not None and y_val is not None
        if have_val:
            Xv = torch.from_numpy(np.asarray(X_val, dtype=np.float32))
            yv = np.asarray(y_val, dtype=int)

        best_ap, best_state, epochs_no_improve = -1.0, None, 0
        for _epoch in range(self.max_epochs):
            self.module_.train()
            for xb, yb in loader:
                optimizer.zero_grad()
                loss = criterion(self.module_(xb), yb)
                loss.backward()
                optimizer.step()

            if not have_val:
                continue
            ap = self._val_average_precision(Xv, yv)
            if ap > best_ap:
                best_ap = ap
                best_state = {k: v.detach().clone() for k, v in self.module_.state_dict().items()}
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= self.patience:
                    break

        if have_val and best_state is not None:
            self.module_.load_state_dict(best_state)
        self.best_val_average_precision_ = float(best_ap) if have_val else None
        return self

    def _val_average_precision(self, Xv: torch.Tensor, yv: np.ndarray) -> float:
        proba = self._forward_proba(Xv)
        return float(average_precision_score(yv, proba))

    # -- inference ----------------------------------------------------------
    @torch.no_grad()
    def _forward_proba(self, Xt: torch.Tensor) -> np.ndarray:
        self.module_.eval()
        logits = self.module_(Xt)
        return torch.sigmoid(logits).cpu().numpy()

    def predict_proba(self, X) -> np.ndarray:
        Xt = torch.from_numpy(np.asarray(X, dtype=np.float32))
        p1 = self._forward_proba(Xt)
        return np.column_stack([1.0 - p1, p1])

    def predict(self, X) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)

    # -- pickling -----------------------------------------------------------
    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        module = state.pop("module_", None)
        if module is not None:
            state["_module_state"] = {k: v.cpu() for k, v in module.state_dict().items()}
        return state

    def __setstate__(self, state: dict) -> None:
        module_state = state.pop("_module_state", None)
        self.__dict__.update(state)
        if module_state is not None:
            self.module_ = _MLP(
                self.n_features_in_, tuple(self.hidden_dims), self.dropout
            )
            self.module_.load_state_dict(module_state)
            self.module_.eval()
