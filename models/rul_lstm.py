"""Remaining-useful-life regressor with a Gaussian output head.

The head predicts a distribution, not a point: mean mu and variance var,
trained by Gaussian negative log-likelihood.

This is a deliberate design decision, not a flourish. It gives the model a
well-defined log-likelihood log p(y | x), which means the unlearning
objectives developed for language models — gradient ascent, gradient
difference and negative preference optimisation, all of which are written in
terms of log-probabilities — port to this regression setting with only a
change of likelihood function. A plain MSE head would have no log-probability
and NPO in particular would have to be reinvented.

It also yields calibrated predictive uncertainty, which is independently
useful when the output drives a maintenance decision.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class RULLSTM(nn.Module):
    """Sequence model over a window of sensor readings -> Gaussian over RUL."""

    def __init__(self, n_features: int, hidden: int = 96, layers: int = 2,
                 dropout: float = 0.2, min_variance: float = 1e-4):
        super().__init__()
        self.min_variance = float(min_variance)
        self.lstm = nn.LSTM(
            input_size=n_features,
            hidden_size=hidden,
            num_layers=layers,
            batch_first=True,
            dropout=dropout if layers > 1 else 0.0,
        )
        self.norm = nn.LayerNorm(hidden)
        self.head_mu = nn.Sequential(
            nn.Linear(hidden, hidden // 2), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(hidden // 2, 1),
        )
        self.head_logvar = nn.Sequential(
            nn.Linear(hidden, hidden // 2), nn.ReLU(),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """x: (batch, window, n_features) -> (mu, var), each (batch,)."""
        out, _ = self.lstm(x)
        h = self.norm(out[:, -1, :])          # last timestep of the window
        mu = self.head_mu(h).squeeze(-1)
        logvar = self.head_logvar(h).squeeze(-1).clamp(-8.0, 8.0)
        var = logvar.exp() + self.min_variance
        return mu, var


# --------------------------------------------------------------- likelihood
def gaussian_nll(mu: torch.Tensor, var: torch.Tensor,
                 y: torch.Tensor) -> torch.Tensor:
    """Per-example negative log-likelihood. Keep it per-example (no mean) so
    the unlearning objectives can weight individual examples.

    This is the true likelihood and is what verification and the unlearning
    objectives use. For *training* see beta_nll below.
    """
    return 0.5 * (torch.log(2 * math.pi * var) + (y - mu) ** 2 / var)


def beta_nll(mu: torch.Tensor, var: torch.Tensor, y: torch.Tensor,
             beta: float = 0.5) -> torch.Tensor:
    """beta-NLL training loss (Seitzer et al., ICLR 2022).

    Plain Gaussian NLL divides the squared error by the predicted variance, so
    examples the model is unsure about contribute almost no gradient to the
    mean. The mean then underfits while the variance absorbs the error, and
    validation NLL stops tracking model quality at all — which is exactly
    what was observed here: RMSE improved steadily from 35 to 17 while NLL
    bounced around its epoch-2 minimum.

    Weighting each example by a detached var**beta cancels that suppression.
    beta=0 is plain NLL, beta=1 recovers MSE-like gradients for the mean;
    0.5 is the recommended compromise and keeps the variance head calibrated.

    Used for training only. Verification and unlearning use the true
    likelihood above, so nothing downstream inherits this weighting.
    """
    return (var.detach() ** beta) * gaussian_nll(mu, var, y)


def log_prob(model: nn.Module, x: torch.Tensor,
             y: torch.Tensor) -> torch.Tensor:
    """log p(y | x) under the model. This single function is what lets the
    language-model unlearning objectives operate unchanged on RUL data."""
    mu, var = model(x)
    return -gaussian_nll(mu, var, y)


def rmse(mu: torch.Tensor, y: torch.Tensor) -> float:
    return float(torch.sqrt(torch.mean((mu - y) ** 2)))


def build(adapter, n_features: int) -> RULLSTM:
    cfg = adapter.cfg["model"]
    return RULLSTM(
        n_features=n_features,
        hidden=int(cfg["hidden"]),
        layers=int(cfg["layers"]),
        dropout=float(cfg["dropout"]),
        min_variance=float(cfg["min_variance"]),
    )
