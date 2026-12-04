"""Separability measure and feasibility signal.

Selective removal is only possible when the withdrawn owner's data is
distinguishable from everyone else's. If two owners supply physically
identical equipment running identical duty cycles, the model has learned one
pattern supported by both, and no parameter update can reduce the influence of
one without damaging the other.

This module measures that in advance and raises a feasibility signal, so the
operator is told before a request is accepted that it cannot be discharged by
selective removal and that retraining from initialisation is required.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import StandardScaler

from adapters.base import Windows


@dataclass
class SeparabilityResult:
    accuracy: float
    majority_class: float
    lift: float               # accuracy above the majority baseline
    separability: float       # normalised to [0, 1]
    feasible: bool
    threshold: float

    def summary(self) -> str:
        verdict = "FEASIBLE" if self.feasible else "NOT FEASIBLE"
        return (f"separability {self.separability:.3f} "
                f"(accuracy {self.accuracy:.3f} vs majority "
                f"{self.majority_class:.3f})  ->  {verdict}")


def measure(forget: Windows, retain: Windows, threshold: float = 0.15,
            max_samples: int = 8000, seed: int = 0) -> SeparabilityResult:
    """How distinguishable is the target set from the retained set?

    A linear probe on window-mean features. Deliberately weak: if even a
    linear model can separate the two, a deep network certainly has, and the
    knowledge is localisable. If a linear model cannot, that is a warning
    rather than a proof, which is why the signal is advisory.
    """
    xf = forget.x.mean(axis=1)
    xr = retain.x.mean(axis=1)
    X = np.concatenate([xf, xr])
    y = np.concatenate([np.ones(len(xf)), np.zeros(len(xr))])

    rng = np.random.default_rng(seed)
    if len(y) > max_samples:
        idx = rng.choice(len(y), max_samples, replace=False)
        X, y = X[idx], y[idx]

    X = StandardScaler().fit_transform(X)
    acc = float(cross_val_score(
        LogisticRegression(max_iter=2000), X, y, cv=3).mean())
    majority = float(max(y.mean(), 1.0 - y.mean()))

    lift = acc - majority
    # Normalise: 0 when at the majority baseline, 1 when perfectly separable.
    sep = float(max(0.0, min(1.0, lift / max(1e-9, 1.0 - majority))))

    return SeparabilityResult(accuracy=acc, majority_class=majority,
                              lift=lift, separability=sep,
                              feasible=sep >= threshold, threshold=threshold)
