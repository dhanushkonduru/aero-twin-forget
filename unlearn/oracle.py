"""Retrain-from-scratch oracle.

The oracle is a model trained from initialisation on the retained data only.
It is the only construction that removes a withdrawn owner's influence with
certainty, and it is never deployed — it is too expensive to run per request,
which is the entire reason the rest of this system exists.

Its job is to define the target. The oracle's behaviour on the withdrawn
owner's assets is what genuine absence looks like:

  * its prediction error on the forget set is the level a successfully
    unlearned model should approach;
  * its recovery under a relearning attack is the floor below which a
    candidate cannot honestly claim erasure;
  * its membership-inference discrimination is the reference for privacy.

Every measurement in the verification engine is a comparison against it.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import torch

from adapters.base import Windows
from models.train import TrainResult, train


@dataclass
class OracleResult:
    """A trained oracle plus the reference points it establishes."""

    training: TrainResult
    unlearning_group: str
    forget_entities: list[int]
    retain_entities: list[int]
    forget_metrics: dict = field(default_factory=dict)
    retain_metrics: dict = field(default_factory=dict)
    seconds: float = 0.0

    @property
    def model(self):
        return self.training.model

    @property
    def forget_error(self) -> float:
        """The reference level of prediction error on assets the model has
        genuinely never seen."""
        return float(self.forget_metrics["error"])

    @property
    def retain_error(self) -> float:
        return float(self.retain_metrics["error"])

    def summary(self) -> str:
        return (f"oracle for {self.unlearning_group}: "
                f"forget-set error {self.forget_error:.2f}, "
                f"retain-set error {self.retain_error:.2f}, "
                f"trained in {self.seconds:.1f}s")


def train_oracle(adapter, windows: Windows, forget_entities,
                 unlearning_group: str = "", seed: int | None = None,
                 verbose: bool = True) -> OracleResult:
    """Train from initialisation on everything except `forget_entities`.

    Note what is *not* done here: the forget windows are excluded from the
    training set entirely, rather than the model being modified afterwards.
    That is what makes this the gold standard and also what makes it
    impractical in production — every request would mean a full retrain and a
    corresponding interruption to condition monitoring.
    """
    forget_entities = sorted(set(int(e) for e in forget_entities))
    all_entities = sorted(set(int(e) for e in windows.entity_id.tolist()))
    retain_entities = [e for e in all_entities if e not in set(forget_entities)]

    forget_w = windows.for_entities(forget_entities)
    retain_w = windows.for_entities(retain_entities)

    if verbose:
        print(f"oracle: training on {len(retain_w)} retained windows "
              f"({len(retain_entities)} assets); "
              f"{len(forget_w)} windows from {len(forget_entities)} assets "
              f"withheld entirely")

    t0 = time.perf_counter()
    training = train(adapter, retain_w, seed=seed, verbose=verbose)
    elapsed = time.perf_counter() - t0

    result = OracleResult(
        training=training,
        unlearning_group=unlearning_group,
        forget_entities=forget_entities,
        retain_entities=retain_entities,
        forget_metrics=adapter.probe(training.model, forget_w),
        retain_metrics=adapter.probe(training.model, retain_w),
        seconds=elapsed,
    )
    return result


def save(result: OracleResult, path: str, n_features: int) -> None:
    torch.save({
        "state_dict": result.model.state_dict(),
        "n_features": n_features,
        "unlearning_group": result.unlearning_group,
        "forget_entities": result.forget_entities,
        "seconds": result.seconds,
    }, path)
