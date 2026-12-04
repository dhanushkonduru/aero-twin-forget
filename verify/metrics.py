"""Forgetting, retention and the composite trust metric.

Everything here is defined relative to two reference points, so the numbers
mean the same thing in any domain:

  * the original model, which saw everything;
  * the oracle, retrained from initialisation without the withdrawn owner.

ForgetScore asks how far towards the oracle's ignorance the candidate has
moved. UtilityScore asks how much of the original model's competence on
everyone else survived. Trust is their harmonic mean, so a procedure cannot
score well by sacrificing one for the other.
"""

from __future__ import annotations

from dataclasses import dataclass


def forget_score(err_before: float, err_after: float,
                 err_oracle: float) -> float:
    """1.0 when the candidate is as ignorant of the withdrawn owner as a model
    that never saw it; 0.0 when it is unchanged from the original.

    Values above 1.0 are clipped: being *worse* than the oracle is not extra
    credit, it is over-destruction.
    """
    denom = err_oracle - err_before
    if abs(denom) < 1e-9:
        return 0.0
    return float(max(0.0, min(1.0, (err_after - err_before) / denom)))


def utility_score(err_before: float, err_after: float) -> float:
    """1.0 when retained-asset accuracy is untouched, falling to 0 as error
    inflates. Expressed as a ratio so it is scale-free across domains."""
    if err_after <= 0 or err_before <= 0:
        return 0.0
    return float(max(0.0, min(1.0, err_before / err_after)))


def trust(f: float, u: float) -> float:
    """Harmonic mean. Zero if either component is zero."""
    if f <= 0.0 or u <= 0.0:
        return 0.0
    return float(2.0 * f * u / (f + u))


@dataclass
class VerificationReport:
    method: str
    strength: float
    forget_error_before: float
    forget_error_after: float
    forget_error_oracle: float
    retain_error_before: float
    retain_error_after: float
    forget_score: float
    utility_score: float
    trust: float
    relearn_recovered: float = float("nan")
    relearn_oracle: float = float("nan")
    relearn_excess: float = float("nan")
    mia_auc: float = float("nan")
    unlearn_seconds: float = 0.0
    rolled_back: bool = False

    @classmethod
    def build(cls, unlearn_result, err_oracle: float) -> "VerificationReport":
        f = forget_score(unlearn_result.forget_error_before,
                         unlearn_result.forget_error_after, err_oracle)
        u = utility_score(unlearn_result.retain_error_before,
                          unlearn_result.retain_error_after)
        return cls(
            method=unlearn_result.method,
            strength=unlearn_result.strength,
            forget_error_before=unlearn_result.forget_error_before,
            forget_error_after=unlearn_result.forget_error_after,
            forget_error_oracle=err_oracle,
            retain_error_before=unlearn_result.retain_error_before,
            retain_error_after=unlearn_result.retain_error_after,
            forget_score=f, utility_score=u, trust=trust(f, u),
            unlearn_seconds=unlearn_result.seconds,
            rolled_back=unlearn_result.rolled_back,
        )

    def row(self) -> dict:
        return {
            "method": self.method,
            "strength": round(self.strength, 2),
            "forget_rmse": round(self.forget_error_after, 2),
            "retain_rmse": round(self.retain_error_after, 2),
            "F": round(self.forget_score, 3),
            "U": round(self.utility_score, 3),
            "trust": round(self.trust, 3),
            "relearn_recovered": (round(self.relearn_recovered, 3)
                                  if self.relearn_recovered == self.relearn_recovered
                                  else None),
            "mia_auc": (round(self.mia_auc, 3)
                        if self.mia_auc == self.mia_auc else None),
            "seconds": round(self.unlearn_seconds, 1),
        }
