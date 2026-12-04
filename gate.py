"""Acceptance and deployment gate.

The gate is the difference between measuring forgetting and enforcing it.

An updated model is admitted to the inference path only when forgetting,
retention, relearning resistance and membership indistinguishability all pass
simultaneously. If any fails, the request goes back to the unlearning engine
at a higher strength and the previously deployed model stays in service — so
condition monitoring of every asset continues uninterrupted while the erasure
request is being worked.

This is what a system that merely reports metrics cannot do: refuse.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field

from verify.metrics import VerificationReport


@dataclass
class GateDecision:
    accepted: bool
    reasons: list[str] = field(default_factory=list)
    checks: dict = field(default_factory=dict)

    def summary(self) -> str:
        if self.accepted:
            return "ACCEPTED — released to inference path"
        return "REJECTED — " + "; ".join(self.reasons)


def evaluate(report: VerificationReport, cfg: dict,
             sensitivity: str = "SD3") -> GateDecision:
    """Thresholds are selected by the sensitivity tier of the withdrawn data:
    a legal classification choosing a numerical acceptance standard."""
    g = cfg["gate"]
    if "tiers" in g:
        g = g["tiers"][sensitivity]
    checks, reasons = {}, []

    def check(name: str, value: float, ok: bool, want: str):
        checks[name] = {"value": (None if value != value else round(value, 4)),
                        "requirement": want, "pass": bool(ok)}
        if not ok:
            reasons.append(f"{name}={value:.3f} fails {want}")

    check("forget_score", report.forget_score,
          report.forget_score >= g["min_forget_score"],
          f">= {g['min_forget_score']}")
    check("utility_score", report.utility_score,
          report.utility_score >= g["min_utility_score"],
          f">= {g['min_utility_score']}")
    check("trust", report.trust, report.trust >= g["min_trust"],
          f">= {g['min_trust']}")

    if report.relearn_excess == report.relearn_excess:   # not NaN
        check("relearn_excess", report.relearn_excess,
              report.relearn_excess <= g["max_relearn_excess"],
              f"<= {g['max_relearn_excess']}")
    if report.mia_auc == report.mia_auc:
        check("mia_auc", report.mia_auc, report.mia_auc <= g["max_mia_auc"],
              f"<= {g['max_mia_auc']}")

    return GateDecision(accepted=not reasons, reasons=reasons, checks=checks)


def feasibility(sep, cfg: dict, sensitivity: str) -> tuple[bool, str]:
    """Apply the tier's separability policy. Returns (blocked, note)."""
    g = cfg["gate"]
    tier = g["tiers"][sensitivity] if "tiers" in g else g
    required = bool(tier.get("require_separability", True))
    if sep.feasible:
        return False, f"separable ({sep.separability:.3f})"
    if required:
        return True, (f"refused before unlearning: separability "
                      f"{sep.separability:.3f} < {sep.threshold}, so the "
                      f"owner's influence cannot be removed without "
                      f"degrading owners with the same physics; route to "
                      f"retraining")
    return False, (f"advisory: separability {sep.separability:.3f} < "
                   f"{sep.threshold}; tier {sensitivity} accepts suppression")


@dataclass
class ComplianceRecord:
    """The artefact a data-protection officer can act on."""

    request_owner: str
    unlearning_group: str
    sensitivity: str
    resolve_ms: float
    assets_removed: int
    readings_removed: int
    assets_retained: int
    method: str
    strength: float
    attempts: int
    verification: dict
    gate: dict
    accepted: bool
    unlearn_seconds: float
    retrain_seconds_avoided: float
    monitoring_interrupted: bool
    separability: float | None = None
    feasibility_note: str = ""
    timestamp: float = field(default_factory=time.time)

    def save(self, path: str) -> None:
        with open(path, "w") as fh:
            json.dump(asdict(self), fh, indent=2)

    def render(self) -> str:
        speedup = (self.retrain_seconds_avoided / self.unlearn_seconds
                   if self.unlearn_seconds > 0 else float("nan"))
        lines = [
            "=" * 66,
            "  ERASURE DECISION RECORD",
            "=" * 66,
            f"  Requesting party      : {self.request_owner}",
            f"  Unlearning group      : {self.unlearning_group} "
            f"({self.sensitivity})",
            f"  Scope resolved in     : {self.resolve_ms:.1f} ms",
            f"  Assets removed        : {self.assets_removed}",
            f"  Readings removed      : {self.readings_removed}",
            f"  Assets retained       : {self.assets_retained}",
            f"  Separability          : {self.feasibility_note or 'n/a'}",
            "",
            f"  Procedure             : {self.method} at strength "
            f"{self.strength}",
            f"  Attempts required     : {self.attempts}",
            "",
            "  VERIFICATION",
        ]
        v = self.verification
        lines += [
            f"    ForgetScore         : {v['F']:.3f}",
            f"    UtilityScore        : {v['U']:.3f}",
            f"    Trust               : {v['trust']:.3f}",
            f"    Relearn recovered   : {v['relearn_recovered']}"
            if v.get("relearn_recovered") is not None else
            "    Relearn recovered   : n/a",
            f"    Membership AUC      : {v['mia_auc']}"
            if v.get("mia_auc") is not None else
            "    Membership AUC      : n/a",
            "",
            f"  Gate decision         : "
            f"{'ACCEPTED' if self.accepted else 'REJECTED'}",
            "",
            "  OPERATIONAL COST",
            f"    Selective removal   : {self.unlearn_seconds:.1f} s",
            f"    Full retraining     : {self.retrain_seconds_avoided:.1f} s",
            f"    Speed-up            : {speedup:.1f}x",
            f"    Monitoring halted   : "
            f"{'yes' if self.monitoring_interrupted else 'no'}",
            "=" * 66,
        ]
        return "\n".join(lines)
