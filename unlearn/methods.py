"""Selective unlearning procedures.

Three procedures, all operating on the same interface: a trained model, a
forget set, a retain set and a strength parameter. None of them retrains from
initialisation.

All three are written in terms of log p(y | x). That is only possible because
the RUL head predicts a Gaussian rather than a point estimate — which is why
objectives designed for language models transfer here with no redesign.
"""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F

from adapters.base import Windows
from models.rul_lstm import gaussian_nll, pick_device
from models.train import make_loader


@dataclass
class UnlearnResult:
    model: torch.nn.Module
    method: str
    strength: float
    steps: int
    seconds: float
    forget_error_before: float = 0.0
    forget_error_after: float = 0.0
    retain_error_before: float = 0.0
    retain_error_after: float = 0.0
    trace: list[dict] = field(default_factory=list)
    rolled_back: bool = False

    def summary(self) -> str:
        return (f"{self.method:<20s} strength={self.strength:<5.2f} "
                f"forget {self.forget_error_before:6.2f} -> "
                f"{self.forget_error_after:6.2f}   "
                f"retain {self.retain_error_before:6.2f} -> "
                f"{self.retain_error_after:6.2f}   "
                f"({self.seconds:.1f}s{', ROLLED BACK' if self.rolled_back else ''})")


def _forever(loader):
    while True:
        for b in loader:
            yield b


def _logp(model, xb, yb):
    mu, var = model(xb)
    return -gaussian_nll(mu, var, yb)


def _steps_for(strength: float, base: int) -> int:
    """The sensitivity tier selects the operating point. Higher sensitivity
    means a longer, more aggressive removal."""
    return max(1, int(round(base * strength)))


def unlearn(model, adapter, forget: Windows, retain: Windows,
            method: str = "npo", strength: float = 1.0,
            base_steps: int = 120, lr: float = 2e-5,
            ref_model=None, utility_floor: float | None = None,
            verbose: bool = False) -> UnlearnResult:
    """Apply a parameter-update procedure that reduces the influence of
    `forget` while preserving performance on `retain`.

    utility_floor: if the retain-set error rises above this, the procedure
    rolls back to the last acceptable checkpoint. Without it, gradient ascent
    will happily destroy the model to achieve forgetting.
    """
    device = pick_device()
    model = model.to(device)
    work = copy.deepcopy(model).to(device)
    work.train()

    steps = _steps_for(strength, base_steps)
    opt = torch.optim.Adam(work.parameters(), lr=lr)

    f_loader = make_loader(forget, 128, True, device)
    r_loader = make_loader(retain, 128, True, device)
    f_iter, r_iter = _forever(f_loader), _forever(r_loader)

    before_f = adapter.probe(model, forget)["error"]
    before_r = adapter.probe(model, retain)["error"]

    # Tracing on the full retain set (tens of thousands of windows) dominates
    # runtime, so the in-loop checks use a fixed subsample. The reported
    # before/after figures are always measured on the full sets.
    rng = np.random.default_rng(0)
    fs = forget.subset(rng.choice(len(forget), min(2000, len(forget)), replace=False))
    rs = retain.subset(rng.choice(len(retain), min(3000, len(retain)), replace=False))

    for p in work.parameters():
        p.requires_grad_(True)

    if ref_model is not None:
        # Deep-copy before freezing: ref_model is usually the caller's
        # baseline, and freezing it in place would silently disable gradients
        # for every later call that deep-copies from the same object.
        ref_model = copy.deepcopy(ref_model).to(device).eval()
        for p in ref_model.parameters():
            p.requires_grad_(False)

    beta = 0.4                      # NPO temperature
    trace, best_state, rolled = [], None, False
    t0 = time.perf_counter()

    for step in range(1, steps + 1):
        xf, yf = next(f_iter)
        xf, yf = xf.to(device), yf.to(device)

        if method == "gradient_ascent":
            # Maximise loss on the forget set. Nothing anchors the rest of
            # the model, which is why it tends to take utility with it.
            loss = -gaussian_nll(*work(xf), yf).mean()

        elif method == "gradient_difference":
            # Ascent on forget, descent on a retained anchor.
            xr, yr = next(r_iter)
            xr, yr = xr.to(device), yr.to(device)
            loss = (-gaussian_nll(*work(xf), yf).mean()
                    + gaussian_nll(*work(xr), yr).mean())

        elif method == "npo":
            # Negative preference optimisation: push the forget set's
            # likelihood below a frozen reference, but with a bounded,
            # self-limiting objective that saturates instead of diverging.
            lp = _logp(work, xf, yf)
            with torch.no_grad():
                lp_ref = _logp(ref_model, xf, yf)
            loss = (2.0 / beta) * F.softplus(beta * (lp - lp_ref)).mean()
            # Retain anchor keeps the rest of the fleet intact.
            xr, yr = next(r_iter)
            xr, yr = xr.to(device), yr.to(device)
            loss = loss + gaussian_nll(*work(xr), yr).mean()

        else:
            raise ValueError(f"unknown method {method!r}")

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(work.parameters(), 1.0)
        opt.step()

        if step % max(1, steps // 10) == 0 or step == steps:
            fe = adapter.probe(work, fs)["error"]
            re = adapter.probe(work, rs)["error"]
            trace.append({"step": step, "forget_error": fe, "retain_error": re})
            work.train()
            if verbose:
                print(f"    step {step:4d}  forget {fe:7.2f}  retain {re:7.2f}")
            if utility_floor is not None and re <= utility_floor:
                best_state = {k: v.detach().cpu().clone()
                              for k, v in work.state_dict().items()}
            elif utility_floor is not None and best_state is not None:
                # Utility has gone past the floor; stop and keep the last
                # acceptable state rather than continuing to damage the model.
                work.load_state_dict(best_state)
                rolled = True
                break

    elapsed = time.perf_counter() - t0
    work.eval()

    return UnlearnResult(
        model=work, method=method, strength=strength, steps=step,
        seconds=elapsed,
        forget_error_before=before_f, forget_error_after=adapter.probe(work, forget)["error"],
        retain_error_before=before_r, retain_error_after=adapter.probe(work, retain)["error"],
        trace=trace, rolled_back=rolled,
    )


METHODS = ("gradient_ascent", "gradient_difference", "npo")
