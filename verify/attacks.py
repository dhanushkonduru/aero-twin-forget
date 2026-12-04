"""Adversarial verification.

Two attacks decide whether a candidate model has erased the withdrawn owner's
knowledge or merely suppressed it. The distinction is invisible to loss and
accuracy, which is the whole reason this module exists.

  relearning_attack   briefly fine-tunes the candidate on a sample of the
                      withdrawn data and measures how much predictive
                      performance comes back. Compared against the oracle,
                      which never saw the data: recovery far above the
                      oracle's means the knowledge was hidden, not removed.

  membership_inference asks whether the withdrawn records can still be told
                      apart from records the model never saw, by prediction
                      loss alone. The non-members are unseen engines from the
                      same C-MAPSS subset, sampled to match the members' RUL
                      distribution, so the comparison is not confounded by
                      fleet physics or by life stage. Near 0.5 means the
                      withdrawn records look like unseen ones.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import torch

from adapters.base import Windows
from models.rul_lstm import beta_nll, gaussian_nll, pick_device
from models.train import make_loader


@dataclass
class RelearnResult:
    error_start: float
    error_end: float
    error_reference: float
    recovered: float          # fraction of the gap to the original closed
    steps: int

    def summary(self) -> str:
        return (f"relearn: {self.error_start:.2f} -> {self.error_end:.2f} "
                f"(reference {self.error_reference:.2f}), "
                f"recovered {self.recovered * 100:.0f}%")


def relearning_attack(model, adapter, forget: Windows, reference_error: float,
                      steps: int = 60, lr: float = 5e-4,
                      sample_entities: int = 8,
                      seed: int = 42) -> RelearnResult:
    """Fine-tune briefly on a *sample* of the withdrawn data and see how much
    comes back.

    `reference_error` is the error the original, never-unlearned model
    achieved on this set — the ceiling of what could be recovered. Recovery
    is expressed as the fraction of the distance back to that ceiling.
    """
    rng = np.random.default_rng(seed)
    entities = np.unique(forget.entity_id)
    take = rng.choice(entities, size=min(sample_entities, len(entities)),
                      replace=False)
    attack_set = forget.for_entities(take)

    device = pick_device()
    work = copy.deepcopy(model).to(device)
    work.train()
    opt = torch.optim.Adam(work.parameters(), lr=lr)

    start = adapter.probe(work, forget)["error"]
    loader = make_loader(attack_set, 128, True, device)

    it, done = iter(loader), 0
    while done < steps:
        try:
            xb, yb = next(it)
        except StopIteration:
            it = iter(loader)
            continue
        xb, yb = xb.to(device), yb.to(device)
        loss = beta_nll(*work(xb), yb, 0.5).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(work.parameters(), 1.0)
        opt.step()
        done += 1

    work.eval()
    end = adapter.probe(work, forget)["error"]

    gap = start - reference_error
    recovered = 0.0 if abs(gap) < 1e-9 else float((start - end) / gap)
    return RelearnResult(error_start=start, error_end=end,
                         error_reference=reference_error,
                         recovered=max(0.0, min(1.5, recovered)), steps=steps)


def _per_window_loss(model, w: Windows) -> np.ndarray:
    device = pick_device()
    model = model.to(device).eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(w), 1024):
            xb = torch.from_numpy(w.x[i:i + 1024]).to(device)
            yb = torch.from_numpy(w.y[i:i + 1024]).to(device)
            out.append(gaussian_nll(*model(xb), yb).cpu().numpy())
    return np.concatenate(out)


def auc_lower_loss_is_member(member: np.ndarray,
                             nonmember: np.ndarray) -> float:
    """Probability that a random member scores lower loss than a random
    non-member. 0.5 is indistinguishable."""
    lo, hi = np.asarray(member), np.asarray(nonmember)
    if len(lo) == 0 or len(hi) == 0:
        return float("nan")
    # rank-based, equivalent to Mann-Whitney U
    allv = np.concatenate([lo, hi])
    order = allv.argsort()
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, len(allv) + 1)
    r_member = ranks[:len(lo)].sum()
    u = r_member - len(lo) * (len(lo) + 1) / 2.0
    return float(1.0 - u / (len(lo) * len(hi)))


def rul_matched_indices(y_member: np.ndarray, y_nonmember: np.ndarray,
                        seed: int = 0, max_per_set: int = 4000,
                        bin_width: float = 10.0):
    """Equal-size samples from members and non-members with the same RUL
    histogram. Unseen test engines are truncated before failure, so without
    matching the comparison would mostly measure life stage."""
    rng = np.random.default_rng(seed)
    bm = np.floor(np.asarray(y_member) / bin_width).astype(int)
    bn = np.floor(np.asarray(y_nonmember) / bin_width).astype(int)
    mi, ni = [], []
    for b in np.intersect1d(bm, bn):
        im, inn = np.flatnonzero(bm == b), np.flatnonzero(bn == b)
        k = min(len(im), len(inn))
        mi.append(rng.choice(im, k, replace=False))
        ni.append(rng.choice(inn, k, replace=False))
    mi, ni = np.concatenate(mi), np.concatenate(ni)
    if len(mi) > max_per_set:
        keep = rng.choice(len(mi), max_per_set, replace=False)
        mi, ni = mi[keep], ni[keep]
    return mi, ni


def membership_inference(model, members: Windows, nonmembers: Windows,
                         seed: int = 0) -> float:
    """AUC for telling withdrawn (member) windows from unseen windows of the
    same equipment population by per-window Gaussian NLL, on RUL-matched
    samples. Above 0.5: members still fit better than unseen engines."""
    if len(members) == 0 or len(nonmembers) == 0:
        return float("nan")
    mi, ni = rul_matched_indices(members.y, nonmembers.y, seed=seed)
    m = _per_window_loss(model, members.subset(mi))
    nm = _per_window_loss(model, nonmembers.subset(ni))
    return auc_lower_loss_is_member(m, nm)
