"""Knowledge attribution engine (component 160).

Answers, for a given prediction: which assets, which sensor channels, and
whose data drove it — with an influence weight on each.

Two roles, and it matters that they are separate:

  * Evidence. The compliance certificate must state what was removed and why
    it qualified. Attribution supplies that justification.
  * Not discovery. The target set of an erasure request is resolved by indexed
    lookup of provenance recorded at ingestion, never by attribution. This is
    the distinction from prior art that identifies removal candidates by
    similarity search over training data.

Three techniques are provided because they trade fidelity against cost
differently and the right choice is empirical.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import torch

from adapters.base import Windows
from models.rul_lstm import gaussian_nll, pick_device


@dataclass
class ChannelAttribution:
    channel: int
    influence: float


@dataclass
class OwnerAttribution:
    owner: str
    unlearning_group: str
    influence: float
    n_assets: int


@dataclass
class AttributionRecord:
    """The evidence trail behind one prediction or one owner's contribution."""

    method: str
    seconds: float
    prediction: float | None = None
    entity_id: int | None = None
    channels: list[ChannelAttribution] = field(default_factory=list)
    owners: list[OwnerAttribution] = field(default_factory=list)

    def top_channels(self, k: int = 5) -> list[ChannelAttribution]:
        return sorted(self.channels, key=lambda c: -abs(c.influence))[:k]

    def render(self, adapter=None) -> str:
        names = None
        if adapter is not None:
            names = getattr(adapter, "active_channels", None)
        lines = [f"attribution ({self.method}, {self.seconds * 1000:.0f} ms)"]
        if self.entity_id is not None:
            lines.append(f"  prediction for asset {self.entity_id}: "
                         f"{self.prediction:.1f} cycles remaining")
        if self.channels:
            lines.append("  contributing channels:")
            for c in self.top_channels():
                nm = names[c.channel] if names and c.channel < len(names) \
                    else f"f_{c.channel}"
                bar = "#" * max(1, int(abs(c.influence) * 28))
                lines.append(f"    {nm:<12s} {c.influence:6.3f}  {bar}")
        if self.owners:
            lines.append("  contributing owners:")
            for o in sorted(self.owners, key=lambda o: -o.influence):
                bar = "#" * max(1, int(o.influence * 28))
                lines.append(f"    {o.owner:<14s} {o.unlearning_group:<7s} "
                             f"{o.influence * 100:5.1f}%  {bar}")
        return "\n".join(lines)


# ------------------------------------------------------------ per-prediction
def integrated_gradients(model, adapter, window: np.ndarray,
                         target: float, steps: int = 48) -> AttributionRecord:
    """Per-channel influence on a single prediction.

    Integrates the gradient of the predicted mean along a straight path from
    an all-zero baseline (the normalised fleet average) to the actual window,
    then sums over time within each channel.
    """
    t0 = time.perf_counter()
    device = pick_device()
    model = model.to(device).eval()

    x = torch.from_numpy(window[None]).to(device)          # (1, T, C)
    baseline = torch.zeros_like(x)
    total = torch.zeros_like(x)

    # torch.autograd.grad rather than .backward(): we only want the gradient
    # with respect to the input, and accumulating into parameter .grad buffers
    # breaks on some backends when the model is loaded in eval mode.
    for a in np.linspace(1.0 / steps, 1.0, steps):
        xi = (baseline + float(a) * (x - baseline)).clone().requires_grad_(True)
        with torch.enable_grad():
            mu, _ = model(xi)
            g = torch.autograd.grad(mu.sum(), xi, retain_graph=False,
                                    create_graph=False)[0]
        total = total + g.detach()

    ig = ((x - baseline) * total / steps).squeeze(0)        # (T, C)
    per_channel = ig.sum(dim=0).cpu().numpy()               # (C,)
    denom = np.abs(per_channel).sum() or 1.0
    per_channel = per_channel / denom

    with torch.no_grad():
        mu, _ = model(x)

    return AttributionRecord(
        method="integrated_gradients",
        seconds=time.perf_counter() - t0,
        prediction=float(mu.item()),
        channels=[ChannelAttribution(int(i), float(v))
                  for i, v in enumerate(per_channel)],
    )


# ------------------------------------------------------------ per-owner
def owner_influence(model, adapter, windows: Windows, store=None,
                    sample_per_owner: int = 800,
                    seed: int = 0) -> AttributionRecord:
    """How much of the model's competence is attributable to each owner.

    Measured as *learned information gain*: the reduction in negative
    log-likelihood on an owner's own data between an untrained model of
    identical architecture and the trained model. It answers directly the
    question the compliance record has to answer — how much did the model
    learn from this party — and is high when the model knows a lot about that
    owner.

    An earlier version of this function used residual gradient mass, which is
    a standard influence proxy but is *inverted* for this purpose: an owner
    the model has fitted tightly produces almost no residual gradient and was
    therefore ranked least influential. That is the opposite of what a
    compliance officer needs, so it is retained only as a secondary signal.
    """
    from models.rul_lstm import build

    t0 = time.perf_counter()
    device = pick_device()
    model = model.to(device).eval()
    rng = np.random.default_rng(seed)

    # Untrained reference of identical architecture, fixed seed.
    torch.manual_seed(1234)
    naive = build(adapter, windows.x.shape[-1]).to(device).eval()

    gains: dict[str, float] = {}
    meta: dict[str, tuple[str, int]] = {}

    for block in adapter.owners():
        sub = windows.for_entities(block.entity_ids)
        if len(sub) == 0:
            continue
        idx = rng.choice(len(sub), min(sample_per_owner, len(sub)),
                         replace=False)
        sub = sub.subset(idx)
        xb = torch.from_numpy(sub.x).to(device)
        yb = torch.from_numpy(sub.y).to(device)

        with torch.no_grad():
            nll_trained = gaussian_nll(*model(xb), yb).mean().item()
            nll_naive = gaussian_nll(*naive(xb), yb).mean().item()

        gains[block.owner] = max(0.0, nll_naive - nll_trained)
        meta[block.owner] = (block.unlearning_group, len(block.entity_ids))

    total = sum(gains.values()) or 1.0
    owners = [OwnerAttribution(owner=o, unlearning_group=meta[o][0],
                               influence=v / total, n_assets=meta[o][1])
              for o, v in gains.items()]

    return AttributionRecord(method="learned_information_gain",
                             seconds=time.perf_counter() - t0,
                             owners=owners)


# ------------------------------------------------------------ validation
def attribution_precision(model, adapter, windows: Windows,
                          target_group: str, seed: int = 0) -> dict:
    """Does attribution actually identify the right owner?

    Because ownership here is declared rather than inferred, ground truth is
    exact: we know which owner every window belongs to. This measures whether
    the attribution engine's ranking recovers it, which no published
    attribution study on industrial data has been able to check directly.
    """
    rec = owner_influence(model, adapter, windows, seed=seed)
    ranked = sorted(rec.owners, key=lambda o: -o.influence)
    names = [o.unlearning_group for o in ranked]
    rank = names.index(target_group) + 1 if target_group in names else -1
    return {
        "target_group": target_group,
        "rank_of_target": rank,
        "n_owners": len(ranked),
        "top1_correct": bool(rank == 1),
        "influences": {o.owner: round(o.influence, 4) for o in ranked},
        "seconds": rec.seconds,
    }
