"""Training loop shared by the baseline model and the retrain-from-scratch
oracle. Restricting to a subset of entities is all that separates them."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from adapters.base import Windows

from .rul_lstm import RULLSTM, beta_nll, build, gaussian_nll, pick_device


@dataclass
class TrainResult:
    model: RULLSTM
    history: list[dict] = field(default_factory=list)
    seconds: float = 0.0
    n_windows: int = 0
    device: str = ""
    best_epoch: int = 0
    best_val_nll: float = float("inf")
    best_val_rmse: float = float("inf")

    @property
    def final(self) -> dict:
        return self.history[-1] if self.history else {}


def make_loader(w: Windows, batch_size: int, shuffle: bool,
                device: torch.device) -> DataLoader:
    ds = TensorDataset(torch.from_numpy(w.x), torch.from_numpy(w.y))
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle,
                      drop_last=False)


def split_holdout(w: Windows, frac: float = 0.20,
                  seed: int = 42) -> tuple[Windows, Windows]:
    """Hold out whole entities, never individual windows — windows from the
    same engine overlap heavily, so a random window split would leak."""
    rng = np.random.default_rng(seed)
    entities = np.unique(w.entity_id)
    n_hold = max(1, int(round(len(entities) * frac)))
    held = set(rng.choice(entities, size=n_hold, replace=False).tolist())
    mask = np.isin(w.entity_id, list(held))
    return w.subset(~mask), w.subset(mask)


def train(adapter, windows: Windows, epochs: int | None = None,
          seed: int | None = None, verbose: bool = True,
          model: RULLSTM | None = None,
          patience: int | None = None) -> TrainResult:
    cfg = adapter.cfg["model"]
    patience = int(cfg.get("early_stop_patience", 8)) if patience is None \
        else patience
    beta = float(cfg.get("beta_nll", 0.5))
    # Validation RMSE on a small held-out set of whole entities is noisy, so
    # an unlucky early minimum can stop training long before convergence.
    # The baseline and the oracle must reach comparable convergence or every
    # forget/retain comparison downstream is contaminated by the difference.
    min_epochs = int(cfg.get("min_epochs", 25))
    seed = adapter.cfg.get("seed", 42) if seed is None else seed
    epochs = int(cfg["epochs"]) if epochs is None else epochs
    torch.manual_seed(seed)
    np.random.seed(seed)

    device = pick_device()
    n_features = windows.x.shape[-1]
    model = (build(adapter, n_features) if model is None else model).to(device)

    tr, va = split_holdout(windows, seed=seed)
    tr_loader = make_loader(tr, int(cfg["batch_size"]), True, device)
    va_loader = make_loader(va, 512, False, device)

    opt = torch.optim.Adam(model.parameters(), lr=float(cfg["lr"]))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    result = TrainResult(model=model, n_windows=len(tr), device=str(device))
    best_rmse, best_nll, best_epoch, bad = float("inf"), float("inf"), 0, 0
    best_state: dict | None = None
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        losses = []
        for xb, yb in tr_loader:
            xb, yb = xb.to(device), yb.to(device)
            mu, var = model(xb)
            loss = beta_nll(mu, var, yb, beta).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(loss.item())
        sched.step()

        model.eval()
        errs, nlls = [], []
        with torch.no_grad():
            for xb, yb in va_loader:
                xb, yb = xb.to(device), yb.to(device)
                mu, var = model(xb)
                errs.append(((mu - yb) ** 2).cpu().numpy())
                nlls.append(gaussian_nll(mu, var, yb).cpu().numpy())
        val_rmse = float(np.sqrt(np.concatenate(errs).mean()))
        val_nll = float(np.concatenate(nlls).mean())

        result.history.append({"epoch": ep, "train_nll": float(np.mean(losses)),
                               "val_rmse": val_rmse, "val_nll": val_nll})

        # Select on validation RMSE, not NLL. Forgetting and retention are
        # both measured from prediction error, so the mean is the quantity
        # that must be right; and with a Gaussian head NLL is a poor
        # model-selection signal (see beta_nll for why).
        if val_rmse < best_rmse - 1e-4:
            best_rmse, best_nll, best_epoch, bad = val_rmse, val_nll, ep, 0
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}
        else:
            bad += 1

        if verbose and (ep % 5 == 0 or ep == 1 or ep == epochs):
            flag = "  *" if best_epoch == ep else ""
            print(f"  epoch {ep:3d}  train NLL {np.mean(losses):7.3f}   "
                  f"val RMSE {val_rmse:6.2f}   val NLL {val_nll:7.3f}{flag}")

        if patience and ep >= min_epochs and bad >= patience:
            if verbose:
                print(f"  early stop at epoch {ep} "
                      f"(no improvement for {patience} epochs)")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    result.best_epoch = best_epoch
    result.best_val_nll = best_nll
    result.best_val_rmse = best_rmse
    result.seconds = time.perf_counter() - t0
    if verbose:
        print(f"  restored best checkpoint from epoch {best_epoch} "
              f"(val RMSE {best_rmse:.2f}, val NLL {best_nll:.3f})")
    return result
