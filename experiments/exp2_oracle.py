"""Experiment 2 — retrain-from-scratch oracle.

Trains the gold-standard model for the Supplier B withdrawal: from
initialisation, on the retained assets only. Establishes the reference points
that every candidate unlearned model is judged against, and measures the cost
of the retraining route that this invention exists to avoid.

Fills: oracle rows of Tables 1, 2 and 3; the retraining wall-clock in Table 4.

Run:  python -m experiments.exp2_oracle
"""

from __future__ import annotations

import json
import os

from adapters.cmapss import CMAPSSAdapter
from twin.knowledge import KnowledgeStore
from unlearn.oracle import save, train_oracle

CONFIG = "config/cmapss.yaml"
WITHDRAWING_OWNER = "Supplier B"
OUT = "results/exp2_oracle.json"
CKPT = "checkpoints/oracle_UG-24.pt"
BASELINE = "results/exp1_baseline.json"


def main() -> dict:
    adapter = CMAPSSAdapter(CONFIG)
    frame = adapter.frame
    windows = adapter.windows(frame)

    store = KnowledgeStore()
    if store.inventory().empty:
        store.ingest(frame, adapter)

    # Resolve the erasure request exactly as the production path would.
    req = store.resolve(WITHDRAWING_OWNER, adapter)
    print(req.summary(), "\n")

    result = train_oracle(adapter, windows, req.entity_ids,
                          unlearning_group=req.unlearning_group)
    print()
    print(result.summary(), "\n")

    save(result, CKPT, n_features=windows.x.shape[-1])

    # Per-owner breakdown: the oracle should be good at every owner it saw,
    # and no better than an untrained guess at the one it did not.
    print(f"{'owner':14s} {'group':8s} {'seen?':6s} "
          f"{'RMSE':>7s} {'MAE':>7s} {'NLL':>8s}")
    print("-" * 55)
    per_owner = {}
    for block in adapter.owners():
        sub = windows.for_entities(block.entity_ids)
        m = adapter.probe(result.model, sub)
        seen = block.unlearning_group != req.unlearning_group
        per_owner[block.owner] = {"unlearning_group": block.unlearning_group,
                                  "seen_in_training": seen, **m}
        print(f"{block.owner:14s} {block.unlearning_group:8s} "
              f"{'yes' if seen else 'NO':6s} {m['rmse']:7.2f} "
              f"{m['mae']:7.2f} {m['nll']:8.3f}")

    report = {
        "withdrawing_owner": WITHDRAWING_OWNER,
        "unlearning_group": req.unlearning_group,
        "sensitivity": req.sensitivity,
        "resolve_ms": round(req.resolve_seconds * 1000, 2),
        "forget_entities": result.forget_entities,
        "n_retain_entities": len(result.retain_entities),
        "oracle_seconds": round(result.seconds, 2),
        "best_epoch": result.training.best_epoch,
        "device": result.training.device,
        "forget_metrics": result.forget_metrics,
        "retain_metrics": result.retain_metrics,
        "per_owner": per_owner,
        "history": result.training.history,
    }

    # Contrast with the baseline, which did see Supplier B.
    if os.path.exists(BASELINE):
        with open(BASELINE) as fh:
            base = json.load(fh)
        b_forget = base["per_owner"][WITHDRAWING_OWNER]["rmse"]
        o_forget = result.forget_metrics["rmse"]
        report["baseline_forget_rmse"] = b_forget
        report["forget_error_gap"] = round(o_forget - b_forget, 3)
        print("\n" + "-" * 55)
        print(f"Supplier B RMSE  |  baseline (trained on it): {b_forget:6.2f}")
        print(f"                 |  oracle   (never saw it):  {o_forget:6.2f}")
        print(f"                 |  gap:                      "
              f"{o_forget - b_forget:+6.2f}")
        print("\nThat gap is the target. A successful unlearning procedure "
              "moves\nthe model from the first number to the second, without "
              "damaging\nthe other three owners.")

    os.makedirs("results", exist_ok=True)
    with open(OUT, "w") as fh:
        json.dump(report, fh, indent=2)
    print(f"\nwritten: {OUT}\nwritten: {CKPT}")
    return report


if __name__ == "__main__":
    main()
