"""Experiment 1 — baseline model.

Trains the RUL regressor on the whole fleet and records accuracy per owner
group, fleet-wide, plus training wall-clock. Fills the 'before' column of
Table 4 and provides the retraining-cost baseline for Table 4's technical
effect rows.

Run:  python -m experiments.exp1_baseline
"""

from __future__ import annotations

import json
import os

import torch

from adapters.cmapss import CMAPSSAdapter
from models.train import train
from twin.knowledge import KnowledgeStore

CONFIG = "config/cmapss.yaml"
OUT = "results/exp1_baseline.json"
CKPT = "checkpoints/baseline.pt"


def main() -> dict:
    adapter = CMAPSSAdapter(CONFIG)
    frame = adapter.frame
    windows = adapter.windows(frame)

    store = KnowledgeStore()
    n = store.ingest(frame, adapter)
    print(f"knowledge repository: {n} objects\n")
    print(store.inventory().to_string(index=False), "\n")

    print(f"training baseline on all {len(windows)} windows "
          f"({frame.entity_id.nunique()} assets)")
    result = train(adapter, windows)

    os.makedirs("checkpoints", exist_ok=True)
    torch.save({"state_dict": result.model.state_dict(),
                "n_features": windows.x.shape[-1]}, CKPT)

    print(f"\ntrained in {result.seconds:.1f}s on {result.device}\n")

    report = {
        "device": result.device,
        "train_seconds": round(result.seconds, 2),
        "epochs": len(result.history),
        "n_windows": len(windows),
        "fleet": adapter.probe(result.model, windows),
        "per_owner": {},
        "history": result.history,
    }

    print(f"{'owner':14s} {'group':8s} {'sens':5s} "
          f"{'RMSE':>7s} {'MAE':>7s} {'NLL':>8s} {'windows':>8s}")
    print("-" * 62)
    for block in adapter.owners():
        sub = windows.for_entities(block.entity_ids)
        m = adapter.probe(result.model, sub)
        report["per_owner"][block.owner] = {
            "unlearning_group": block.unlearning_group,
            "sensitivity": block.sensitivity,
            **m,
        }
        print(f"{block.owner:14s} {block.unlearning_group:8s} "
              f"{block.sensitivity:5s} {m['rmse']:7.2f} {m['mae']:7.2f} "
              f"{m['nll']:8.3f} {m['n']:8d}")

    f = report["fleet"]
    print("-" * 62)
    print(f"{'FLEET':14s} {'':8s} {'':5s} {f['rmse']:7.2f} {f['mae']:7.2f} "
          f"{f['nll']:8.3f} {f['n']:8d}")

    os.makedirs("results", exist_ok=True)
    with open(OUT, "w") as fh:
        json.dump(report, fh, indent=2)
    print(f"\nwritten: {OUT}\nwritten: {CKPT}")
    return report


if __name__ == "__main__":
    main()
