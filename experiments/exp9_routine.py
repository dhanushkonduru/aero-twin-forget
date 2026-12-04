"""Experiment 9 — a routine, low-sensitivity erasure request.

Experiment 6 showed the gate refusing a high-sensitivity (SD3) request: every
approximate procedure recovered its "forgotten" knowledge under attack, so
none was released. A gate that only ever refuses proves nothing, so this runs
the same pipeline for a request at the other end of the governance scale.

Supplier A is chosen because it is both:
  * separable — its engines come from a different C-MAPSS subset with a
    different fault mode, so its contribution is localisable; and
  * SD1 — a routine withdrawal, where the acceptance standard is strong
    suppression rather than attack-proof erasure.

Plant-owned would be the wrong choice: it shares subset FD002 with Supplier C,
so the two are physically indistinguishable and the feasibility signal
correctly refuses the request before any removal is attempted.

Run:  python -m experiments.exp9_routine
"""

from __future__ import annotations

import json
import os

from adapters.cmapss import CMAPSSAdapter
from gate import ComplianceRecord, evaluate
from models.train import train
from twin.knowledge import KnowledgeStore
from unlearn.methods import unlearn
from unlearn.oracle import train_oracle
from verify import separability
from verify.attacks import membership_inference, relearning_attack
from verify.metrics import VerificationReport

CONFIG = "config/cmapss.yaml"
OWNER = "Supplier A"
RESULTS = "results"


def main() -> dict:
    adapter = CMAPSSAdapter(CONFIG)
    frame = adapter.frame
    windows = adapter.windows(frame)
    store = KnowledgeStore()
    if store.inventory().empty:
        store.ingest(frame, adapter)

    print("=" * 70)
    print(f"  ROUTINE ERASURE REQUEST — {OWNER}")
    print("=" * 70)

    req = store.resolve(OWNER, adapter)
    print(req.summary())

    forget_w = windows.for_entities(req.entity_ids)
    retain_w = windows.for_entities(store.retained_entities(
        req.unlearning_group))

    sep = separability.measure(forget_w, retain_w)
    print(f"\nfeasibility: {sep.summary()}")
    if not sep.feasible:
        print("  request refused before any removal attempted")
        return {"accepted": False, "reason": "not separable"}

    print("\ntraining baseline...")
    base = train(adapter, windows, verbose=False)
    err_before = adapter.probe(base.model, forget_w)["error"]
    print(f"  baseline: {OWNER} RMSE {err_before:.2f}")

    print("training oracle (reference for genuine absence)...")
    orc = train_oracle(adapter, windows, req.entity_ids,
                       unlearning_group=req.unlearning_group, verbose=False)
    print(f"  oracle:   {OWNER} RMSE {orc.forget_error:.2f}  "
          f"({orc.seconds:.0f}s)")

    ver = adapter.cfg["verification"]
    orc_att = relearning_attack(orc.model, adapter, forget_w,
                                reference_error=err_before,
                                steps=ver["relearn_steps"],
                                lr=ver["relearn_lr"],
                                sample_entities=ver["relearn_sample_units"])
    print(f"  oracle floor: {orc_att.recovered * 100:.0f}% recoverable\n")

    holdout = adapter.reference_windows(adapter.subset_of(req.owner))

    rows, accepted = [], None
    for s in (0.5, 1.0, 2.0):
        r = unlearn(base.model, adapter, forget_w, retain_w, method="npo",
                    strength=s, ref_model=base.model,
                    utility_floor=orc.retain_error * 1.35)
        rep = VerificationReport.build(r, orc.forget_error)
        att = relearning_attack(r.model, adapter, forget_w,
                                reference_error=err_before,
                                steps=ver["relearn_steps"],
                                lr=ver["relearn_lr"],
                                sample_entities=ver["relearn_sample_units"])
        rep.relearn_recovered = att.recovered
        rep.relearn_oracle = orc_att.recovered
        rep.relearn_excess = att.recovered - orc_att.recovered
        rep.mia_auc = membership_inference(r.model, forget_w, holdout)
        dec = evaluate(rep, adapter.cfg, req.sensitivity)
        rows.append(rep.row() | {"accepted": dec.accepted,
                                 "reject_reasons": dec.reasons})
        print(f"  npo s={s:<4} F={rep.forget_score:.2f} U={rep.utility_score:.2f} "
              f"T={rep.trust:.2f}  relearn={att.recovered:.2f} "
              f"excess={rep.relearn_excess:+.2f} MIA={rep.mia_auc:.2f}  "
              f"{'ACCEPTED' if dec.accepted else 'rejected'}")
        if dec.accepted and (accepted is None or rep.trust > accepted[0].trust):
            accepted = (rep, r, dec)

    out = {"owner": OWNER, "sensitivity": req.sensitivity,
           "separability": sep.separability, "rows": rows,
           "oracle_relearn": orc_att.recovered,
           "baseline_rmse": err_before, "oracle_rmse": orc.forget_error}

    if accepted is not None:
        rep, r, dec = accepted
        rec = ComplianceRecord(
            request_owner=OWNER, unlearning_group=req.unlearning_group,
            sensitivity=req.sensitivity,
            resolve_ms=req.resolve_seconds * 1000,
            assets_removed=len(req.entity_ids),
            readings_removed=req.n_readings,
            assets_retained=len(store.retained_entities(
                req.unlearning_group)),
            method="npo", strength=rep.strength, attempts=len(rows),
            verification=rep.row(), gate=dec.checks, accepted=True,
            unlearn_seconds=rep.unlearn_seconds,
            retrain_seconds_avoided=orc.seconds, monitoring_interrupted=False)
        print()
        print(rec.render())
        rec.save(f"{RESULTS}/compliance_record_SD1.json")
        with open(f"{RESULTS}/compliance_record_SD1.txt", "w") as fh:
            fh.write(rec.render())

        print(f"\n{'owner':14s}{'before':>9s}{'after':>9s}{'change':>9s}")
        impact = {}
        for b in adapter.owners():
            sub = windows.for_entities(b.entity_ids)
            a_ = adapter.probe(r.model, sub)["rmse"]
            b_ = adapter.probe(base.model, sub)["rmse"]
            impact[b.owner] = {"before": b_, "after": a_, "delta": a_ - b_}
            tag = "  <- withdrawn" if b.owner == OWNER else ""
            print(f"{b.owner:14s}{b_:9.2f}{a_:9.2f}{a_ - b_:+9.2f}{tag}")
        out["per_owner_impact"] = impact
        out["accepted"] = True
    else:
        print("\n  no candidate met the SD1 standard either")
        out["accepted"] = False

    os.makedirs(RESULTS, exist_ok=True)
    with open(f"{RESULTS}/exp9_routine.json", "w") as fh:
        json.dump(out, fh, indent=2, default=str)
    print(f"\nwritten: {RESULTS}/exp9_routine.json")
    return out


if __name__ == "__main__":
    main()
