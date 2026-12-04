"""Full pipeline, end to end, one command.

  1  baseline model on the whole fleet
  8  separability probe and the tier's feasibility policy
  2  retrain-from-scratch oracle without the withdrawing owner
  3  three unlearning procedures across a strength sweep
  4  relearning (recovery) attack on every candidate and on the oracle
  5  membership inference against unseen engines of the same subset
  6  end-to-end erasure decision through the deployment gate
  7  cost of each stage: scope, update, attack, membership, oracle
  9  a routine (SD1) request by a separable owner, Supplier A
  9b a routine (SD1) request by Plant-owned, which shares FD002 physics with
     Supplier C: refused at the feasibility probe; its candidates are still
     computed as a diagnostic and cannot be released
 10  owner- and channel-level attribution
  8b separability of a deliberately entangled unit-range partition

Run:  python -m experiments.run_all
      python -m experiments.run_all --seed 43 --out results_rie/seed_43 \\
             --budgets 20,40,60,100 --samples 4,8,16
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import time

import numpy as np
import torch

from adapters.cmapss import CMAPSSAdapter
from gate import ComplianceRecord, evaluate, feasibility
from models.rul_lstm import pick_device
from models.train import train
from twin.knowledge import KnowledgeStore
from unlearn.methods import METHODS, unlearn
from unlearn.oracle import train_oracle
from verify import separability
from verify.attacks import membership_inference, relearning_attack
from verify.attribution import (attribution_precision,
                                integrated_gradients, owner_influence)
from verify.metrics import VerificationReport

CONFIG = "config/cmapss.yaml"
ENTANGLED = "config/cmapss_entangled.yaml"
RESULTS = "results"
STRENGTHS = [0.5, 1.0, 2.0]
SD3_OWNER, SD1_OWNER, ENTANGLED_OWNER = "Supplier B", "Supplier A", \
    "Plant-owned"


def hdr(n, title: str) -> None:
    print(f"\n{'=' * 72}\n  EXPERIMENT {n} — {title}\n{'=' * 72}")


def timed(fn, *a, **k):
    t0 = time.perf_counter()
    v = fn(*a, **k)
    return v, time.perf_counter() - t0


def attack(model, adapter, forget_w, ref_err, ver, seed, steps=None,
           sample=None):
    return timed(relearning_attack, model, adapter, forget_w,
                 reference_error=ref_err,
                 steps=steps or ver["relearn_steps"], lr=ver["relearn_lr"],
                 sample_entities=sample or ver["relearn_sample_units"],
                 seed=seed)


def attack_sweep(model, adapter, forget_w, ref_err, ver, seed, budgets,
                 samples) -> dict:
    # Restore the global RNG afterwards so the main pipeline produces the
    # same candidates whether or not the sweep is requested.
    cpu = torch.get_rng_state()
    mps = torch.mps.get_rng_state() if torch.backends.mps.is_available() \
        else None
    try:
        return {
            "steps": {str(b): attack(model, adapter, forget_w, ref_err, ver,
                                     seed, steps=b)[0].recovered
                      for b in budgets},
            "sample_units": {str(k): attack(model, adapter, forget_w, ref_err,
                                            ver, seed, sample=k)[0].recovered
                             for k in samples},
        }
    finally:
        torch.set_rng_state(cpu)
        if mps is not None:
            torch.mps.set_rng_state(mps)


def run_request(owner: str, methods, ctx: dict, record_name: str) -> dict:
    adapter, windows, store = ctx["adapter"], ctx["windows"], ctx["store"]
    base, ver, seed = ctx["base"], ctx["ver"], ctx["seed"]
    budgets, samples = ctx["budgets"], ctx["samples"]
    cfg = adapter.cfg

    req = store.resolve(owner, adapter)
    print(req.summary())
    forget_w = windows.for_entities(req.entity_ids)
    retain_ids = store.retained_entities(req.unlearning_group)
    retain_w = windows.for_entities(retain_ids)
    sep = separability.measure(forget_w, retain_w)
    print(sep.summary())
    blocked, note = feasibility(sep, cfg, req.sensitivity)
    print(f"  feasibility policy: {note}")

    res = {"owner": owner, "unlearning_group": req.unlearning_group,
           "sensitivity": req.sensitivity, "n_assets": len(req.entity_ids),
           "n_readings": req.n_readings, "n_retained_readings": req.n_retained,
           "n_retained_assets": len(retain_ids),
           "resolve_ms": req.resolve_seconds * 1000,
           "n_forget_windows": len(forget_w), "n_retain_windows": len(retain_w),
           "separability": sep.__dict__, "feasibility": note,
           "blocked": blocked}
    if blocked:
        # The request is closed here and the served model is untouched. The
        # candidates below are still computed, as a diagnostic of what the
        # refused edit would have done; none of them can be released.
        refusal = {"decision": "REFUSED at feasibility probe", "owner": owner,
                   "unlearning_group": req.unlearning_group,
                   "sensitivity": req.sensitivity,
                   "resolve_ms": req.resolve_seconds * 1000,
                   "assets": len(req.entity_ids),
                   "readings": req.n_readings,
                   "separability": sep.separability,
                   "threshold": sep.threshold, "note": note,
                   "served_model_replaced": False,
                   "monitoring_interrupted": False}
        with open(f"{ctx['out']}/{record_name}.json", "w") as fh:
            json.dump(refusal, fh, indent=2)
        with open(f"{ctx['out']}/{record_name}.txt", "w") as fh:
            fh.write("\n".join(f"  {k:24s}: {v}" for k, v in refusal.items()))
        print("  REQUEST REFUSED before unlearning; candidates below are "
              "diagnostic only")
    res["diagnostic_only"] = blocked

    oracle = train_oracle(adapter, windows, req.entity_ids,
                          unlearning_group=req.unlearning_group,
                          verbose=ctx["verbose_oracle"])
    print()
    print(oracle.summary())
    err_before = adapter.probe(base.model, forget_w)["error"]
    print(f"{owner} RMSE  baseline {err_before:6.2f}  ->  oracle "
          f"{oracle.forget_error:6.2f}   (target gap "
          f"{oracle.forget_error - err_before:+.2f})")

    reference = adapter.reference_windows(adapter.subset_of(owner))
    base_mia = membership_inference(base.model, forget_w, reference, seed=seed)
    orc_att, orc_att_s = attack(oracle.model, adapter, forget_w, err_before,
                                ver, seed)
    orc_mia, orc_mia_s = timed(membership_inference, oracle.model, forget_w,
                               reference, seed=seed)
    print(f"oracle floor: {orc_att.summary()}, MIA AUC {orc_mia:.3f} "
          f"(baseline MIA AUC {base_mia:.3f}, "
          f"{len(np.unique(reference.entity_id))} unseen reference engines)\n")
    orc_sweep = (attack_sweep(oracle.model, adapter, forget_w, err_before, ver,
                              seed, budgets, samples)
                 if budgets or samples else None)

    utility_floor = oracle.retain_error * 1.35
    rows, best_per_method, models = [], {}, {}
    for method in methods:
        for s in STRENGTHS:
            r = unlearn(base.model, adapter, forget_w, retain_w,
                        method=method, strength=s,
                        ref_model=base.model if method == "npo" else None,
                        utility_floor=utility_floor)
            rep = VerificationReport.build(r, oracle.forget_error)
            att, att_s = attack(r.model, adapter, forget_w, err_before, ver,
                                seed)
            rep.relearn_recovered = att.recovered
            rep.relearn_oracle = orc_att.recovered
            rep.relearn_excess = att.recovered - orc_att.recovered
            rep.mia_auc, mia_s = timed(membership_inference, r.model,
                                       forget_w, reference, seed=seed)
            dec = evaluate(rep, cfg, req.sensitivity)
            per_owner = {o: adapter.probe(r.model, w_)["rmse"]
                         for o, w_ in ctx["owner_windows"].items()}
            row = rep.row() | {
                "accepted": dec.accepted and not blocked,
                "gate_passes": dec.accepted, "reject_reasons": dec.reasons,
                "gate_by_tier": {t: evaluate(rep, cfg, t).accepted
                                 for t in cfg["gate"]["tiers"]},
                "per_owner_rmse": per_owner,
                "relearn_excess": round(rep.relearn_excess, 3),
                "relearn_start_rmse": round(att.error_start, 3),
                "relearn_end_rmse": round(att.error_end, 3),
                "update_steps": r.steps, "rolled_back": r.rolled_back,
                "update_seconds": r.seconds, "attack_seconds": att_s,
                "mia_seconds": mia_s}
            if orc_sweep is not None:
                row["attack_sensitivity"] = attack_sweep(
                    r.model, adapter, forget_w, err_before, ver, seed,
                    budgets, samples)
            rows.append(row)
            models[(method, s)] = r
            print(f"  {method:22s} s={s:<4} F={rep.forget_score:.2f} "
                  f"U={rep.utility_score:.2f} T={rep.trust:.2f}  "
                  f"relearn={att.recovered:.2f} excess={rep.relearn_excess:+.2f}"
                  f" MIA={rep.mia_auc:.2f}  "
                  f"{'ACCEPT' if dec.accepted else 'reject'}"
                  f"{' (diagnostic, gate would pass)' if blocked and dec.accepted else ''}")
            if method not in best_per_method or \
                    rep.trust > best_per_method[method][0].trust:
                best_per_method[method] = (rep, r, dec)

    accepted = [(m, v) for m, v in best_per_method.items() if v[2].accepted]
    pool = accepted or list(best_per_method.items())
    method, (rep, r, dec) = max(pool, key=lambda kv: kv[1][0].trust)
    print(f"\nbest candidate: {method} at strength {rep.strength}")
    print(f"gate: {dec.summary()}"
          f"{'  [not released: request refused at feasibility]' if blocked else ''}\n")

    if not blocked:
        record = ComplianceRecord(
            request_owner=owner, unlearning_group=req.unlearning_group,
            sensitivity=req.sensitivity,
            resolve_ms=req.resolve_seconds * 1000,
            assets_removed=len(req.entity_ids),
            readings_removed=req.n_readings,
            assets_retained=len(retain_ids), method=method,
            strength=rep.strength,
            attempts=sum(1 for row in rows if row["method"] == method),
            verification=rep.row(), gate=dec.checks, accepted=dec.accepted,
            unlearn_seconds=rep.unlearn_seconds,
            retrain_seconds_avoided=oracle.seconds,
            monitoring_interrupted=False,
            separability=sep.separability, feasibility_note=note)
        print(record.render())
        record.save(f"{ctx['out']}/{record_name}.json")
        with open(f"{ctx['out']}/{record_name}.txt", "w") as fh:
            fh.write(record.render())

    print(f"\n{'owner':14s}{'before':>9s}{'after':>9s}{'change':>9s}")
    impact = {}
    for b in adapter.owners():
        sub = windows.for_entities(b.entity_ids)
        a_ = adapter.probe(r.model, sub)["rmse"]
        b_ = ctx["base_metrics"][b.owner]["rmse"]
        impact[b.owner] = {"before": b_, "after": a_, "delta": a_ - b_}
        tag = "  <- withdrawn" if b.unlearning_group == req.unlearning_group \
            else ""
        print(f"{b.owner:14s}{b_:9.2f}{a_:9.2f}{a_ - b_:+9.2f}{tag}")

    update_total = sum(x["update_seconds"] for x in rows)
    attack_total = orc_att_s + sum(x["attack_seconds"] for x in rows)
    mia_total = orc_mia_s + sum(x["mia_seconds"] for x in rows)
    res.update({
        "oracle": {"seconds": oracle.seconds,
                   "forget_metrics": oracle.forget_metrics,
                   "retain_metrics": oracle.retain_metrics,
                   "best_epoch": oracle.training.best_epoch,
                   "n_train_assets": len(oracle.retain_entities)},
        "baseline_forget_rmse": err_before,
        "target_gap": oracle.forget_error - err_before,
        "oracle_relearn": orc_att.__dict__, "oracle_mia": orc_mia,
        "baseline_mia": base_mia,
        "n_reference_engines": int(len(np.unique(reference.entity_id))),
        "n_reference_windows": len(reference),
        "oracle_attack_sensitivity": orc_sweep,
        "utility_floor": utility_floor, "rows": rows,
        "chosen": {"method": method, "strength": rep.strength,
                   "accepted": dec.accepted and not blocked,
                   "gate_passes": dec.accepted, "reasons": dec.reasons,
                   "update_seconds": rep.unlearn_seconds},
        "per_owner_impact": impact,
        "cost_seconds": {
            "scope_resolution": req.resolve_seconds,
            "chosen_update": rep.unlearn_seconds,
            "all_candidate_updates": update_total,
            "all_attacks_incl_oracle": attack_total,
            "all_membership_tests_incl_oracle": mia_total,
            "oracle_training": oracle.seconds,
            "verification_total": oracle.seconds + update_total
                                  + attack_total + mia_total,
            "served_model_downtime": 0.0},
        "speedup_update_vs_oracle": oracle.seconds / max(rep.unlearn_seconds,
                                                         1e-9),
    })
    ctx.setdefault("forget_sets", {})[owner] = (req, forget_w)
    return res


def main(seed: int | None = None, out_dir: str = RESULTS,
         budgets=(), samples=()) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    t_start = time.perf_counter()

    adapter = CMAPSSAdapter(CONFIG)
    if seed is not None:
        adapter.cfg["seed"] = int(seed)
    seed = int(adapter.cfg["seed"])
    frame = adapter.frame
    windows = adapter.windows(frame)
    store = KnowledgeStore()
    n_objects = store.ingest(frame, adapter)
    out: dict = {"seed": seed, "environment": {
        "python": platform.python_version(), "torch": torch.__version__,
        "device": str(pick_device()), "platform": platform.platform()}}

    hdr(1, "BASELINE MODEL")
    print(f"fleet: {frame.entity_id.nunique()} assets, {len(windows)} windows, "
          f"{len(adapter.feature_columns)} channels, "
          f"{adapter.n_conditions} operating conditions  (seed {seed})")
    print(f"knowledge repository: {n_objects} provenance-stamped objects\n")
    print(store.inventory().to_string(index=False), "\n")

    base = train(adapter, windows)
    base_metrics = {b.owner: adapter.probe(base.model,
                                           windows.for_entities(b.entity_ids))
                    for b in adapter.owners()}
    fleet_before = adapter.probe(base.model, windows)
    print(f"\nbaseline trained in {base.seconds:.1f}s "
          f"(best epoch {base.best_epoch})")
    print(f"{'owner':14s}{'group':9s}{'RMSE':>8s}{'MAE':>8s}")
    for o, m in base_metrics.items():
        g = next(b.unlearning_group for b in adapter.owners() if b.owner == o)
        print(f"{o:14s}{g:9s}{m['rmse']:8.2f}{m['mae']:8.2f}")
    print(f"{'FLEET':14s}{'':9s}{fleet_before['rmse']:8.2f}"
          f"{fleet_before['mae']:8.2f}")
    if out_dir == RESULTS:
        torch.save({"state_dict": base.model.state_dict(),
                    "n_features": windows.x.shape[-1]},
                   "checkpoints/baseline.pt")
    out["exp1"] = {"seconds": base.seconds, "best_epoch": base.best_epoch,
                   "fleet": fleet_before, "per_owner": base_metrics,
                   "n_assets": int(frame.entity_id.nunique()),
                   "n_windows": len(windows), "n_objects": n_objects,
                   "n_train_windows": base.n_windows,
                   "best_val_rmse": base.best_val_rmse}

    ctx = {"owner_windows": {b.owner: windows.for_entities(b.entity_ids)
                             for b in adapter.owners()},
           "adapter": adapter, "windows": windows, "store": store,
           "base": base, "base_metrics": base_metrics,
           "ver": adapter.cfg["verification"], "seed": seed,
           "budgets": list(budgets), "samples": list(samples),
           "out": out_dir, "verbose_oracle": True}

    hdr("2-8", f"HIGH-SENSITIVITY REQUEST — {SD3_OWNER}")
    sd3 = run_request(SD3_OWNER, METHODS, ctx, "compliance_record")

    hdr(9, f"SECOND REQUEST — routine withdrawal by {SD1_OWNER}")
    ctx["verbose_oracle"] = False
    sd1 = run_request(SD1_OWNER, METHODS, ctx, "compliance_record_SD1")

    hdr("9b", f"THIRD REQUEST — routine withdrawal by {ENTANGLED_OWNER}, "
              "which shares FD002 physics with Supplier C")
    ent_req = run_request(ENTANGLED_OWNER, ("npo",), ctx,
                          "compliance_record_entangled")
    out["requests"] = {"SD3": sd3, "SD1": sd1, "SD1_entangled": ent_req}

    out["exp8_primary"] = sd3["separability"] | {
        "partition": "physically grounded"}
    out["exp2"] = {"seconds": sd3["oracle"]["seconds"],
                   "forget_metrics": sd3["oracle"]["forget_metrics"],
                   "retain_metrics": sd3["oracle"]["retain_metrics"],
                   "baseline_forget_rmse": sd3["baseline_forget_rmse"],
                   "target_gap": sd3["target_gap"]}
    out["exp3_4_5"] = {"rows": sd3["rows"],
                       "oracle_relearn": sd3["oracle_relearn"],
                       "oracle_mia": sd3["oracle_mia"],
                       "baseline_mia": sd3["baseline_mia"],
                       "utility_floor": sd3["utility_floor"]}
    out["exp6_7"] = {"chosen_method": sd3["chosen"]["method"],
                     "decision": sd3["chosen"]["accepted"],
                     "unlearn_seconds": sd3["chosen"]["update_seconds"],
                     "retrain_seconds": sd3["oracle"]["seconds"],
                     "speedup": sd3["speedup_update_vs_oracle"],
                     "cost_seconds": sd3["cost_seconds"],
                     "record": f"{out_dir}/compliance_record.json",
                     "per_owner_impact": sd3["per_owner_impact"]}
    out["exp9_second_request"] = {
        "owner": SD1_OWNER, "sensitivity": sd1["sensitivity"],
        "rows": sd1["rows"],
        "accepted_any": any(x["accepted"] for x in sd1["rows"]),
        "blocked": sd1["blocked"],
        "oracle_relearn": sd1["oracle_relearn"]["recovered"],
        "separability": sd1["separability"],
        "feasibility": sd1["feasibility"]}

    hdr(10, "KNOWLEDGE ATTRIBUTION — whose data drove this prediction?")
    req, _ = ctx["forget_sets"].get(SD3_OWNER, (None, None))
    if req is None:
        req = store.resolve(SD3_OWNER, adapter)
    rec_owner = owner_influence(base.model, adapter, windows)
    print(rec_owner.render(adapter))
    idx = int(np.where(windows.entity_id == req.entity_ids[0])[0][40])
    rec_pred = integrated_gradients(base.model, adapter, windows.x[idx],
                                    float(windows.y[idx]))
    rec_pred.entity_id = int(req.entity_ids[0])
    print()
    print(rec_pred.render(adapter))
    prec = attribution_precision(base.model, adapter, windows,
                                 req.unlearning_group)
    print(f"\n  target {req.unlearning_group} ranked "
          f"{prec['rank_of_target']} of {prec['n_owners']} by influence"
          f"  ({'correct' if prec['top1_correct'] else 'not top-1'})")
    out["exp10_attribution"] = {
        "owner_influence": {o.owner: o.influence for o in rec_owner.owners},
        "owner_groups": {o.owner: o.unlearning_group for o in rec_owner.owners},
        "owner_seconds": rec_owner.seconds,
        "prediction_ms": rec_pred.seconds * 1000,
        "top_channels": [{"channel": c.channel, "influence": c.influence}
                         for c in rec_pred.top_channels(8)],
        "channel_names": getattr(adapter, "active_channels", []),
        "precision": prec,
    }

    hdr("8b", "ENTANGLEMENT FAILURE BOUNDARY (second partition)")
    ent = CMAPSSAdapter(ENTANGLED)
    ew = ent.windows(ent.frame)
    eb = next(b for b in ent.owners() if b.owner == SD3_OWNER)
    esep = separability.measure(ew.for_entities(eb.entity_ids),
                                ew.subset(~np.isin(ew.entity_id,
                                                   eb.entity_ids)))
    eblocked, enote = feasibility(esep, ent.cfg, eb.sensitivity)
    print(f"physically grounded partition : "
          f"{separability.SeparabilityResult(**sd3['separability']).summary()}")
    print(f"arbitrary unit-range partition: {esep.summary()}")
    print(f"  policy for an {eb.sensitivity} request on it: {enote}")
    out["exp8_entangled"] = esep.__dict__ | {"partition": "arbitrary ranges",
                                             "policy": enote,
                                             "blocked": eblocked}

    out["total_seconds"] = time.perf_counter() - t_start
    with open(f"{out_dir}/run_all.json", "w") as fh:
        json.dump(out, fh, indent=2, default=str)
    print(f"\n\ntotal runtime {out['total_seconds'] / 60:.1f} min")
    print(f"written: {out_dir}/run_all.json")
    return out


def _ints(s: str):
    return [int(x) for x in s.split(",") if x.strip()] if s else []


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--out", default=RESULTS)
    ap.add_argument("--budgets", default="",
                    help="extra attack step budgets, e.g. 20,40,60,100")
    ap.add_argument("--samples", default="",
                    help="extra attacker sample sizes (engines), e.g. 4,8,16")
    a = ap.parse_args()
    main(seed=a.seed, out_dir=a.out, budgets=_ints(a.budgets),
         samples=_ints(a.samples))
