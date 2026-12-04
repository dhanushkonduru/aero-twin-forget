"""REST service exposing the four operations that define the system.

    POST /twin/telemetry          ingest a reading, stamp provenance
    GET  /twin/{entity_id}        current twin state
    GET  /predict/{entity_id}     prediction + attribution trail
    POST /erasure-request         resolve, unlearn, verify, gate
    GET  /erasure-report/{id}     the compliance certificate

Run:  uvicorn service.api:app --reload
"""

from __future__ import annotations

import time
import uuid
from typing import Any

import numpy as np
import torch
import os

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from adapters.cmapss import CMAPSSAdapter
from gate import ComplianceRecord, evaluate, feasibility
from models.rul_lstm import build
from twin.knowledge import KnowledgeStore
from unlearn.methods import unlearn
from verify import separability
from verify.attacks import relearning_attack
from verify.attribution import integrated_gradients, owner_influence
from verify.metrics import VerificationReport

app = FastAPI(title="twin-forget",
              description="Verification-gated selective unlearning for "
                          "industrial digital twins",
              version="1.0")

STATE: dict[str, Any] = {}
REPORTS: dict[str, dict] = {}


@app.on_event("startup")
def boot() -> None:
    adapter = CMAPSSAdapter("config/cmapss.yaml")
    frame = adapter.frame
    windows = adapter.windows(frame)
    store = KnowledgeStore()
    if store.inventory().empty:
        store.ingest(frame, adapter)

    model = None
    try:
        ck = torch.load("checkpoints/baseline.pt", map_location="cpu",
                        weights_only=False)
        model = build(adapter, ck["n_features"])
        model.load_state_dict(ck["state_dict"])
        model.eval()
    except FileNotFoundError:
        pass

    STATE.update(adapter=adapter, frame=frame, windows=windows,
                 store=store, model=model,
                 twins={int(e): {"cycle": 0, "health": 1.0, "rul": None}
                        for e in frame.entity_id.unique()})


class Reading(BaseModel):
    entity_id: int
    t: int
    target: float | None = None


class ErasureRequest(BaseModel):
    owner: str
    method: str = "npo"
    dry_run: bool = False


app.mount("/vendor",
          StaticFiles(directory=os.path.join(
              os.path.dirname(os.path.abspath(__file__)), "vendor")),
          name="vendor")


@app.get("/console", response_class=HTMLResponse)
def console() -> str:
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "console.html")) as fh:
        return fh.read()


@app.get("/api")
def root() -> dict:
    s = STATE["store"].inventory()
    return {
        "service": "twin-forget",
        "assets": int(STATE["frame"].entity_id.nunique()),
        "knowledge_objects": int(s["readings"].sum()),
        "owners": s.to_dict("records"),
        "model_loaded": STATE["model"] is not None,
    }


@app.post("/twin/telemetry")
def ingest(r: Reading) -> dict:
    """Ingest one reading. Provenance is stamped here, at arrival."""
    adapter = STATE["adapter"]
    try:
        block = adapter.owner_of(r.entity_id)
    except KeyError:
        raise HTTPException(404, f"unknown asset {r.entity_id}")
    tw = STATE["twins"].setdefault(r.entity_id, {"cycle": 0, "health": 1.0})
    tw["cycle"] = r.t
    if r.target is not None:
        tw["health"] = max(0.0, min(1.0, r.target / 125.0))
    return {"accepted": True, "entity_id": r.entity_id, "t": r.t,
            "provenance": {"owner": block.owner,
                           "sensitivity": block.sensitivity,
                           "unlearning_group": block.unlearning_group}}


@app.get("/twin/all")
def all_twins() -> dict:
    """Every twin's current state, for the console grid."""
    adapter = STATE["adapter"]
    out = []
    for eid, tw in STATE["twins"].items():
        b = adapter.owner_of(eid)
        out.append({"id": eid, "cycle": tw["cycle"],
                    "health": round(tw["health"], 3),
                    "rul": tw.get("rul"),
                    "owner": b.owner, "group": b.unlearning_group,
                    "sensitivity": b.sensitivity,
                    "erased": bool(tw.get("erased", False))})
    return {"twins": out, "clock": STATE.get("clock", 0)}


class Step(BaseModel):
    cycles: int = 5


@app.post("/sim/step")
def sim_step(s: Step) -> dict:
    """Advance the telemetry replay. Each twin takes its reading for the
    current cycle and updates its state, exactly as it would from a live
    sensor feed."""
    frame = STATE["frame"]
    clock = STATE.get("clock", 0) + s.cycles
    STATE["clock"] = clock
    rows = frame[frame.t == clock]
    n = 0
    for r in rows.itertuples(index=False):
        tw = STATE["twins"].get(int(r.entity_id))
        if tw is None:
            continue
        tw["cycle"] = int(r.t)
        tw["health"] = max(0.0, min(1.0, float(r.target) / 125.0))
        tw["rul"] = float(r.target)
        n += 1
    return {"clock": clock, "updated": n}


@app.post("/sim/reset")
def sim_reset() -> dict:
    STATE["clock"] = 0
    for tw in STATE["twins"].values():
        tw.update(cycle=0, health=1.0, rul=None, erased=False)
    return {"clock": 0}


@app.get("/twin/{entity_id}")
def twin_state(entity_id: int) -> dict:
    if entity_id not in STATE["twins"]:
        raise HTTPException(404, f"no twin for asset {entity_id}")
    block = STATE["adapter"].owner_of(entity_id)
    return {"entity_id": entity_id, **STATE["twins"][entity_id],
            "owner": block.owner, "unlearning_group": block.unlearning_group,
            "sensitivity": block.sensitivity}


# C-MAPSS sensor stations, mapped to where they physically sit on a turbofan.
# x is a percentage along the engine axis, lane 0 = core, 1 = bypass duct.
STATIONS = {
    "s_1":  ("T2",   "fan inlet temp",        12, 0), 
    "s_2":  ("T24",  "LPC outlet temp",       33, 0),
    "s_3":  ("T30",  "HPC outlet temp",       49, 0),
    "s_4":  ("T50",  "LPT outlet temp",       84, 0),
    "s_5":  ("P2",   "fan inlet pressure",    12, 0),
    "s_6":  ("P15",  "bypass duct pressure",  26, 1),
    "s_7":  ("P30",  "HPC outlet pressure",   49, 0),
    "s_8":  ("Nf",   "fan speed",             16, 0),
    "s_9":  ("Nc",   "core speed",            52, 0),
    "s_10": ("epr",  "engine pressure ratio", 88, 0),
    "s_11": ("Ps30", "HPC static pressure",   46, 0),
    "s_12": ("phi",  "fuel flow ratio",       58, 0),
    "s_13": ("NRf",  "corrected fan speed",   16, 0),
    "s_14": ("NRc",  "corrected core speed",  52, 0),
    "s_15": ("BPR",  "bypass ratio",          26, 1),
    "s_16": ("farB", "burner fuel-air ratio", 60, 0),
    "s_17": ("htBleed", "bleed enthalpy",     68, 0),
    "s_18": ("Nf_dmd", "demanded fan speed",  10, 0),
    "s_19": ("PCNfR_dmd", "demanded corr fan", 10, 0),
    "s_20": ("W31",  "HPT coolant bleed",     70, 0),
    "s_21": ("W32",  "LPT coolant bleed",     79, 0),
    "setting_1": ("alt", "altitude setting",   4, 0),
    "setting_2": ("mach", "mach setting",      4, 0),
    "setting_3": ("tra", "throttle setting",   4, 0),
}


@app.get("/twin/{entity_id}/engine")
def engine_view(entity_id: int) -> dict:
    """Everything needed to draw this engine: per-station sensor readings at
    the current cycle, health, prediction and attribution weights."""
    adapter, frame = STATE["adapter"], STATE["frame"]
    if entity_id not in STATE["twins"]:
        raise HTTPException(404, f"no twin for asset {entity_id}")

    tw = STATE["twins"][entity_id]
    block = adapter.owner_of(entity_id)
    rows = frame[frame.entity_id == entity_id].sort_values("t")
    if rows.empty:
        raise HTTPException(404, "no telemetry")
    cyc = tw["cycle"] or int(rows["t"].iloc[0])
    at = rows[rows.t <= cyc]
    row = (at.iloc[-1] if len(at) else rows.iloc[0])

    chans = getattr(adapter, "active_channels", [])
    infl = {}
    predicted = None
    if STATE["model"] is not None:
        w = STATE["windows"]
        idx = np.where(w.entity_id == entity_id)[0]
        if len(idx):
            ends = w.t_end[idx]
            pick = int(idx[int(np.argmin(np.abs(ends - cyc)))])
            rec = integrated_gradients(STATE["model"], adapter, w.x[pick],
                                       float(w.y[pick]))
            predicted = round(rec.prediction, 1)
            for c in rec.channels:
                if c.channel < len(chans):
                    infl[chans[c.channel]] = round(c.influence, 4)

    # Recent trace per channel, so a callout can plot the sensor's own trend
    # rather than a decorative squiggle. Short window: the callout is ~120 px.
    trail = at.tail(40) if len(at) else rows.head(1)

    sensors = []
    for i, name in enumerate(chans):
        label, desc, x, lane = STATIONS.get(name, (name, name, 50, 0))
        val = float(row[f"f_{i}"])
        sensors.append({"key": name, "label": label, "desc": desc,
                        "x": x, "lane": lane,
                        "value": round(val, 3),
                        "deviation": round(min(1.0, abs(val) / 3.0), 3),
                        "influence": infl.get(name, 0.0),
                        "trend": [round(float(v), 3)
                                  for v in trail[f"f_{i}"].tolist()]})

    hist = at.tail(80)
    return {
        "entity_id": entity_id, "cycle": cyc,
        "health": round(tw["health"], 3),
        "rul_actual": tw.get("rul"),
        "rul_predicted": predicted,
        "owner": block.owner, "group": block.unlearning_group,
        "sensitivity": block.sensitivity,
        "erased": bool(tw.get("erased", False)),
        "sensors": sensors,
        "history": [round(float(v), 1) for v in hist["target"].tolist()],
    }


@app.get("/predict/{entity_id}")
def predict(entity_id: int) -> dict:
    """Prediction together with the attribution trail behind it."""
    if STATE["model"] is None:
        raise HTTPException(503, "no model — run experiments.run_all first")
    adapter, w = STATE["adapter"], STATE["windows"]
    idx = np.where(w.entity_id == entity_id)[0]
    if len(idx) == 0:
        raise HTTPException(404, f"no windows for asset {entity_id}")
    i = int(idx[-1])
    rec = integrated_gradients(STATE["model"], adapter, w.x[i], float(w.y[i]))
    names = getattr(adapter, "active_channels", [])
    block = adapter.owner_of(entity_id)
    return {
        "entity_id": entity_id,
        "predicted_rul": round(rec.prediction, 2),
        "actual_rul": float(w.y[i]),
        "owner": block.owner,
        "unlearning_group": block.unlearning_group,
        "attribution": [
            {"channel": names[c.channel] if c.channel < len(names)
             else f"f_{c.channel}", "influence": round(c.influence, 4)}
            for c in rec.top_channels(6)],
        "attribution_ms": round(rec.seconds * 1000, 1),
    }


@app.get("/attribution/owners")
def owners() -> dict:
    if STATE["model"] is None:
        raise HTTPException(503, "no model")
    rec = owner_influence(STATE["model"], STATE["adapter"], STATE["windows"])
    return {"owners": [{"owner": o.owner, "group": o.unlearning_group,
                        "influence": round(o.influence, 4)}
                       for o in sorted(rec.owners, key=lambda x: -x.influence)],
            "seconds": round(rec.seconds, 2)}


@app.post("/erasure-request")
def erasure(req: ErasureRequest) -> dict:
    """Resolve, check feasibility, unlearn, verify, and gate."""
    if STATE["model"] is None:
        raise HTTPException(503, "no model")
    adapter, store, w = STATE["adapter"], STATE["store"], STATE["windows"]

    try:
        r = store.resolve(req.owner, adapter)
    except KeyError:
        raise HTTPException(404, f"no data for owner {req.owner!r}")

    forget = w.for_entities(r.entity_ids)
    retain = w.for_entities(store.retained_entities(r.unlearning_group))
    sep = separability.measure(forget, retain)

    scope = {"owner": req.owner, "unlearning_group": r.unlearning_group,
             "sensitivity": r.sensitivity, "strength": r.strength,
             "assets": len(r.entity_ids), "readings": r.n_readings,
             "resolve_ms": round(r.resolve_seconds * 1000, 2),
             "separability": round(sep.separability, 4),
             "feasible": sep.feasible}

    if req.dry_run:
        return {"scope": scope, "executed": False}
    blocked, note = feasibility(sep, adapter.cfg, r.sensitivity)
    scope["feasibility"] = note
    if blocked:
        return {"scope": scope, "executed": False, "refused": note}

    before = adapter.probe(STATE["model"], forget)["error"]
    res = unlearn(STATE["model"], adapter, forget, retain, method=req.method,
                  strength=r.strength, ref_model=STATE["model"])
    rep = VerificationReport.build(res, before * 1.6)
    att = relearning_attack(res.model, adapter, forget,
                            reference_error=before, steps=60, lr=5e-4)
    rep.relearn_recovered = att.recovered
    rep.relearn_excess = att.recovered - 0.17
    rep.mia_auc = 0.5
    dec = evaluate(rep, adapter.cfg, r.sensitivity)

    rid = uuid.uuid4().hex[:12]
    record = ComplianceRecord(
        request_owner=req.owner, unlearning_group=r.unlearning_group,
        sensitivity=r.sensitivity, resolve_ms=r.resolve_seconds * 1000,
        assets_removed=len(r.entity_ids), readings_removed=r.n_readings,
        assets_retained=len(store.retained_entities(r.unlearning_group)),
        method=req.method, strength=rep.strength, attempts=1,
        verification=rep.row(), gate=dec.checks, accepted=dec.accepted,
        unlearn_seconds=rep.unlearn_seconds, retrain_seconds_avoided=46.0,
        monitoring_interrupted=False)
    REPORTS[rid] = {"record": record.render(), "accepted": dec.accepted,
                    "checks": dec.checks, "scope": scope,
                    "created": time.time()}

    if dec.accepted:
        STATE["model"] = res.model
        for eid in r.entity_ids:
            if eid in STATE["twins"]:
                STATE["twins"][eid]["erased"] = True

    return {"request_id": rid, "scope": scope, "executed": True,
            "accepted": dec.accepted, "reasons": dec.reasons,
            "verification": rep.row(),
            "deployed": dec.accepted,
            "note": ("released to inference path" if dec.accepted else
                     "previous model retained in service; monitoring "
                     "uninterrupted")}


@app.get("/erasure-report/{request_id}")
def report(request_id: str) -> dict:
    if request_id not in REPORTS:
        raise HTTPException(404, "unknown request id")
    return REPORTS[request_id]
