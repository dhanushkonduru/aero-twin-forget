"""NASA C-MAPSS turbofan degradation adapter.

Raw format: whitespace-separated, no header, one row per engine-cycle:
    unit  cycle  setting_1..3  s_1..s_21

Two things this adapter does that a single-file loader would not:

1. It can assemble a fleet from several C-MAPSS subsets at once, offsetting
   entity ids so they stay unique. Different subsets have different operating
   regimes and fault modes, so this is what gives the fleet genuinely distinct
   equipment populations to assign to different owners.

2. It normalises within operating condition. FD002 and FD004 cycle each engine
   through six regimes whose sensor levels differ by orders of magnitude; a
   single global z-score would bury the degradation signal under regime
   switching.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

from .base import DomainAdapter, Windows

RAW_COLUMNS = (["unit", "cycle"]
               + [f"setting_{i}" for i in (1, 2, 3)]
               + [f"s_{i}" for i in range(1, 22)])


class CMAPSSAdapter(DomainAdapter):

    def load(self) -> pd.DataFrame:
        cfg = self.cfg
        src = cfg["source"]
        base = src["path"]

        # Accept either a single subset or a list of them.
        if "subsets" in src:
            specs = [(s["name"], int(s.get("id_offset", 0)))
                     for s in src["subsets"]]
        else:
            specs = [(src["subset"], 0)]

        parts = []
        for name, offset in specs:
            path = os.path.join(base, f"train_{name}.txt")
            if not os.path.exists(path):
                raise FileNotFoundError(f"{path} not found")
            d = pd.read_csv(path, sep=r"\s+", header=None, names=RAW_COLUMNS)
            d["subset"] = name
            d["entity_id"] = d["unit"].astype(int) + offset
            parts.append(d)
        raw = pd.concat(parts, ignore_index=True)

        channels = list(cfg["schema"]["settings"]) + list(
            cfg["schema"]["sensors"])

        # Operating condition: the settings triple, rounded. FD001/FD003 have
        # one; FD002/FD004 have six.
        cond = (raw[["setting_1", "setting_2", "setting_3"]]
                .round(0).astype(int).astype(str).agg("_".join, axis=1))
        raw["_cond"] = cond
        self.n_conditions = int(cond.nunique())

        if cfg["schema"].get("drop_constant", True):
            keep = [c for c in channels if raw[c].std() > 1e-8]
            self.dropped_channels = sorted(set(channels) - set(keep))
            channels = keep
        self.active_channels = channels

        # Piecewise-linear RUL, computed per entity.
        last = raw.groupby("entity_id")["cycle"].transform("max")
        rul = (last - raw["cycle"]).clip(upper=cfg["task"]["rul_cap"])

        feats = raw[channels].astype("float32")
        self._per_condition = bool(
            cfg["schema"].get("normalise_per_condition", False)
            and self.n_conditions > 1)
        if self._per_condition:
            g = feats.groupby(raw["_cond"])
            mu = g.transform("mean")
            sd = g.transform("std").replace(0.0, 1.0).fillna(1.0)
            normed = ((feats - mu) / sd).fillna(0.0)
            self._cond_mean = g.mean()
            self._cond_std = g.std().replace(0.0, 1.0).fillna(1.0)
        else:
            mu, sd = feats.mean(), feats.std().replace(0.0, 1.0)
            normed = (feats - mu) / sd
            self._cond_mean, self._cond_std = mu, sd
        self.norm_mean, self.norm_std = mu, sd

        frame = pd.DataFrame({
            "entity_id": raw["entity_id"].astype(int),
            "t": raw["cycle"].astype(int),
            "target": rul.astype("float32"),
        })
        for i, c in enumerate(channels):
            frame[f"f_{i}"] = normed[c].to_numpy(dtype="float32")
        frame.attrs["channel_names"] = channels
        frame.attrs["subsets"] = [n for n, _ in specs]
        return frame

    # ------------------------------------------------------- reference set
    def reference_windows(self, subset: str, id_offset: int = 90000) -> Windows:
        """Windows from the C-MAPSS *test* engines of one subset.

        These engines are never used for training, unlearning or attacks, and
        they share the physics of the training engines from the same subset,
        so they are the non-member population for membership inference.
        Features are normalised with the training statistics; the target is
        the piecewise-linear RUL reconstructed from the published end-of-record
        RUL in RUL_<subset>.txt.
        """
        base = self.cfg["source"]["path"]
        d = pd.read_csv(os.path.join(base, f"test_{subset}.txt"), sep=r"\s+",
                        header=None, names=RAW_COLUMNS)
        rul_end = pd.read_csv(os.path.join(base, f"RUL_{subset}.txt"),
                              sep=r"\s+", header=None).iloc[:, 0].to_numpy()
        last = d.groupby("unit")["cycle"].transform("max")
        end = d["unit"].map(lambda u: rul_end[int(u) - 1])
        rul = (end + last - d["cycle"]).clip(upper=self.cfg["task"]["rul_cap"])

        feats = d[self.active_channels].astype("float32")
        if self._per_condition:
            cond = (d[["setting_1", "setting_2", "setting_3"]]
                    .round(0).astype(int).astype(str).agg("_".join, axis=1))
            unknown = set(cond) - set(self._cond_mean.index)
            if unknown:
                raise ValueError(f"operating conditions not seen in training: "
                                 f"{sorted(unknown)}")
            mu = self._cond_mean.loc[cond].to_numpy()
            sd = self._cond_std.loc[cond].to_numpy()
            normed = np.nan_to_num((feats.to_numpy() - mu) / sd)
        else:
            normed = ((feats - self._cond_mean) / self._cond_std).to_numpy()

        frame = pd.DataFrame({
            "entity_id": d["unit"].astype(int) + id_offset,
            "t": d["cycle"].astype(int),
            "target": rul.astype("float32"),
        })
        for i in range(normed.shape[1]):
            frame[f"f_{i}"] = normed[:, i].astype("float32")
        return self.windows(frame)

    def subset_of(self, owner: str) -> str:
        spec = next(s for s in self.cfg["ownership"] if s["owner"] == owner)
        return spec["subset"]

    # ------------------------------------------------------- ownership
    def owners(self):
        """Ownership blocks. Supports either a bare unit range (single-subset
        configs) or a subset-qualified range (multi-subset fleets)."""
        from .base import OwnerBlock

        offsets = {}
        src = self.cfg["source"]
        if "subsets" in src:
            offsets = {s["name"]: int(s.get("id_offset", 0))
                       for s in src["subsets"]}

        blocks = []
        for spec in self.cfg["ownership"]:
            lo, hi = spec["units"]
            off = offsets.get(spec.get("subset"), 0)
            blocks.append(OwnerBlock(
                owner=spec["owner"],
                department=spec["department"],
                sensitivity=spec["sensitivity"],
                contract=spec["contract"],
                unlearning_group=spec["unlearning_group"],
                entity_ids=list(range(lo + off, hi + off + 1)),
            ))
        return blocks

    # ------------------------------------------------------- windowing
    def windows(self, frame: pd.DataFrame) -> Windows:
        cfg = self.cfg["task"]
        w, stride = int(cfg["window"]), int(cfg["stride"])
        fcols = [c for c in frame.columns if c.startswith("f_")]

        xs, ys, ids, ends = [], [], [], []
        for unit, grp in frame.groupby("entity_id", sort=True):
            grp = grp.sort_values("t")
            arr = grp[fcols].to_numpy(dtype="float32")
            tgt = grp["target"].to_numpy(dtype="float32")
            cyc = grp["t"].to_numpy()
            if len(arr) < w:
                continue
            for start in range(0, len(arr) - w + 1, stride):
                xs.append(arr[start:start + w])
                ys.append(tgt[start + w - 1])
                ids.append(unit)
                ends.append(cyc[start + w - 1])

        return Windows(
            x=np.stack(xs),
            y=np.asarray(ys, dtype="float32"),
            entity_id=np.asarray(ids, dtype=int),
            t_end=np.asarray(ends, dtype=int),
        )

    # ------------------------------------------------------- probing
    def probe(self, model, windows: Windows) -> dict[str, float]:
        """Replay windows through the model and measure prediction quality.
        This is the sole definition of 'can the model still predict this
        asset' for this domain, and the only thing verification consumes."""
        import torch

        if len(windows) == 0:
            return {k: float("nan") for k in
                    ("error", "rmse", "mae", "nasa_score", "nll")} | {"n": 0}

        model.eval()
        device = next(model.parameters()).device
        mus, vars_ = [], []
        with torch.no_grad():
            for i in range(0, len(windows), 1024):
                xb = torch.from_numpy(windows.x[i:i + 1024]).to(device)
                m, v = model(xb)
                mus.append(m.cpu().numpy())
                vars_.append(v.cpu().numpy())
        mu = np.concatenate(mus).ravel()
        var = np.concatenate(vars_).ravel()
        y = windows.y
        err = mu - y

        rmse = float(np.sqrt(np.mean(err ** 2)))
        mae = float(np.mean(np.abs(err)))
        # NASA asymmetric score: late predictions penalised harder than early.
        score = float(np.mean(np.where(err < 0,
                                       np.exp(-err / 13.0) - 1.0,
                                       np.exp(err / 10.0) - 1.0)))
        nll = float(np.mean(0.5 * (np.log(2 * np.pi * var) + err ** 2 / var)))

        return {"error": rmse, "rmse": rmse, "mae": mae,
                "nasa_score": score, "nll": nll, "n": int(len(windows))}
