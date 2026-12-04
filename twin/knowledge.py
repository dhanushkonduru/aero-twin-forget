"""Knowledge manager and knowledge repository.

The central idea of the system: a sensor reading is never stored as a bare
measurement. At the moment of ingestion it is promoted to a *knowledge
object* carrying who owns it, how sensitive it is, and which unlearning group
it belongs to.

The cost of being able to forget is therefore paid once, cheaply, at
ingestion — rather than as a forensic reconstruction under time pressure
after an erasure request arrives. Resolving a request is then a single
indexed query, not a search.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sqlalchemy import (Column, Float, Index, Integer, String, create_engine,
                        func, select)
from sqlalchemy.orm import Session, declarative_base

Base = declarative_base()


class KnowledgeObject(Base):
    """One sensor reading plus its provenance. Fields 5 onward are the
    provenance metadata that does not exist in the public dataset and that
    makes selective erasure possible."""

    __tablename__ = "knowledge"

    reading_id = Column(Integer, primary_key=True)       # 114a
    entity_id = Column(Integer, nullable=False)          # 114b  asset
    t = Column(Integer, nullable=False)                  # 114b  time index
    target = Column(Float, nullable=False)               # measured RUL
    # --- provenance, written at ingestion -------------------------------
    owner = Column(String, nullable=False)               # 114e
    department = Column(String, nullable=False)
    sensitivity = Column(String, nullable=False)         # 114f
    contract = Column(String, nullable=False)            # 114g retention
    unlearning_group = Column(String, nullable=False)    # 114i
    ingested_at = Column(Float, nullable=False)

    __table_args__ = (
        # The index that makes erasure-request resolution O(log n) rather
        # than a scan. This is the mechanism claimed in aspect 1.
        Index("ix_unlearning_group", "unlearning_group"),
        Index("ix_entity", "entity_id"),
        Index("ix_owner", "owner"),
    )


@dataclass
class ResolvedRequest:
    """The outcome of resolving an erasure request against the repository."""

    owner: str
    unlearning_group: str
    sensitivity: str
    strength: float
    entity_ids: list[int]
    n_readings: int
    n_retained: int
    resolve_seconds: float

    def summary(self) -> str:
        return (f"{self.owner} -> group {self.unlearning_group} "
                f"({self.sensitivity}, strength {self.strength}): "
                f"{len(self.entity_ids)} assets, {self.n_readings} readings "
                f"to forget, {self.n_retained} retained "
                f"[resolved in {self.resolve_seconds * 1000:.1f} ms]")


class KnowledgeStore:
    """The knowledge repository (140)."""

    def __init__(self, url: str = "sqlite:///checkpoints/knowledge.db",
                 echo: bool = False):
        self.engine = create_engine(url, echo=echo, future=True)
        Base.metadata.create_all(self.engine)

    # ---------------------------------------------------------- ingestion
    def ingest(self, frame: pd.DataFrame, adapter, batch: int = 5000) -> int:
        """Stamp every row of the standard frame with provenance and store it.

        This is the knowledge manager (130). Note that ownership is looked up
        from the adapter's declared blocks — it is *declared*, never inferred
        from the data.
        """
        self.clear()
        now = time.time()
        rows: list[dict] = []
        # Pre-resolve entity -> owner so the per-row cost is a dict lookup.
        owner_of: dict[int, object] = {}
        for block in adapter.owners():
            for eid in block.entity_ids:
                owner_of[eid] = block

        for rid, r in enumerate(frame.itertuples(index=False), start=1):
            block = owner_of[int(r.entity_id)]
            rows.append({
                "reading_id": rid,
                "entity_id": int(r.entity_id),
                "t": int(r.t),
                "target": float(r.target),
                "owner": block.owner,
                "department": block.department,
                "sensitivity": block.sensitivity,
                "contract": block.contract,
                "unlearning_group": block.unlearning_group,
                "ingested_at": now,
            })

        with Session(self.engine) as s:
            for i in range(0, len(rows), batch):
                s.bulk_insert_mappings(KnowledgeObject, rows[i:i + batch])
            s.commit()
        return len(rows)

    def clear(self) -> None:
        with Session(self.engine) as s:
            s.query(KnowledgeObject).delete()
            s.commit()

    # ---------------------------------------------------------- resolution
    def resolve(self, owner: str, adapter) -> ResolvedRequest:
        """Resolve an erasure request naming an owner into an exact target set.

        A single indexed query. No similarity measure, no explanation input,
        no search over training data — the distinction from the closest
        prior art.
        """
        t0 = time.perf_counter()
        with Session(self.engine) as s:
            group = s.execute(
                select(KnowledgeObject.unlearning_group,
                       KnowledgeObject.sensitivity)
                .where(KnowledgeObject.owner == owner)
                .limit(1)
            ).first()
            if group is None:
                raise KeyError(f"no knowledge objects for owner {owner!r}")
            ug, sensitivity = group

            entity_ids = [row[0] for row in s.execute(
                select(KnowledgeObject.entity_id)
                .where(KnowledgeObject.unlearning_group == ug)
                .distinct()
                .order_by(KnowledgeObject.entity_id)
            )]
            n_forget = s.execute(
                select(func.count()).select_from(KnowledgeObject)
                .where(KnowledgeObject.unlearning_group == ug)
            ).scalar_one()
            n_total = s.execute(
                select(func.count()).select_from(KnowledgeObject)
            ).scalar_one()
        elapsed = time.perf_counter() - t0

        return ResolvedRequest(
            owner=owner,
            unlearning_group=ug,
            sensitivity=sensitivity,
            strength=adapter.strength_for(sensitivity),
            entity_ids=entity_ids,
            n_readings=int(n_forget),
            n_retained=int(n_total - n_forget),
            resolve_seconds=elapsed,
        )

    def retained_entities(self, exclude_group: str) -> list[int]:
        with Session(self.engine) as s:
            return [r[0] for r in s.execute(
                select(KnowledgeObject.entity_id)
                .where(KnowledgeObject.unlearning_group != exclude_group)
                .distinct().order_by(KnowledgeObject.entity_id))]

    def delete_group(self, unlearning_group: str) -> int:
        """Delete the records themselves. Note that this is the step a
        conventional system stops at — and that on its own it changes the
        model not at all."""
        with Session(self.engine) as s:
            n = (s.query(KnowledgeObject)
                 .filter(KnowledgeObject.unlearning_group == unlearning_group)
                 .delete())
            s.commit()
        return int(n)

    # ---------------------------------------------------------- reporting
    def inventory(self) -> pd.DataFrame:
        with Session(self.engine) as s:
            rows = s.execute(
                select(KnowledgeObject.owner,
                       KnowledgeObject.unlearning_group,
                       KnowledgeObject.sensitivity,
                       func.count(KnowledgeObject.reading_id),
                       func.count(func.distinct(KnowledgeObject.entity_id)))
                .group_by(KnowledgeObject.unlearning_group)
                .order_by(KnowledgeObject.unlearning_group)
            ).all()
        return pd.DataFrame(rows, columns=["owner", "unlearning_group",
                                           "sensitivity", "readings",
                                           "assets"])
