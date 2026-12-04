"""MQTT telemetry ingestion (component 110).

Publishes sensor records onto a broker topic per asset and subscribes on the
other side, so ingestion, provenance stamping and twin synchronisation all
happen on genuinely asynchronous message arrival rather than by iterating a
dataframe.

Falls back to an in-process broker-less loop when no MQTT broker is reachable,
so the pipeline runs anywhere; `used_broker` on the result records which path
was taken, and nothing downstream behaves differently either way.

    brew install mosquitto && brew services start mosquitto
"""

from __future__ import annotations

import json
import queue
import threading
import time
from dataclasses import dataclass, field

import pandas as pd

TOPIC_ROOT = "twin/telemetry"
DEFAULT_HOST, DEFAULT_PORT = "localhost", 1883


@dataclass
class StreamStats:
    published: int = 0
    received: int = 0
    seconds: float = 0.0
    used_broker: bool = False
    host: str = ""
    per_asset: dict[int, int] = field(default_factory=dict)

    @property
    def rate(self) -> float:
        return self.received / self.seconds if self.seconds > 0 else 0.0

    def summary(self) -> str:
        mode = f"MQTT broker at {self.host}" if self.used_broker \
            else "in-process fallback (no broker reachable)"
        return (f"{self.received}/{self.published} messages in "
                f"{self.seconds:.2f}s ({self.rate:,.0f} msg/s) via {mode}")


def broker_available(host: str = DEFAULT_HOST, port: int = DEFAULT_PORT,
                     timeout: float = 1.0) -> bool:
    import socket
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def _payload(row) -> str:
    return json.dumps({"entity_id": int(row.entity_id), "t": int(row.t),
                       "target": float(row.target)})


def stream(frame: pd.DataFrame, on_message, host: str = DEFAULT_HOST,
           port: int = DEFAULT_PORT, limit: int | None = None,
           qos: int = 0, verbose: bool = True) -> StreamStats:
    """Publish `frame` row by row and invoke `on_message(dict)` per arrival.

    on_message is where the knowledge manager stamps provenance — the
    ingestion-time write that the whole system depends on.
    """
    rows = frame if limit is None else frame.head(limit)
    stats = StreamStats(host=f"{host}:{port}")

    if not broker_available(host, port):
        if verbose:
            print(f"  no MQTT broker at {host}:{port} — using in-process "
                  f"fallback")
        t0 = time.perf_counter()
        for r in rows.itertuples(index=False):
            msg = json.loads(_payload(r))
            on_message(msg)
            stats.published += 1
            stats.received += 1
            stats.per_asset[msg["entity_id"]] = \
                stats.per_asset.get(msg["entity_id"], 0) + 1
        stats.seconds = time.perf_counter() - t0
        return stats

    import paho.mqtt.client as mqtt

    inbox: queue.Queue = queue.Queue()
    ready = threading.Event()

    sub = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="twin-sub")
    sub.on_connect = lambda c, u, f, rc, p=None: (
        c.subscribe(f"{TOPIC_ROOT}/#", qos), ready.set())
    sub.on_message = lambda c, u, m: inbox.put(m.payload)
    sub.connect(host, port, keepalive=30)
    sub.loop_start()
    ready.wait(timeout=5.0)

    pub = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="twin-pub")
    pub.connect(host, port, keepalive=30)
    pub.loop_start()

    stats.used_broker = True
    t0 = time.perf_counter()

    for r in rows.itertuples(index=False):
        pub.publish(f"{TOPIC_ROOT}/{int(r.entity_id)}", _payload(r), qos=qos)
        stats.published += 1

    deadline = time.perf_counter() + 20.0
    while stats.received < stats.published and time.perf_counter() < deadline:
        try:
            raw = inbox.get(timeout=0.25)
        except queue.Empty:
            continue
        msg = json.loads(raw)
        on_message(msg)
        stats.received += 1
        stats.per_asset[msg["entity_id"]] = \
            stats.per_asset.get(msg["entity_id"], 0) + 1

    stats.seconds = time.perf_counter() - t0
    pub.loop_stop(); pub.disconnect()
    sub.loop_stop(); sub.disconnect()
    return stats
