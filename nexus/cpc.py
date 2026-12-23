"""CPC event journal: replayable cognition, never a device executor."""
from __future__ import annotations

import json
import math
import sqlite3
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


class Conflict(RuntimeError):
    """Revision, event identity or lifecycle conflict."""


def _identity(value: Any) -> None:
    if not isinstance(value, str) or not value.strip() or len(value) > 256:
        raise ValueError("invalid identity")


def _vector(value: Any) -> None:
    if not isinstance(value, list) or not 1 <= len(value) <= 4096:
        raise ValueError("invalid vector")
    if any(type(v) not in (int, float) or not math.isfinite(v) for v in value):
        raise ValueError("nonfinite or invalid vector")


@dataclass
class State:
    """Projected journal state: revision, latest per-body observations and proposals."""

    revision: int = 0
    bodies: dict[str, dict[str, Any]] = field(default_factory=dict)
    proposals: dict[str, dict[str, Any]] = field(default_factory=dict)


def reduce_event(state: State, seq: int, event_id: str, kind: str, body: str,
                 data: dict[str, Any]) -> State:
    """Project one event onto ``state`` without external I/O; callers serialize writers."""
    if seq != state.revision + 1:
        raise Conflict("noncontiguous revision")
    _identity(event_id)
    _identity(body)
    if not isinstance(data, dict):
        raise ValueError("payload must be an object")
    if kind == "observation":
        if set(data) != {"source_seq", "latent"}:
            raise ValueError("invalid observation fields")
        n = data["source_seq"]
        _vector(data["latent"])
        if type(n) is not int or n < 1:
            raise ValueError("invalid source sequence")
        previous = state.bodies.get(body)
        if previous and n <= previous["source_seq"]:
            raise Conflict("out-of-order observation")
        if previous and len(previous["latent"]) != len(data["latent"]):
            raise Conflict("latent dimension changed")
        state.bodies[body] = dict(data, revision=seq)
    elif kind == "proposal":
        if set(data) != {"observation_revision", "action", "model_id"}:
            raise ValueError("invalid proposal fields")
        _vector(data["action"])
        _identity(data["model_id"])
        observation = state.bodies.get(body)
        if (not observation or type(data["observation_revision"]) is not int
                or data["observation_revision"] != observation["revision"]):
            raise Conflict("stale observation")
        if any(p["body"] == body and p["status"] in ("proposed", "unknown")
               for p in state.proposals.values()):
            raise Conflict("body has unresolved proposal")
        state.proposals[event_id] = dict(data, body=body, status="proposed")
    elif kind == "receipt":
        if set(data) != {"proposal_id", "status", "evidence_ref"}:
            raise ValueError("invalid receipt fields")
        _identity(data["proposal_id"])
        _identity(data["evidence_ref"])
        p = state.proposals.get(data["proposal_id"])
        if not p or p["body"] != body or p["status"] not in ("proposed", "unknown"):
            raise Conflict("unknown or terminal proposal")
        if data["status"] not in ("confirmed", "failed", "cancelled", "unknown"):
            raise ValueError("invalid receipt status")
        p.update(status=data["status"], evidence_ref=data["evidence_ref"])
    else:
        raise ValueError("unknown event kind")
    state.revision = seq
    return state


class Journal:
    """Single local SQLite database, independently sequenced per agent.

    Caller-supplied receipts are claims, not authenticated proof. A proposal
    does not authorize execution. Reopening/replay never dispatches actions.
    """

    def __init__(self, path: str | Path, agent_id: str) -> None:
        _identity(agent_id)
        if str(path) == ":memory:":
            raise ValueError("persistent path required")
        self.path, self.agent_id = str(path), agent_id
        with closing(self._connect()) as db:
            db.execute("""CREATE TABLE IF NOT EXISTS cpc_events (
                agent TEXT NOT NULL, seq INTEGER NOT NULL,
                event_id TEXT NOT NULL, kind TEXT NOT NULL,
                body TEXT NOT NULL, payload TEXT NOT NULL,
                PRIMARY KEY(agent, seq), UNIQUE(agent, event_id))""")
            db.commit()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path, timeout=5)

    def _project(self, db: sqlite3.Connection) -> State:
        state = State()
        for seq, event_id, kind, body, payload in db.execute(
            """SELECT seq,event_id,kind,body,payload FROM cpc_events
               WHERE agent=? ORDER BY seq""", (self.agent_id,)
        ):
            reduce_event(state, seq, event_id, kind, body, json.loads(payload))
        return state

    def state(self) -> State:
        """Replay the journal and return the current projection."""
        with closing(self._connect()) as db:
            return self._project(db)

    def append(self, event_id: str, kind: str, body: str, data: Any, *,
               expected_revision: int) -> int:
        """Append one event, returning its revision; identical retries are idempotent."""
        _identity(event_id)
        _identity(body)
        if type(expected_revision) is not int or expected_revision < 0:
            raise ValueError("invalid expected revision")
        payload = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            existing = db.execute(
                """SELECT seq,kind,body,payload FROM cpc_events
                   WHERE agent=? AND event_id=?""", (self.agent_id, event_id)
            ).fetchone()
            if existing:
                if existing[1:] != (kind, body, payload):
                    raise Conflict("event id reused with different content")
                return existing[0]
            state = self._project(db)
            if state.revision != expected_revision:
                raise Conflict("stale journal revision")
            seq = state.revision + 1
            reduce_event(state, seq, event_id, kind, body, json.loads(payload))
            db.execute("INSERT INTO cpc_events VALUES (?,?,?,?,?,?)",
                       (self.agent_id, seq, event_id, kind, body, payload))
            return seq
