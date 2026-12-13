"""SQLite history: generated items + attempts, and combo weights.

Selection is driven by (structure, lens, constraint) *pairings*, not single
topics — a cue-selection error on "Markov seen through the eigen lens" should
resurface that pairing, not every Markov item (SPEC.md §4.3).
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

from .ir import (
    ATTEMPT_STATUSES,
    ERROR_TYPES,
    Item,
    all_combos,
)

Combo = tuple[str, str, str]

_SCHEMA = """
CREATE TABLE IF NOT EXISTS items (
    item_id           TEXT PRIMARY KEY,
    seed              INTEGER NOT NULL,
    generator_version INTEGER NOT NULL,
    structure         TEXT NOT NULL,
    lens              TEXT NOT NULL,
    "constraint"      TEXT NOT NULL,
    difficulty        INTEGER NOT NULL,
    payload           TEXT NOT NULL,
    created_at        TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE TABLE IF NOT EXISTS attempts (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    item_id      TEXT NOT NULL REFERENCES items(item_id),
    status       TEXT NOT NULL CHECK (status IN ('solved', 'hinted', 'wrong')),
    error_type   TEXT CHECK (error_type IS NULL OR error_type IN
                   ('cue_selection', 'execution', 'constraint', 'other')),
    seconds      REAL,
    attempted_at TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS idx_items_combo
    ON items(structure, lens, "constraint");
CREATE INDEX IF NOT EXISTS idx_attempts_item ON attempts(item_id);
"""


class WorkbookStore:
    """Local-first SQLite store for items and attempt history."""

    def __init__(self, path: str | Path = "workbook.db") -> None:
        self.path = Path(path)
        self.conn = sqlite3.connect(self.path)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON")
        self.conn.executescript(_SCHEMA)
        self.conn.commit()

    # -- lifecycle ---------------------------------------------------------
    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> "WorkbookStore":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    # -- items -------------------------------------------------------------
    def add_item(self, item: Item) -> bool:
        """Insert an item; returns False if the id already existed."""
        cur = self.conn.execute(
            "INSERT OR IGNORE INTO items "
            '(item_id, seed, generator_version, structure, lens, "constraint", '
            " difficulty, payload) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                item.id, item.seed, item.generator_version,
                item.structure_concept, item.lens_concept,
                item.constraint_concept, item.difficulty,
                json.dumps(item.to_dict(), sort_keys=True),
            ),
        )
        self.conn.commit()
        return cur.rowcount == 1

    def get_item(self, item_id: str) -> Item | None:
        row = self.conn.execute(
            "SELECT payload FROM items WHERE item_id = ?", (item_id,)
        ).fetchone()
        return Item.from_dict(json.loads(row["payload"])) if row else None

    def list_items(self) -> list[Item]:
        rows = self.conn.execute(
            "SELECT payload FROM items ORDER BY created_at, item_id"
        ).fetchall()
        return [Item.from_dict(json.loads(r["payload"])) for r in rows]

    def item_count(self) -> int:
        return int(self.conn.execute("SELECT COUNT(*) FROM items").fetchone()[0])

    # -- attempts ----------------------------------------------------------
    def record_attempt(
        self,
        item_id: str,
        status: str,
        error_type: str | None = None,
        seconds: float | None = None,
    ) -> int:
        if status not in ATTEMPT_STATUSES:
            raise ValueError(f"status must be one of {ATTEMPT_STATUSES}, got {status!r}")
        if error_type is not None and error_type not in ERROR_TYPES:
            raise ValueError(f"error_type must be one of {ERROR_TYPES}, got {error_type!r}")
        if status == "solved" and error_type is not None:
            raise ValueError("a solved attempt cannot carry an error_type")
        if seconds is not None and seconds < 0:
            raise ValueError("seconds must be non-negative")
        if self.get_item(item_id) is None:
            raise KeyError(f"unknown item_id {item_id!r} (generate it first)")
        cur = self.conn.execute(
            "INSERT INTO attempts (item_id, status, error_type, seconds) "
            "VALUES (?, ?, ?, ?)",
            (item_id, status, error_type, seconds),
        )
        self.conn.commit()
        return int(cur.lastrowid)

    def attempts_for(self, item_id: str) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT * FROM attempts WHERE item_id = ? ORDER BY id", (item_id,)
        ).fetchall()
        return [dict(r) for r in rows]

    # -- weights + stats ---------------------------------------------------
    def combo_attempts(self) -> dict[Combo, list[dict[str, Any]]]:
        """Attempts grouped by their item's (structure, lens, constraint)."""
        rows = self.conn.execute(
            'SELECT a.status, a.error_type, i.structure, i.lens, i."constraint" AS "constraint" '
            "FROM attempts a JOIN items i ON i.item_id = a.item_id"
        ).fetchall()
        grouped: dict[Combo, list[dict[str, Any]]] = {}
        for r in rows:
            combo = (r["structure"], r["lens"], r["constraint"])
            grouped.setdefault(combo, []).append(
                {"status": r["status"], "error_type": r["error_type"]}
            )
        return grouped

    def combo_weights(self) -> dict[Combo, float]:
        """Sampling weight per pairing.

        Unseen pairings get a discovery bonus; wrong/hinted attempts boost a
        pairing (cue-selection errors most — that's the fusion skill), solved
        attempts decay it.  Floored so mastered pairings still rotate in.
        """
        grouped = self.combo_attempts()
        weights: dict[Combo, float] = {}
        for combo in all_combos():
            attempts = grouped.get(combo, [])
            if not attempts:
                weights[combo] = 1.5
                continue
            weight = 1.0
            for att in attempts:
                if att["status"] == "wrong":
                    weight += 1.0
                    if att["error_type"] == "cue_selection":
                        weight += 0.5
                elif att["status"] == "hinted":
                    weight += 0.4
                elif att["status"] == "solved":
                    weight -= 0.15
            weights[combo] = max(0.2, weight)
        return weights

    def stats(self) -> dict[str, Any]:
        by_status = {
            r["status"]: int(r["n"])
            for r in self.conn.execute(
                "SELECT status, COUNT(*) AS n FROM attempts GROUP BY status"
            )
        }
        by_error = {
            r["error_type"]: int(r["n"])
            for r in self.conn.execute(
                "SELECT error_type, COUNT(*) AS n FROM attempts "
                "WHERE error_type IS NOT NULL GROUP BY error_type"
            )
        }
        return {
            "items": self.item_count(),
            "attempts": {
                "by_status": by_status,
                "by_error_type": by_error,
                "total": sum(by_status.values()),
            },
            "combo_weights": {
                "/".join(combo): round(w, 3)
                for combo, w in sorted(self.combo_weights().items())
            },
        }
