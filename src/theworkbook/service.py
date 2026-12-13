"""Application service layer shared by the CLI, MCP server, and future GUI.

All workbook operations (generate / build history-weighted set / mark /
stats / replay / verify / catalog) live here exactly once.  The CLI in
``cli.py`` is a thin argparse wrapper over these functions; the MCP server
in ``mcp_server.py`` calls the same functions with workspace-confined paths.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

from .generators import FUSED_TEMPLATES, generate_item
from .ir import (
    STRUCTURE_CONSTRAINTS,
    STRUCTURE_LENSES,
    Item,
    all_combos,
    fuvest_combos,
)
from .oracle import VerificationError, verify_item
from .render import write_outputs
from .selection import build_set as _selection_build_set
from .store import WorkbookStore


def _ensure_parent(db_path: str | Path) -> Path:
    path = Path(db_path)
    if path.parent and str(path.parent) != "":
        path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _derive_seed(master_seed: int, index: int, combo: tuple[str, str, str]) -> int:
    rng = random.Random(f"gen|{master_seed}|{index}|{'/'.join(combo)}")
    return rng.randrange(0, 1_000_000_000)


def _combo_deck(rng: random.Random, structure, lens, constraint) -> list[tuple[str, str, str]]:
    combos = [
        c for c in all_combos()
        if (structure is None or c[0] == structure)
        and (lens is None or c[1] == lens)
        and (constraint is None or c[2] == constraint)
    ]
    if not combos:
        hint = ""
        if structure is not None:
            hint = (f" valid lenses: {', '.join(STRUCTURE_LENSES[structure])}; "
                    f"valid constraints: {', '.join(STRUCTURE_CONSTRAINTS[structure])}")
        raise ValueError(
            f"no valid combo matches structure={structure!r} lens={lens!r} "
            f"constraint={constraint!r}.{hint}"
        )
    rng.shuffle(combos)
    return combos


def _fuvest_sequence(rng: random.Random, count: int, structure, lens,
                     constraint) -> list[tuple[str, str, str]]:
    """Fused-problem combos balanced across the five program blocks."""
    if structure not in (None, "fused_problem"):
        raise ValueError(
            "--fuvest generates fused_problem items; "
            f"got --structure {structure!r}"
        )
    if constraint not in (None, "none"):
        raise ValueError(
            "--fuvest fused items only support --constraint none; "
            f"got {constraint!r}"
        )
    by_block: dict[int, list[tuple[str, str, str]]] = {}
    for lens_name, meta in FUSED_TEMPLATES.items():
        if lens is not None and lens_name != lens:
            continue
        by_block.setdefault(int(meta["primary_block"]), []).append(
            ("fused_problem", lens_name, "none"))
    decks = [by_block[b] for b in sorted(by_block)]
    for deck in decks:
        rng.shuffle(deck)
    if not decks:
        raise ValueError("no FUVEST fused template matches the lens filter")
    base, rem = divmod(count, len(decks))
    sequence: list[tuple[str, str, str]] = []
    for bi, deck in enumerate(decks):
        take = base + (1 if bi < rem else 0)
        pos = 0
        for _taken in range(take):
            if pos >= len(deck):
                rng.shuffle(deck)
                pos = 0
            sequence.append(deck[pos])
            pos += 1
    return sequence


def _summarise(items: list[Item], paths: dict[str, Path]) -> dict[str, Any]:
    return {
        "count": len(items),
        "items": [
            {
                "id": item.id,
                "structure": item.structure_concept,
                "lens": item.lens_concept,
                "constraint": item.constraint_concept,
                "seed": item.seed,
                "difficulty": item.difficulty,
                "concepts": item.tags.get("concepts"),
                "blocks": item.tags.get("blocks"),
            }
            for item in items
        ],
        "paths": {name: str(path) for name, path in paths.items()},
    }


def catalog() -> dict[str, Any]:
    """Structures/lenses/constraints registry with combo counts."""
    return {
        "structures": {
            structure: {
                "lenses": list(STRUCTURE_LENSES[structure]),
                "constraints": list(STRUCTURE_CONSTRAINTS[structure]),
                "combos": len(STRUCTURE_LENSES[structure])
                * len(STRUCTURE_CONSTRAINTS[structure]),
            }
            for structure in STRUCTURE_LENSES
        },
        "total_combos": len(all_combos()),
        "fuvest_combos": len(fuvest_combos()),
        "fused_templates": {
            lens: {
                "concepts": list(meta["concepts"]),
                "blocks": list(meta["blocks"]),
                "primary_block": int(meta["primary_block"]),
            }
            for lens, meta in FUSED_TEMPLATES.items()
        },
    }


def generate_set(
    db_path: str | Path,
    seed: int,
    count: int,
    difficulty: int = 2,
    structure: str | None = None,
    lens: str | None = None,
    constraint: str | None = None,
    fuvest: bool = False,
    out_dir: str | Path | None = None,
    lang: str = "en",
) -> dict[str, Any]:
    """Generate ``count`` seeded items, store them, optionally render files."""
    if count < 1:
        raise ValueError("count must be positive")
    rng = random.Random(f"gen-combos|{seed}")
    if fuvest:
        sequence = _fuvest_sequence(rng, count, structure, lens, constraint)
    else:
        deck = _combo_deck(rng, structure, lens, constraint)
        sequence = []
        for index in range(count):
            if index > 0 and index % len(deck) == 0:
                rng.shuffle(deck)
            sequence.append(deck[index % len(deck)])
    items: list[Item] = []
    with WorkbookStore(_ensure_parent(db_path)) as store:
        for index, (struct, lens_name, constraint_name) in enumerate(sequence):
            item_seed = _derive_seed(seed, index, (struct, lens_name, constraint_name))
            item = generate_item(item_seed, struct, lens_name, constraint_name,
                                 difficulty, lang=lang)
            store.add_item(item)
            items.append(item)
    paths = write_outputs(items, out_dir) if out_dir is not None else {}
    return _summarise(items, paths)


def build_history_set(
    db_path: str | Path,
    seed: int,
    count: int,
    difficulty: int = 2,
    structure: str | None = None,
    fuvest: bool = False,
    out_dir: str | Path | None = None,
    lang: str = "en",
) -> dict[str, Any]:
    """History-weighted set (weakest pairing first), optionally FUVEST-fused."""
    combos = ([("fused_problem", lens_name, "none") for lens_name in FUSED_TEMPLATES]
              if fuvest else None)
    structures = (structure,) if structure else None
    with WorkbookStore(_ensure_parent(db_path)) as store:
        items = _selection_build_set(
            store, seed, count, difficulty, structures, combos=combos, lang=lang)
    paths = write_outputs(items, out_dir) if out_dir is not None else {}
    return _summarise(items, paths)


def mark_attempt(
    db_path: str | Path,
    item_id: str,
    status: str,
    error_type: str | None = None,
    seconds: float | None = None,
) -> dict[str, Any]:
    with WorkbookStore(_ensure_parent(db_path)) as store:
        attempt_id = store.record_attempt(item_id, status, error_type, seconds)
    return {"attempt_id": attempt_id, "item_id": item_id, "status": status}


def get_stats(db_path: str | Path) -> dict[str, Any]:
    with WorkbookStore(_ensure_parent(db_path)) as store:
        return store.stats()


def list_items(db_path: str | Path, limit: int = 50) -> list[dict[str, Any]]:
    with WorkbookStore(_ensure_parent(db_path)) as store:
        return [item.to_dict() for item in store.list_items()[:limit]]


def get_item(db_path: str | Path, item_id: str) -> dict[str, Any]:
    with WorkbookStore(_ensure_parent(db_path)) as store:
        item = store.get_item(item_id)
    if item is None:
        raise KeyError(f"unknown item_id {item_id!r}")
    return item.to_dict()


def replay_item(db_path: str | Path, item_id: str) -> bool:
    """True iff regenerating from the stored seed/spec reproduces the item."""
    with WorkbookStore(_ensure_parent(db_path)) as store:
        stored = store.get_item(item_id)
    if stored is None:
        raise KeyError(f"unknown item_id {item_id!r}")
    regenerated = generate_item(
        stored.seed, stored.structure_concept, stored.lens_concept,
        stored.constraint_concept, stored.difficulty,
        lang=str(stored.tags.get("lang", "en")),
    )
    return regenerated.to_dict() == stored.to_dict()


def verify_items(
    db_path: str | Path,
    item_id: str | None = None,
    verify_all: bool = False,
) -> list[dict[str, Any]]:
    """Run the oracle over one item or all stored items."""
    with WorkbookStore(_ensure_parent(db_path)) as store:
        if item_id is not None:
            item = store.get_item(item_id)
            if item is None:
                raise KeyError(f"unknown item_id {item_id!r}")
            items = [item]
        elif verify_all:
            items = store.list_items()
        else:
            raise ValueError("verify needs item_id or verify_all=True")
    results: list[dict[str, Any]] = []
    for item in items:
        try:
            checks = verify_item(item)
            results.append({"id": item.id, "ok": True, "checks": list(checks),
                            "error": None})
        except VerificationError as exc:
            results.append({"id": item.id, "ok": False, "checks": [],
                            "error": str(exc)})
    return results
