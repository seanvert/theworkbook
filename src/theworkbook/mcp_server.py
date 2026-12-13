"""MCP stdio server for TheWorkbook (`theworkbook-mcp`).

Exposes the service layer (``service.py``) as Model Context Protocol tools
so MCP clients (OpenCode, Claude Code, ...) can generate workbooks, mark
attempts, and inspect history conversationally.  Runs locally over stdio:
no hosting, no auth.  All file paths are confined to the workspace root
(``$THEWORKBOOK_WORKSPACE`` or the server's current directory) — a tool call
cannot read or write outside it.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from . import service
from .ir import (
    ALL_CONSTRAINTS,
    ALL_LENSES,
    ATTEMPT_STATUSES,
    ERROR_TYPES,
    STRUCTURE_LENSES,
)

MAX_COUNT = 100
MAX_LIST_LIMIT = 200

server = MCPServer(
    "theworkbook",
    instructions=(
        "Generate and manage concept-fusion math workbooks. Use catalog() to "
        "see structures/lenses/constraints, generate_set() for seeded sets "
        "(fuvest=True for fused two-concept FUVEST problems), "
        "build_history_set() for history-weighted sets, and mark_attempt() "
        "to record solved/hinted/wrong attempts."
    ),
)


@contextmanager
def _tool_errors() -> Iterator[None]:
    """Expected validation/lookup failures become clean tool errors."""
    try:
        yield
    except (ValueError, KeyError) as exc:
        raise ToolError(str(exc)) from exc


def _workspace() -> Path:
    return Path(os.environ.get("THEWORKBOOK_WORKSPACE") or Path.cwd()).expanduser().resolve()


def _confined(path_value: str | None, default_rel: str) -> Path:
    workspace = _workspace()
    candidate = Path(path_value).expanduser() if path_value else workspace / default_rel
    if not candidate.is_absolute():
        candidate = workspace / candidate
    resolved = candidate.resolve()
    if resolved != workspace and workspace not in resolved.parents:
        raise ValueError(
            f"path {path_value!r} escapes the workspace {workspace}; "
            "set THEWORKBOOK_WORKSPACE to the intended root"
        )
    return resolved


def _db_path(db_path: str | None) -> Path:
    path = _confined(db_path, "workbook.db")
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _out_dir(out_dir: str | None) -> Path:
    return _confined(out_dir, "out")


def _validate_count(count: int) -> None:
    if not 1 <= int(count) <= MAX_COUNT:
        raise ValueError(f"count must be between 1 and {MAX_COUNT}, got {count!r}")


def _validate_generation(structure, lens, constraint, difficulty, lang: str = "en") -> None:
    if lang not in ("en", "pt", "es"):
        raise ValueError(f"lang must be en, pt or es, got {lang!r}")
    if difficulty not in (1, 2, 3):
        raise ValueError(f"difficulty must be 1, 2 or 3, got {difficulty!r}")
    if structure is not None and structure not in STRUCTURE_LENSES:
        raise ValueError(
            f"unknown structure {structure!r}; valid: {sorted(STRUCTURE_LENSES)}")
    if lens is not None and lens not in ALL_LENSES:
        raise ValueError(f"unknown lens {lens!r}; call catalog() for valid lenses")
    if constraint is not None and constraint not in ALL_CONSTRAINTS:
        raise ValueError(
            f"unknown constraint {constraint!r}; call catalog() for valid constraints")


@server.tool()
def catalog() -> dict[str, Any]:
    """List all structures, lenses, constraints and combo counts (incl. FUVEST/fused)."""
    with _tool_errors():
        return service.catalog()


@server.tool()
def generate_set(
    seed: int,
    count: int = 6,
    difficulty: int = 2,
    structure: str | None = None,
    lens: str | None = None,
    constraint: str | None = None,
    fuvest: bool = False,
    lang: str = "en",
    out_dir: str | None = None,
    db_path: str | None = None,
) -> dict[str, Any]:
    """Generate a seeded workbook set (fuvest=True: fused two-concept problems only).

    Items are stored in the workbook DB and rendered to out_dir
    (workbook.md/answers.md/resolutions.md/items.json) inside the workspace.
    """
    with _tool_errors():
        _validate_count(count)
        _validate_generation(structure, lens, constraint, difficulty, lang)
        return service.generate_set(
            _db_path(db_path), seed, count, difficulty,
            structure=structure, lens=lens, constraint=constraint,
            fuvest=fuvest, out_dir=_out_dir(out_dir), lang=lang,
        )


@server.tool()
def build_history_set(
    seed: int,
    count: int = 6,
    difficulty: int = 2,
    structure: str | None = None,
    fuvest: bool = False,
    lang: str = "en",
    out_dir: str | None = None,
    db_path: str | None = None,
) -> dict[str, Any]:
    """Generate a history-weighted set (weakest concept pairings first)."""
    with _tool_errors():
        _validate_count(count)
        _validate_generation(structure, None, None, difficulty, lang)
        return service.build_history_set(
            _db_path(db_path), seed, count, difficulty,
            structure=structure, fuvest=fuvest, out_dir=_out_dir(out_dir), lang=lang,
        )


@server.tool()
def mark_attempt(
    item_id: str,
    status: str,
    error_type: str | None = None,
    seconds: float | None = None,
    db_path: str | None = None,
) -> dict[str, Any]:
    """Record an attempt: status solved/hinted/wrong, optional error type."""
    with _tool_errors():
        if status not in ATTEMPT_STATUSES:
            raise ValueError(f"status must be one of {ATTEMPT_STATUSES}, got {status!r}")
        if error_type is not None and error_type not in ERROR_TYPES:
            raise ValueError(f"error_type must be one of {ERROR_TYPES}, got {error_type!r}")
        return service.mark_attempt(_db_path(db_path), item_id, status, error_type, seconds)


@server.tool()
def stats(db_path: str | None = None) -> dict[str, Any]:
    """Item/attempt counts and per-combo history weights from the workbook DB."""
    with _tool_errors():
        return service.get_stats(_db_path(db_path))


@server.tool()
def list_items(db_path: str | None = None, limit: int = 20) -> dict[str, Any]:
    """List stored items (id + statement + answer), most recent last by insertion."""
    with _tool_errors():
        if not 1 <= int(limit) <= MAX_LIST_LIMIT:
            raise ValueError(f"limit must be between 1 and {MAX_LIST_LIMIT}, got {limit!r}")
        return {"items": service.list_items(_db_path(db_path), int(limit))}


@server.tool()
def get_item(item_id: str, db_path: str | None = None) -> dict[str, Any]:
    """Fetch one stored item by id (full record incl. statement, steps, answer)."""
    with _tool_errors():
        return service.get_item(_db_path(db_path), item_id)


@server.tool()
def replay_item(item_id: str, db_path: str | None = None) -> dict[str, Any]:
    """Regenerate an item from its seed/spec and report whether it matches exactly."""
    with _tool_errors():
        return {"id": item_id,
                "identical": service.replay_item(_db_path(db_path), item_id)}


@server.tool()
def verify_items(
    item_id: str | None = None,
    all_items: bool = False,
    db_path: str | None = None,
) -> dict[str, Any]:
    """Run the symbolic oracle over one item or all stored items."""
    with _tool_errors():
        if item_id is None and not all_items:
            raise ValueError("verify needs item_id or all_items=True")
        results = service.verify_items(_db_path(db_path), item_id, all_items)
        return {"results": results,
                "failures": sum(1 for r in results if not r["ok"])}


def main() -> None:
    server.run()


if __name__ == "__main__":
    main()
