"""Jinja2 rendering: items -> workbook.md + answers.md + resolutions.md + items.json.

The workbook deliberately carries *no* solution leakage and no lens/structure
labels — naming the lens would give away the cue-selection skill the exercise
trains.  Roles and oracle checks live only in the answer key / IR dump.
``resolutions.md`` is the solved companion: statement + full worked
resolution per item, for checking your attempt step by step.
"""

from __future__ import annotations

import json
from pathlib import Path

from jinja2 import Environment, FileSystemLoader

from .ir import Item

_TEMPLATE_DIR = Path(__file__).parent / "templates"


def _env() -> Environment:
    return Environment(
        loader=FileSystemLoader(_TEMPLATE_DIR),
        autoescape=False,
        keep_trailing_newline=True,
    )


def render_workbook(items: list[Item], title: str = "TheWorkbook") -> str:
    difficulty = items[0].difficulty if items else 2
    return _env().get_template("workbook.md.j2").render(
        title=title, items=items, difficulty=difficulty
    )


def render_answers(items: list[Item], title: str = "TheWorkbook") -> str:
    return _env().get_template("answers.md.j2").render(title=title, items=items)


def render_resolutions(items: list[Item], title: str = "TheWorkbook") -> str:
    return _env().get_template("resolutions.md.j2").render(title=title, items=items)


def write_outputs(items: list[Item], out_dir: str | Path,
                  title: str = "TheWorkbook") -> dict[str, Path]:
    """Write workbook.md, answers.md, resolutions.md and the canonical items.json."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = {
        "workbook": out / "workbook.md",
        "answers": out / "answers.md",
        "resolutions": out / "resolutions.md",
        "items": out / "items.json",
    }
    paths["workbook"].write_text(render_workbook(items, title), encoding="utf-8")
    paths["answers"].write_text(render_answers(items, title), encoding="utf-8")
    paths["resolutions"].write_text(render_resolutions(items, title), encoding="utf-8")
    paths["items"].write_text(
        json.dumps([it.to_dict() for it in items], indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return paths
