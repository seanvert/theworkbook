"""Renderer leakage checks + end-to-end CLI flow."""

import json
from collections import Counter

from theworkbook.cli import main
from theworkbook.generators import generate_item
from theworkbook.ir import (
    FUVEST_BLOCKS,
    STRUCTURE_CONSTRAINTS,
    STRUCTURE_LENSES,
    all_combos,
    fuvest_combos,
)
from theworkbook.render import (
    render_answers,
    render_resolutions,
    render_workbook,
    write_outputs,
)
from theworkbook.store import WorkbookStore


def test_workbook_has_no_solution_leakage():
    items = [
        generate_item(61, "markov_2state", "eigen", "stochastic"),
        generate_item(62, "recurrence_2d", "closed_form", "convergent"),
    ]
    workbook = render_workbook(items)
    answers = render_answers(items)
    for item in items:
        assert item.answer not in workbook
        assert item.id not in workbook
        for step in item.solution_steps:
            assert step not in workbook
        # the answer key carries the full solution and role metadata
        assert item.answer in answers
        assert item.lens_concept in answers
        assert "<details>" in answers


def test_resolutions_pair_each_statement_with_its_solution():
    items = [
        generate_item(71, "trig_function", "graph", "none"),
        generate_item(72, "seq_series", "sum", "increasing"),
    ]
    resolutions = render_resolutions(items)
    workbook = render_workbook(items)
    for item in items:
        # resolutions: statement and worked solution together
        assert item.statement in resolutions
        assert item.answer in resolutions
        for step in item.solution_steps:
            assert step in resolutions
        # ...while the plain workbook stays solution-free
        assert item.answer not in workbook
    assert resolutions.count("### Resolution") == len(items)


def test_write_outputs_creates_all_artifacts(tmp_path):
    items = [generate_item(63, "recurrence_2d", "geometric", "none")]
    paths = write_outputs(items, tmp_path / "out")
    assert set(paths) == {"workbook", "answers", "resolutions", "items"}
    assert all(p.exists() for p in paths.values())
    assert items[0].statement in paths["resolutions"].read_text(encoding="utf-8")
    payload = json.loads(paths["items"].read_text(encoding="utf-8"))
    assert [p["id"] for p in payload] == [items[0].id]


def test_cli_end_to_end_flow(tmp_path, capsys):
    db = str(tmp_path / "wb.db")
    out = str(tmp_path / "out")

    assert main(["--db", db, "gen", "--seed", "42", "--count", "3",
                 "--out-dir", out]) == 0
    capsys.readouterr()
    with WorkbookStore(db) as store:
        items = store.list_items()
    assert len(items) == 3

    # --db is also accepted after the subcommand
    assert main(["stats", "--db", db]) == 0
    stats = json.loads(capsys.readouterr().out)
    assert stats["items"] == 3

    first_id = items[0].id
    assert main(["mark", "--db", db, "--item-id", first_id, "--status", "wrong",
                 "--error-type", "cue_selection", "--seconds", "120"]) == 0
    capsys.readouterr()

    assert main(["--db", db, "stats"]) == 0
    stats = json.loads(capsys.readouterr().out)
    assert stats["attempts"]["total"] == 1
    assert stats["attempts"]["by_error_type"] == {"cue_selection": 1}

    assert main(["--db", db, "replay", "--item-id", first_id]) == 0
    assert main(["--db", db, "verify", "--all"]) == 0
    capsys.readouterr()


def test_cli_specific_fusion_and_invalid_combo(tmp_path):
    db = str(tmp_path / "wb2.db")
    out = str(tmp_path / "out2")
    assert main(["--db", db, "gen", "--seed", "7", "--count", "2",
                 "--structure", "recurrence_2d", "--lens", "geometric",
                 "--constraint", "convergent", "--out-dir", out]) == 0
    with WorkbookStore(db) as store:
        for item in store.list_items():
            assert (item.structure_concept, item.lens_concept, item.constraint_concept) \
                == ("recurrence_2d", "geometric", "convergent")

    # an invalid structure/lens pairing is a CLI error (exit 2), not a drill
    assert main(["--db", db, "gen", "--seed", "7",
                 "--structure", "recurrence_2d", "--lens", "recurrence",
                 "--out-dir", out]) == 2


def test_cli_gen_without_filters_varies_roles(tmp_path):
    db = str(tmp_path / "wb4.db")
    out = str(tmp_path / "out4")
    assert main(["--db", db, "gen", "--seed", "42", "--count", "8",
                 "--out-dir", out]) == 0
    with WorkbookStore(db) as store:
        items = store.list_items()
    combos = {(i.structure_concept, i.lens_concept, i.constraint_concept) for i in items}
    assert len(combos) == 8  # deck draw: no repeated pairing in the first cycle
    assert len({i.lens_concept for i in items}) >= 3


def test_fuvest_preset_is_valid_subset():
    combos = fuvest_combos()
    assert len(combos) == 361
    assert set(combos) <= set(all_combos())
    for structure, lens, constraint in combos:
        assert lens in STRUCTURE_LENSES[structure]
        assert constraint in STRUCTURE_CONSTRAINTS[structure]


def test_cli_fuvest_gen_balanced_blocks(tmp_path, capsys):
    db = str(tmp_path / "fuvest.db")
    out = tmp_path / "out-fuvest"
    assert main(["--db", db, "gen", "--fuvest", "--seed", "2027", "--count", "25",
                 "--out-dir", str(out)]) == 0
    assert "resolutions:" in capsys.readouterr().out
    payload = json.loads((out / "items.json").read_text(encoding="utf-8"))
    assert len(payload) == 25
    counts = Counter()
    for entry in payload:
        # every FUVEST-preset item is a fused problem (>= 2 concepts)
        assert entry["structure_concept"] == "fused_problem"
        assert len(entry["tags"]["concepts"]) >= 2
        counts[entry["tags"]["primary_block"]] += 1
    assert set(counts.values()) == {5}  # exactly 5 per program block
    assert set(counts) == {0, 1, 2, 3, 4}
    assert (out / "resolutions.md").exists()


def test_cli_fuvest_build_set_stays_in_program(tmp_path):
    db = str(tmp_path / "fuvest2.db")
    out = tmp_path / "out-fuvest2"
    assert main(["--db", db, "build-set", "--fuvest", "--seed", "99", "--count", "5",
                 "--out-dir", str(out)]) == 0
    payload = json.loads((out / "items.json").read_text(encoding="utf-8"))
    for entry in payload:
        assert entry["structure_concept"] == "fused_problem"
        assert entry["constraint_concept"] == "none"
        assert len(entry["tags"]["concepts"]) >= 2


def test_cli_build_set(tmp_path, capsys):
    db = str(tmp_path / "wb3.db")
    out = str(tmp_path / "out3")
    assert main(["--db", db, "build-set", "--seed", "99", "--count", "4",
                 "--out-dir", out]) == 0
    payload = json.loads((tmp_path / "out3" / "items.json").read_text(encoding="utf-8"))
    assert len(payload) == 4
    capsys.readouterr()
