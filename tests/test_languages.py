"""Language support: PT/ES generation for fused problems, plumbing through
service/CLI/MCP, and loud rejection where translation does not (yet) exist."""

import json

import pytest

from mcp.server.mcpserver.exceptions import ToolError

from theworkbook import mcp_server, service
from theworkbook.cli import main
from theworkbook.generators import generate_item
from theworkbook.ir import STRUCTURE_LENSES
from theworkbook.oracle import verify_item


@pytest.mark.parametrize("lang", ["pt", "es"])
@pytest.mark.parametrize("lens", sorted(STRUCTURE_LENSES["fused_problem"]))
def test_fused_problems_generate_in_pt_and_es(lens, lang):
    item = generate_item(2027, "fused_problem", lens, "none",
                         difficulty=2, lang=lang)
    assert item.tags["lang"] == lang
    assert len(item.tags["concepts"]) >= 2
    assert "(a)" in item.statement and "(b)" in item.statement
    verify_item(item)


@pytest.mark.parametrize("lang", ["pt", "es"])
@pytest.mark.parametrize("lens", sorted(STRUCTURE_LENSES["quadratic"]))
def test_quadratic_items_generate_in_pt_and_es(lens, lang):
    item = generate_item(777, "quadratic", lens, "two_distinct_roots",
                         difficulty=2, lang=lang)
    assert item.tags["lang"] == lang
    verify_item(item)


def test_quadratic_portuguese_constraint_note_localized():
    item = generate_item(999, "quadratic", "roots", "two_distinct_roots", lang="pt")
    assert "Duas raízes reais distintas" in item.statement
    assert "Two distinct real roots" not in item.statement
    assert "Resolva" in item.statement
    item_es = generate_item(999, "quadratic", "roots", "two_distinct_roots", lang="es")
    assert "Dos raíces reales distintas" in item_es.statement
    assert "Resuelva" in item_es.statement


def test_cli_quadratic_portuguese(tmp_path):
    db = str(tmp_path / "q.db")
    out = tmp_path / "out-q"
    assert main(["--db", db, "gen", "--lang", "pt", "--seed", "42", "--count", "4",
                 "--structure", "quadratic", "--lens", "roots",
                 "--out-dir", str(out)]) == 0
    payload = json.loads((out / "items.json").read_text(encoding="utf-8"))
    assert len(payload) == 4
    assert all(entry["tags"]["lang"] == "pt" for entry in payload)
    assert all("Resolva" in entry["statement"] for entry in payload)


def test_portuguese_and_spanish_text_actually_differ():
    pt = generate_item(999, "fused_problem", "finance_sequences", "none", lang="pt")
    es = generate_item(999, "fused_problem", "finance_sequences", "none", lang="es")
    en = generate_item(999, "fused_problem", "finance_sequences", "none", lang="en")
    assert "depósito" in pt.statement and "Mostre" in pt.statement
    assert "depósito" in es.statement and "Muestre" in es.statement
    assert "Find the value" not in pt.statement
    assert "Find the value" not in es.statement
    assert "Find the value" in en.statement
    # same underlying mathematics, different language
    assert pt.parameters == en.parameters
    assert "lang" not in en.tags


def test_unsupported_lang_for_other_structures_rejected():
    with pytest.raises(ValueError, match="only for fused_problem"):
        generate_item(1, "trig_function", "graph", "none", lang="pt")
    with pytest.raises(ValueError, match="must be one of"):
        generate_item(1, "fused_problem", "finance_sequences", "none", lang="fr")


def test_service_replay_preserves_language(tmp_path):
    db = tmp_path / "wb.db"
    result = service.generate_set(
        db, seed=42, count=2, fuvest=True, lang="pt",
        out_dir=tmp_path / "out")
    assert result["count"] == 2
    first_id = result["items"][0]["id"]
    assert service.replay_item(db, first_id) is True
    stored = service.get_item(db, first_id)
    assert stored["tags"]["lang"] == "pt"


def test_cli_fuvest_lang_pt(tmp_path):
    db = str(tmp_path / "cli.db")
    out = tmp_path / "out-pt"
    assert main(["--db", db, "gen", "--fuvest", "--lang", "pt",
                 "--seed", "2027", "--count", "5",
                 "--out-dir", str(out)]) == 0
    payload = json.loads((out / "items.json").read_text(encoding="utf-8"))
    assert len(payload) == 5
    assert all(entry["tags"]["lang"] == "pt" for entry in payload)
    assert all(len(entry["tags"]["concepts"]) >= 2 for entry in payload)
    assert any("depósito" in e["statement"] or "capital" in e["statement"]
               for e in payload)


def test_cli_lang_rejected_for_non_fused(tmp_path):
    assert main(["--db", str(tmp_path / "x.db"), "gen", "--seed", "1",
                 "--count", "1", "--lang", "pt", "--structure", "trig_function",
                 "--out-dir", str(tmp_path / "o")]) == 2


def test_mcp_lang_param_and_guardrail(tmp_path, monkeypatch):
    monkeypatch.setenv("THEWORKBOOK_WORKSPACE", str(tmp_path))
    result = mcp_server.generate_set(
        seed=5, count=1, fuvest=True, lang="es", out_dir="out-es")
    assert result["count"] == 1
    stored = mcp_server.get_item(item_id=result["items"][0]["id"])
    assert stored["tags"]["lang"] == "es"
    assert "Resuelva" in stored["statement"] or "Halle" in stored["statement"] \
        or "Simplifique" in stored["statement"] or "Usando" in stored["statement"] \
        or "Una" in stored["statement"]
    with pytest.raises(ToolError):
        mcp_server.generate_set(seed=1, count=1, lang="fr")
    with pytest.raises(ToolError):
        mcp_server.generate_set(seed=1, count=1, lang="pt", structure="trig_function")
