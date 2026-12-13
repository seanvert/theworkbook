"""Service-layer parity with the CLI, and MCP server behaviour including a
real stdio-client roundtrip and workspace guardrails."""

import asyncio
import json
import os
import sys
from collections import Counter
from pathlib import Path

import pytest

from mcp.server.mcpserver.exceptions import ToolError

from theworkbook import mcp_server, service
from theworkbook.cli import main
from theworkbook.ir import all_combos


def test_service_generate_matches_cli_output(tmp_path):
    service_out = tmp_path / "svc-out"
    service_result = service.generate_set(
        tmp_path / "svc.db", seed=123, count=3, difficulty=2,
        structure="trig_function", lens="graph", constraint="none",
        out_dir=service_out,
    )
    cli_db = str(tmp_path / "cli.db")
    cli_out = str(tmp_path / "cli-out")
    assert main(["--db", cli_db, "gen", "--seed", "123", "--count", "3",
                 "--difficulty", "2", "--structure", "trig_function",
                 "--lens", "graph", "--constraint", "none",
                 "--out-dir", cli_out]) == 0
    svc_payload = json.loads((service_out / "items.json").read_text(encoding="utf-8"))
    cli_payload = json.loads((tmp_path / "cli-out" / "items.json").read_text(encoding="utf-8"))
    assert svc_payload == cli_payload
    assert [i["id"] for i in service_result["items"]] == [e["id"] for e in cli_payload]


def test_service_fuvest_balanced_and_fused(tmp_path):
    result = service.generate_set(
        tmp_path / "wb.db", seed=2027, count=25, difficulty=2,
        fuvest=True, out_dir=tmp_path / "out")
    assert result["count"] == 25
    blocks = Counter()
    for entry in result["items"]:
        assert len(entry["concepts"]) >= 2
        stored = service.get_item(tmp_path / "wb.db", entry["id"])
        blocks[stored["tags"]["primary_block"]] += 1
    assert set(blocks.values()) == {5}
    assert set(blocks) == {0, 1, 2, 3, 4}


def test_service_mark_stats_replay_verify_flow(tmp_path):
    db = tmp_path / "wb.db"
    generated = service.generate_set(
        db, seed=7, count=2, structure="seq_series", lens="sum",
        constraint="none", out_dir=tmp_path / "out")
    first_id = generated["items"][0]["id"]
    marked = service.mark_attempt(db, first_id, "wrong", "execution", 42.0)
    assert marked["attempt_id"] >= 1
    stats = service.get_stats(db)
    assert stats["attempts"]["total"] == 1
    assert service.replay_item(db, first_id) is True
    results = service.verify_items(db, verify_all=True)
    assert results and all(r["ok"] for r in results)


@pytest.fixture()
def workspace(tmp_path, monkeypatch):
    monkeypatch.setenv("THEWORKBOOK_WORKSPACE", str(tmp_path))
    return tmp_path


def test_mcp_direct_calls_and_guardrails(workspace):
    cat = mcp_server.catalog()
    assert cat["total_combos"] == len(all_combos())
    assert "fused_templates" in cat

    result = mcp_server.generate_set(seed=42, count=2, fuvest=True, out_dir="out-mcp")
    assert result["count"] == 2
    assert all(len(entry["concepts"]) >= 2 for entry in result["items"])
    first_id = result["items"][0]["id"]

    marked = mcp_server.mark_attempt(
        item_id=first_id, status="hinted", seconds=30)
    assert marked["status"] == "hinted"
    assert mcp_server.stats()["attempts"]["total"] == 1
    assert mcp_server.replay_item(item_id=first_id)["identical"] is True
    assert mcp_server.verify_items(all_items=True)["failures"] == 0
    assert mcp_server.get_item(item_id=first_id)["id"] == first_id
    assert mcp_server.list_items(limit=5)["items"]

    with pytest.raises(ToolError):
        mcp_server.generate_set(seed=1, count=101)
    with pytest.raises(ToolError, match="escapes the workspace"):
        mcp_server.generate_set(seed=1, count=1, out_dir="../escape")
    with pytest.raises(ToolError, match="escapes the workspace"):
        mcp_server.stats(db_path=str(workspace.parent / "outside.db"))
    with pytest.raises(ToolError):
        mcp_server.generate_set(seed=1, count=1, structure="nope")
    with pytest.raises(ToolError):
        mcp_server.mark_attempt(item_id=first_id, status="solved", error_type="execution")


def _unwrap(result):
    payload = getattr(result, "structured_content", None)
    if payload is None:
        payload = getattr(result, "structuredContent", None)
    if payload is None:
        payload = json.loads(result.content[0].text)
    if isinstance(payload, dict) and set(payload) == {"result"}:
        payload = payload["result"]
    return payload


def test_mcp_stdio_client_roundtrip(tmp_path):
    src_dir = str(Path(__file__).resolve().parents[1] / "src")

    async def run():
        from mcp import ClientSession
        from mcp.client.stdio import StdioServerParameters, stdio_client

        env = {**os.environ,
               "THEWORKBOOK_WORKSPACE": str(tmp_path),
               "PYTHONPATH": src_dir + os.pathsep + os.environ.get("PYTHONPATH", "")}
        params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "theworkbook.mcp_server"],
            cwd=str(tmp_path), env=env,
        )
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                tools = await session.list_tools()
                names = {t.name for t in tools.tools}
                assert {"catalog", "generate_set", "build_history_set",
                        "mark_attempt", "stats", "replay_item",
                        "verify_items", "get_item", "list_items"} <= names

                catalog = _unwrap(await session.call_tool("catalog", {}))
                assert catalog["total_combos"] == len(all_combos())

                gen = _unwrap(await session.call_tool("generate_set", {
                    "seed": 42, "count": 2, "fuvest": True, "out_dir": "out-mcp"}))
                assert gen["count"] == 2
                assert all(len(e["concepts"]) >= 2 for e in gen["items"])
                first_id = gen["items"][0]["id"]

                marked = _unwrap(await session.call_tool("mark_attempt", {
                    "item_id": first_id, "status": "wrong",
                    "error_type": "cue_selection", "seconds": 60}))
                assert marked["status"] == "wrong"

                stats = _unwrap(await session.call_tool("stats", {}))
                assert stats["attempts"]["total"] == 1

                replay = _unwrap(await session.call_tool(
                    "replay_item", {"item_id": first_id}))
                assert replay["identical"] is True

                verify = _unwrap(await session.call_tool(
                    "verify_items", {"all_items": True}))
                assert verify["failures"] == 0

                escape = await session.call_tool("generate_set", {
                    "seed": 1, "count": 1, "out_dir": "../escape"})
                is_error = getattr(escape, "is_error",
                                   getattr(escape, "isError", False))
                assert is_error is True

    asyncio.run(run())
    assert (tmp_path / "out-mcp" / "resolutions.md").exists()
