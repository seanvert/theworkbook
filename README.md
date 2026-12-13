# TheWorkbook

**English** · [Português (BR)](README.pt.md)

Dynamic **concept-fusion** math workbook generator: exercises where two
concepts interact in a single problem, with roles (structure / lens /
constraint) deliberately swapped so no single reflex solves everything.
See [`SPEC.md`](SPEC.md) for the design and [`PLAN.md`](PLAN.md) for phases.

Slices so far: **Linear Algebra + Recurrences / Markov chains** (2×2 / 2-state),
**Pre-Calculus** (rational functions, exp/log, trig, sequences/series), and
**Calculus** (polynomials from derivative roots, piecewise junctions,
area-between-curves, a first-order ODE model, plus derivative/integral/limit
lenses on the precalc functions), **Algebra Rules** (exponent/radical/
logarithm laws: simplify, expand/condense, rationalize, evaluate, solve), and
the **FUVEST slice** (financial math, quantities/units/scientific notation,
modular/quadratic/affine/composition, analytic geometry, plane & solid
geometry, counting/probability/statistics — see `FUVEST_COVERAGE.md`), plus
**Fused problems** (`fused_problem`: two-concept items where part (b) depends
on part (a) — what `--fuvest` generates) —
516 valid (structure × lens × constraint) combos total, 26 structures.
Stack: Python + SymPy + NumPy + SQLite + Jinja2 + MCP SDK (stdio server).

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"   # or: .venv/bin/pip install sympy numpy jinja2 pytest
```

## Usage

```bash
# Generate a workbook from explicit seeds (reproducible forever)
PYTHONPATH=src .venv/bin/python -m theworkbook.cli gen \
  --seed 42 --count 6 --difficulty 2 --out-dir out

# One specific fusion (structure × lens × constraint)
PYTHONPATH=src .venv/bin/python -m theworkbook.cli gen --seed 7 \
  --structure recurrence_2d --lens geometric --constraint convergent --out-dir out

# Pre-calculus fusions work the same way
.venv/bin/theworkbook gen --seed 42 --count 6 --structure trig_function --out-dir out-precalc
.venv/bin/theworkbook gen --seed 5 --structure rational_function --lens partial_fractions --constraint has_hole
.venv/bin/theworkbook gen --seed 9 --structure seq_series --lens equation --constraint alternating

# Calculus fusions
.venv/bin/theworkbook gen --seed 42 --count 6 --structure polynomial --out-dir out-calculus
.venv/bin/theworkbook gen --seed 3 --structure piecewise_function --lens parameter_continuity --constraint corner_at_junction
.venv/bin/theworkbook gen --seed 4 --structure ode_model --lens long_term --constraint stable_equilibrium

# Algebra-rules fusions
.venv/bin/theworkbook gen --seed 42 --count 6 --structure logarithms --out-dir out-rules
.venv/bin/theworkbook gen --seed 5 --structure radicals --lens rationalize --constraint cube_roots
.venv/bin/theworkbook gen --seed 6 --structure exponents --lens missing_exponent --constraint fractional_exponents

# FUVEST-slice fusions
.venv/bin/theworkbook gen --seed 42 --count 6 --structure plane_geometry --out-dir out-fuvest
.venv/bin/theworkbook gen --seed 7 --structure counting_probability --lens conditional_probability --constraint without_replacement
.venv/bin/theworkbook gen --seed 8 --structure analytic_geometry --lens linear_system --constraint integer_coordinates

# A balanced FUVEST workbook: fused two-concept problems only,
# 5 per program block, in block order
.venv/bin/theworkbook gen --fuvest --seed 2027 --count 25 --out-dir out-fuvest-workbook
.venv/bin/theworkbook build-set --fuvest --seed 99 --count 10 --out-dir out-fuvest-history

# Same FUVEST workbook in Portuguese (pt) or Spanish (es);
# non-English currently covers fused_problem (--fuvest path) + quadratic items
.venv/bin/theworkbook gen --fuvest --lang pt --seed 2027 --count 25 --out-dir out-fuvest-pt
.venv/bin/theworkbook gen --fuvest --lang es --seed 2027 --count 5 --out-dir out-fuvest-es

# Quadratic equations fused with every other topic (one exercise per pairing)
.venv/bin/theworkbook gen --seed 42 --count 17 --structure quadratic_fusion --out-dir out-quadratic-fusion

# History-weighted set (weak pairings come back more often)
PYTHONPATH=src .venv/bin/python -m theworkbook.cli build-set \
  --seed 99 --count 8 --out-dir out

# Record an attempt, then check weights
PYTHONPATH=src .venv/bin/python -m theworkbook.cli mark \
  --item-id "markov_2state/eigen/stochastic/42117" --status wrong \
  --error-type cue_selection --seconds 180
PYTHONPATH=src .venv/bin/python -m theworkbook.cli stats

# Replay an item from its seed (byte-exact check) / verify all stored items
PYTHONPATH=src .venv/bin/python -m theworkbook.cli replay --item-id <id>
PYTHONPATH=src .venv/bin/python -m theworkbook.cli verify --all
```

Output in `--out-dir`: `workbook.md` (questions only), `answers.md`
(collapsible hints → steps → answer), `resolutions.md` (each statement
followed by its full worked resolution), `items.json` (canonical IR records).
Items are also stored in the SQLite db (`--db`, default `workbook.db`).

## MCP server (for agents: OpenCode, Claude Code, …)

The same operations are exposed as MCP tools over stdio (`theworkbook-mcp`),
sharing the `service.py` layer with the CLI. Configure your client with:

```json
{
  "mcpServers": {
    "theworkbook": {
      "command": "theworkbook-mcp",
      "env": { "THEWORKBOOK_WORKSPACE": "/path/to/your/workbook-project" }
    }
  }
}
```

Tools: `catalog`, `generate_set` (incl. `fuvest=true` for fused two-concept
problems), `build_history_set`, `mark_attempt`, `stats`, `list_items`,
`get_item`, `replay_item`, `verify_items`. All paths are confined to
`THEWORKBOOK_WORKSPACE` (default: the server's working directory), counts are
capped at 100 per call, and mutating tools (generation/marking) trigger your
client's usual approval prompts. Install with `pipx install theworkbook`
(or `pip install -e .` from a checkout) so `theworkbook-mcp` is on PATH.

## Tests

```bash
.venv/bin/python -m pytest
```

## Layout

```
src/theworkbook/
  ir.py          item IR (dataclass, roles, validation)
  generators.py  constrained samplers + role-swap builders (structure × lens × constraint)
  oracle.py      independent symbolic verification + NumPy cross-check
  store.py       SQLite items/attempts + combo weights
  selection.py   history-weighted set builder
  render.py      Jinja2 workbook/answers rendering
  service.py     shared application layer (CLI + MCP + future GUI)
  mcp_server.py  MCP stdio server (`theworkbook-mcp`): catalog/generate/mark/stats/replay/verify
  cli.py         gen / build-set / mark / stats / replay / verify (thin wrapper over service)
  templates/     workbook.md.j2, answers.md.j2, resolutions.md.j2
tests/           property tests (replay, invariants, tamper rejection, weighting, rendering)
```
