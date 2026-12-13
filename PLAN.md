# PLAN — TheWorkbook build phases

Stack (locked): **Python + SymPy + NumPy + SQLite + Jinja2**. MVP subject:
Linear Algebra + Recurrences / Markov chains. See `SPEC.md`.

## Phase 0 — Spec freeze ✅
`SPEC.md` + this plan. Exit: MVP scope, IR, role vocabulary fixed.

## Phase 1 — Skeleton ✅ (this build)
`src/theworkbook/` layout, item IR (`ir.py`), SQLite store (`store.py`:
`items`, `attempts`), seeded RNG (all randomness derives from the item seed).

## Phase 2 — Oracle + generator families ✅ (this build)
Constraint-first samplers (clean `a,b` → stochastic `P`; clean λ₁,λ₂ +
eigenvectors → `A = V·diag(λ)·V⁻¹`), SymPy oracle (`oracle.py`) re-deriving
answers/invariants from parameters alone, NumPy numeric cross-check,
degenerate rejection. Exit: property tests + tamper tests pass.

## Phase 3 — Role-swap combinators ✅ (this build)
Lenses × constraints as policies over both structures; invalid triples raise
a clear `ValueError`. Exit: ≥4 role assignments per structure tested.

## Phase 3b — Pre-calculus slice ✅
Four more structures on the same engine (SPEC §6a): `rational_function`,
`exp_log_function`, `trig_function`, `seq_series` — ×4 lenses ×5 constraints
each, constraint-first samplers, oracle extended with redundant parameter
representations (expanded coefficients / stored eval, sum and target values)
so tampering is detectable. Exit: 348-combo sweep (all structures × lenses ×
constraints × difficulties 1–3) clean; `tests/test_precalc.py` green.

## Phase 3c — Calculus slice ✅
New structures `polynomial` (from derivative roots), `piecewise_function`,
`area_between_curves`, `ode_model`, plus `derivative`/`integral`/`limit_at_hole`
lenses on the existing rational/exp/trig structures (SPEC §6b). Exit:
all-combo sweep clean (210 combos); `tests/test_calculus.py` green.

## Phase 3d — Algebra-rules slice ✅
`exponents`, `radicals`, `logarithms` structures (SPEC §6c): product/quotient/
power rules generated backward from simplified forms, oracle cross-checks
per-base exponent sums, radical extraction, and log identities. Exit:
270-combo sweep clean; `tests/test_rules.py` green.

## Phase 3e — FUVEST-gap slice ✅
Eleven structures + trig/polynomial/exponent lenses closing the gaps in
`FUVEST_COVERAGE.md` (geometry, counting/probability/statistics, analytic
geometry, financial math, quantities, modular/quadratic/affine/composition).
Exit: 488-combo sweep clean; `tests/test_fuvest.py` green; coverage doc
updated with the post-slice status.

## Phase 3f — Service layer + MCP server ✅
`service.py` facade extracted from the CLI (behavior-identical, parity-tested);
`theworkbook-mcp` stdio server (MCP SDK v2 `MCPServer`) exposing catalog/
generate/build-history/mark/stats/list/get/replay/verify with workspace path
confinement and count caps. Verified with a real MCP stdio client roundtrip
in `tests/test_service_mcp.py`. GUI (local web over the same service) deferred.

## Phase 4 — Renderer ✅ (this build)
Jinja2 → `workbook.md` (questions; no answers, no lens labels) +
`answers.md` (collapsible hints → steps → answer + metadata) +
`resolutions.md` (statement + full worked resolution per item) + `items.json`.
Exit: render test shows zero solution leakage into the workbook.

## Phase 5 — History-driven selection ✅ (this build)
`mark` records attempts (solved/hinted/wrong + error type + seconds);
combo weights (unseen bonus, wrong/hinted boost, cue-selection extra,
solved decay); `build-set` weighted-samples combos and generates fresh
seeded items. Exit: fixture test shifts weights as predicted.

## Phase 6 — Human QA gate (next, manual)
Solve one workbook by hand; log arithmetic blow-ups as generator bugs; tune
parameter pools; add blocked-primer on-ramps (SPEC §2).

## Verification
```bash
.venv/bin/python -m pytest
PYTHONPATH=src .venv/bin/python -m theworkbook.cli gen --seed 42 --count 6 --out-dir out
PYTHONPATH=src .venv/bin/python -m theworkbook.cli stats
```

## Risks tracked
Fake variety (role-distribution audits) · ugly numbers (constraint-first
sampling + denominator caps) · felt-fluency illusion (delayed re-tests) ·
proof-topic scope creep (explicitly v2).
