# SPEC — TheWorkbook: Dynamic Concept-Fusion Math Workbook

## 1. Vision

A workbook generator that doesn't just randomize numbers inside isolated drill
templates. It generates exercises where **two concepts interact inside a single
problem**, varies *which concept plays which role*, verifies every item
symbolically, and remembers what you've seen/missed so future sets adapt.

Core test for every generated item: *could a solver guess the method from the
chapter heading alone?* If yes, it's a drill, not fusion.

## 2. Why mixing works (and when it doesn't)

- **Cue discrimination** — interleaved practice (A, B, C, A, C, B) forces you
  to diagnose *which* structure a problem has, instead of autopilot on blocked
  sets (A, A, A…).
- **Retrieval strength** — pulling a method back after a gap is a "desirable
  difficulty": slower-feeling now, better retained later.
- **Shared structure** — real insight is often an isomorphism between areas
  (eigenvalues linking linear algebra ↔ differential equations; matrices ↔
  recurrences/Markov dynamics).
- **Transfer** — novel problems don't announce their chapter. Mixed sets train
  recognition across surface forms.

Guardrails:

| Trap | Mitigation |
|---|---|
| Zero baseline fluency (mixing before you can execute one technique reliably) | On-ramp: short blocked primer per generator family before fusion sets unlock |
| False connections (surface resemblance ≠ shared structure) | Only fuse pairs with a real mapping: shared invariant, operator form, or constraint |
| Judging by how smooth the session feels | Track delayed retention (re-attempts after days), not in-session fluency |

## 3. The core mechanism: roles, not topics

Every fusion item assigns each concept a **role** inside the problem:

- **Structure** — the core object/process sought (e.g. a 2-state recurrence
  `xₙ₊₁ = a·xₙ + b·yₙ`).
- **Lens** — the viewpoint used to compute/interpret (e.g. read that recurrence
  as a matrix power `Aⁿv₀`, diagonalize, use eigenvalues).
- **Constraint** — a side rule restricting valid answers (e.g. non-negativity,
  probabilities sum to 1, integer parameters, convergence).

**The trap — fake variety:** 50 items with fresh numbers, but matrix always =
structure, formula always = lens, question always "find det(A)". Looks varied,
trains one reflex.

**True fusion — swap the roles:**

1. *Matrix = structure, geometry = lens:* given a 2×2 matrix, describe what it
   does to the unit square (stretch/shear/reflect) and find directions left
   unchanged.
2. *Dynamics = structure, eigenanalysis = lens:* given a two-compartment
   exchange rule, write it as a matrix step and predict long-term behaviour
   via eigenvalues — no 20-step simulation.
3. *Add a cross-domain constraint:* same recurrence, now require outputs stay
   non-negative (or sum to 1, or a parameter makes the steady state exist) —
   you must coordinate object + side condition, not just run one procedure.

Design rule: **vary which concept supplies the structure, which supplies the
constraint/lens.**

## 4. Architecture (4 layers)

```
[Fusion spec: concept pair + roles]
        │
        ▼
[Constrained sampler] ──► rejects degenerate cases (singular, div-by-zero, trivial)
        │
        ▼
[SymPy/numeric oracle] ──► ground truth, invariants, spot-checks
        │
        ▼
[Item record + seed + tags] ──► SQLite history (attempts, error types)
        │
        ▼
[Renderer] ──► Markdown workbook + answer key (LaTeX-ready)
```

1. **Parameterized generators + symbolic verification** — constraint-first
   sampling (pick clean eigenvalues / stochastic matrices, solve backward),
   oracle re-derivation, degenerate rejection.
2. **Fusion layer** — typed item IR so lens/constraint are pluggable policies,
   not hardcoded inside each generator.
3. **Dynamic state** — SQLite history, seeded reproducibility, error-driven
   resampling toward weak pairings.
4. **Rendering** — item JSON → Jinja2 → `workbook.md` (questions only) +
   `answers.md` (collapsible key) + `resolutions.md` (statement + full
   worked resolution per item).

## 5. Engines

| Layer | Choice | Role |
|---|---|---|
| Symbolic oracle | **SymPy** | Exact answers, invariants, `latex()` output |
| Numeric cross-check | NumPy | Float iterates/eigenvalues vs symbolic |
| History | **SQLite** | Seeds, tags, attempts, error types |
| Templates | **Jinja2** | Markdown + LaTeX output |
| Out (MVP) | SageMath, Lean 4, web UI, Anki, Z3 | Overkill / v2 |

## 6. MVP scope: Linear Algebra + Recurrences / Markov

Small instances (2×2 / 2-state) where arithmetic stays cheap and the coupling
is the difficulty.

| Structure | Lenses |
|---|---|
| `markov_2state` — row-stochastic `P=[[1-a,a],[b,1-b]]` | `linear_system` (stationary distribution), `eigen` (eigenvalues + long-term), `closed_form` (distribution after n steps), `recurrence` (expected hitting time) |
| `recurrence_2d` — `xₙ₊₁ = A xₙ`, A built backward from clean eigenvalues/eigenvectors | `eigen`, `closed_form`, `geometric` (unit square, area scale, invariant directions), `linear_system` (fixed points) |

Constraints (pluggable, oracle-validated): `stochastic`, `non_negative`,
`invertible`, `convergent`, `none`.

### 6a. Pre-calculus slice (same engine, four more structures)

Built the same constraint-first way — rational functions from factored roots,
exponentials from clean bases/shifts, sinusoids from amplitude/frequency/phase,
sequences from (a₁, d) or (a₁, r) — so every answer stays exact:

| Structure | Lenses |
|---|---|
| `rational_function` — `c·Π(x−rᵢ)/Π(x−sⱼ)` in factored form | `graph` (domain/holes/poles/intercepts/end behaviour), `sign_chart`, `partial_fractions` (cover-up, incl. cancellation + polynomial part), `evaluation` (undefined-at-hole traps) |
| `exp_log_function` — `a·b^(x−h)+d`, b>0, b≠1 | `graph` (range/asymptote/intercepts/monotonicity), `equation` (isolate + log), `inverse`, `growth` (factor per unit, doubling/halving time) |
| `trig_function` — `A·trig(Bx+φπ)+D` | `graph` (amplitude/period/midline/phase), `evaluation` (special angles), `equation` (all solutions on [0,2π)), `modeling` (max/min/period/phase → equation) |
| `seq_series` — arithmetic/geometric, indices from n=1 | `identify` (pattern from first terms), `closed_form`, `sum`, `equation` (find n, incl. alternating via magnitudes) |

Constraints: `has_hole`, `has_vertical_asymptote`, `horizontal_asymptote`,
`multiple_root`, `growing`, `decaying`, `vertical_shift`, `has_x_intercept`,
`has_phase_shift`, `integer_frequency`, `amplitude_gt_1`, `touches_x_axis`,
`increasing`, `decreasing`, `alternating`, `fractional_terms`, `none`.
Precalc parameters carry redundant representations (expanded polynomial
coefficients, stored eval/sum/target values) so the oracle catches tampering
with a defining parameter, not just internal inconsistencies.

### 6b. Calculus slice (new structures + calculus lenses on old ones)

New structures, again constraint-first (polynomials built from their
derivative's roots, area regions from a factored difference, ODEs from a
chosen equilibrium):

| Structure | Lenses |
|---|---|
| `polynomial` — `f′ = C·Π(x−rᵢ)`, `f = ∫f′ + K` | `critical_points` (sign-chart classification), `tangent_line` (+ normal), `optimization` (Closed Interval Method), `integral` (FTC) |
| `piecewise_function` — polynomial pieces with junction value at `x=c` | `limits`, `continuity` (classify removable/jump), `derivative_at_junction`, `parameter_continuity` (find k) |
| `area_between_curves` — `f−g = L·Π(x−rᵢ)` | `area`, `average_difference`, `intersections`, `setup_integral` |
| `ode_model` — `y′ = ky + m`, equilibrium `−m/k` | `solve` (equilibrium shift), `slope_at_point`, `long_term` (stability), `doubling_time` |

Plus calculus lenses on the precalc functions (same objects, new role):
`rational_function` gains `limit_at_hole` and `derivative`;
`exp_log_function` gains `derivative` and `integral`;
`trig_function` gains `derivative` and `integral` (one-period integral).

Constraints: `multiple_critical_root`, `has_local_max/min`,
`continuous`, `differentiable_at_junction`, `corner_at_junction`,
`two/three_intersections`, `constant_lower`, `stable/unstable_equilibrium`,
`constant_solution` (+ all previous).

Series/ODE beyond first-order linear models, multivariable calculus,
Number Theory/Discrete, Optimization, and proof-heavy topics remain v2:
symbolic engines can generate examples there but can't grade proofs.

### 6c. Algebra-rules slice (exponent / radical / logarithm laws)

Drill-the-rules structures, generated backward from the simplified form so
every simplification is exact:

| Structure | Lenses |
|---|---|
| `exponents` — products of power factors (variable + numeric bases, rational exponents, nesting) | `simplify` (positive-exponent form), `evaluate` (perfect-power bases), `missing_exponent` (solve for k), `equivalent` (multiple choice) |
| `radicals` — `c·ⁿ√R` terms (n = 2, 3) | `simplify` (extract perfect powers, combine like radicals), `product`, `quotient`, `rationalize` (denominator) |
| `logarithms` — `Σ coeff·log_B(arg)` | `expand` (numeric prime factors or variables), `condense` (common-coefficient extraction), `evaluate` (condense to a power of the base), `equation` (exponentiate both sides) |

Constraints: `negative_exponents`, `fractional_exponents`, `nested_powers`,
`numeric_bases`, `cube_roots`, `perfect_power_inside`,
`single_radical_result`, `fractional_coefficient`, `quotient_present`,
`power_coefficients`, `fractional_result_argument`, `base_not_ten`.

### 6d. FUVEST-gap slice (high-school program prerequisites)

Eleven more structures closing the gaps audited in `FUVEST_COVERAGE.md`
(official Vestibular 2027 program): `financial_math` (simple/compound
interest: amount/rate/time/compare), `quantities` (scientific notation, unit
conversion, rounding/significant figures/measurement error, binary bases),
`modular_function`, `quadratic` (vertex form), `affine_function`,
`function_composition`, `analytic_geometry` (lines, circles, distances,
intersections, 2×2/3×3 linear systems incl. singular cases), `plane_geometry`
(triangle metrics incl. sine/cosine laws, similarity, circle metrics,
transformations, tiling angle-fit), `solid_geometry` (volume/surface area,
similar solids, inscribed solids, orthogonal-view silhouette areas),
`counting_probability` (counting, finite sample-space probability,
conditional probability — all by explicit enumeration), and `statistics`
(measures, quartiles by stated linear-interpolation percentile convention,
frequency tables, sampling-method identification). Plus lenses: trig
`tangent_graph`/`identity`, polynomial `division` (synthetic), exponents
`expansion` (binomial). Tilings, orthogonal views and sampling are
approximated in computable form (angle-fit checks, silhouette areas,
scenario classification) — see `FUVEST_COVERAGE.md` for the residual gaps.
The `gen --fuvest` / `build-set --fuvest` CLI preset generates
**fused** problems only (`fused_problem` structure, 10 two-or-three-concept
templates): every item has parts (a)/(b) where (b) depends on (a)'s result,
with `tags.concepts`/`blocks` recording the fusion. `gen` distributes the
count as evenly as possible across the five program blocks (by each
template's primary block), in block order. The in-program single-concept
combos remain available via `ir.FUVEST_BLOCKS` (361 combos) for targeted
drills, but are no longer what `--fuvest` produces.

### 6e. Quadratic fusion (quadratic equations × every other topic)

`quadratic_fusion` pairs the quadratic-equation concept with each topic
added across slices (17 templates): generic substitution `u(x)` templates
(trig, exponentials, logarithms, radicals, fractional exponents, modular,
rational, affine composition — solve the quadratic in `u`, then invert `u`),
and bespoke dependences (quadratic sequences, revenue/cost break-even +
vertex profit, parabola–line intersections + area between curves, right
triangle legs, box volume/surface, handshake counting + probability,
unknown-datum variance, piecewise case analysis, logistic-recurrence fixed
points + stability). Every item is two-part with (b) depending on (a),
tagged with `concepts`/`blocks`, and oracle-checked on both halves.

## 7. Item IR

```json
{
  "id": "markov_2state/eigen/stochastic/42117",
  "generator_version": 1,
  "seed": 42117,
  "structure_concept": "markov_2state",
  "lens_concept": "eigen",
  "constraint_concept": "stochastic",
  "parameters": {"a": "1/5", "b": "3/5", "n_steps": 8},
  "statement": "…", "hints": ["…"], "solution_steps": ["…"],
  "answer": "…", "checks": ["…"],
  "tags": {"difficulty": 2, "bridge_type": "representation"}
}
```

Parameters are exact rational strings (`"1/5"`), never floats — verification is
symbolic and replay is byte-exact.

## 8. Success criteria (MVP)

- Same seed + version + fusion spec → identical item, every run.
- Zero degenerate items shipped; tampered items fail oracle verification.
- Role distribution varies across a set (no machine-gun same-reflex sets).
- Hand-solvable arithmetic: denominators bounded by construction.
- History demonstrably shifts selection toward weak pairings (fixture test).

## 8a. Interfaces: CLI + MCP over a shared service layer

`service.py` holds every operation once (generate, history-weighted build,
mark, stats, replay, verify, catalog, get/list items). The CLI (`cli.py`)
is a thin argparse wrapper; the MCP stdio server (`mcp_server.py`, console
script `theworkbook-mcp`) exposes the same functions as tools for agent
clients. MCP calls are guardrailed: counts capped (≤100/call), enums
validated, and all db/output paths confined to `THEWORKBOOK_WORKSPACE`
(default: server cwd). A future GUI should call the service layer (locally),
not shell out to the CLI.

Generation accepts `lang` (`en` default, `pt`, `es`) through
`generate_item`/service/CLI `--lang`/MCP tools; the chosen language is
recorded in item tags (only when non-English, preserving replay of older
stored items) and replay re-applies it. Non-English currently covers the
`fused_problem` templates (the `--fuvest` path, fully translated
statements/hints/steps/answers incl. localized constraint notes) and the
`quadratic` structure; other structures raise a clear error for
`lang != "en"` rather than silently emitting English — extend structure by
structure by translating builders with the `_tr` helper.

## 9. v2 candidates

Perturbation variants · Z3 constraint search · FSRS scheduling · Typst export ·
web viewer · Anki sync · remaining subject families (multivariable calculus,
higher-order ODEs, number theory/discrete, optimization) · blocked-primer on-ramp.
