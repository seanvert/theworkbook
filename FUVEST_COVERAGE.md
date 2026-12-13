# FUVEST Coverage — what the workbook does and does not cover

Source: official **Programa do Vestibular FUVEST 2027, Matemática e suas
Tecnologias, pp. 19–23**
(<https://www.fuvest.br/wp-content/uploads/fuvest2027-programa-vestibular.pdf>),
retrieved 12 Dec 2026. The program is organized as 5 competency blocks, each
with *Habilidades* (skills) and *Objetos de Conhecimento* (content objects).

Workbook state at time of writing: 13 structures, 270 valid
(structure × lens × constraint) combos — linear algebra/dynamics, precalculus,
calculus, and algebra rules. This document maps every FUVEST block against
that state. Status key:

- **Covered** — a dedicated generated structure/lens trains it directly.
- **Partial** — trained only implicitly, in a subset, or by a different method
  than FUVEST expects. Do not count these as covered for exam prep.
- **Not covered** — no generator produces it.

> Misleading overlaps to watch: Markov chains ≠ the counting/probability
> block; calculus optimization of polynomials ≠ quadratic vertex skills;
> matrix "geometric" lens ≠ synthetic transformations; percent-per-unit in
> exponential growth ≠ financial math.

## Status update — FUVEST-gap slice implemented (same day)

The tables below are the pre-slice audit. Since then, the following were
implemented (workbook now: 24 structures, 488 combos):

- **Financial math** (`financial_math`): percent/amount/rate/time/compare for
  simple & compound interest — Block 1 financial items now covered.
- **Quantities** (`quantities`): scientific notation, unit conversions,
  rounding/significant figures/measurement error, binary base conversion —
  Block 1 measures items now covered (sexagesimal only via h/min/s units).
- **Modular & quadratic functions** (`modular_function`, `quadratic`):
  vertex/graph features, equations, inequalities, roots, interval extrema —
  Block 3 gaps now covered.
- **Affine functions & composition** (`affine_function`,
  `function_composition`): slope-intercept from points, parallel/perpendicular,
  zeros/monotonicity, table values; `(f∘g)` formula/evaluate/solve.
- **Analytic geometry** (`analytic_geometry`): line/circle equations,
  distances, intersections (incl. parallel/coincident), linear systems
  2×2/3×3 with unique/none/infinite discussion — Block 2 now covered.
- **Plane & solid geometry** (`plane_geometry`, `solid_geometry`): triangle
  metrics (Pythagoras, sine/cosine laws, equilateral), similarity ratios,
  circle arc/sector/chord/inscribed angles, transformations, tiling angle-fit;
  volumes/surface areas (prisms, pyramids, frustums, cylinder, cone, sphere),
  similar solids, inscribed solids, orthogonal-view areas — Block 4 now
  covered in computable form. *Approximations:* tilings are angle-fit checks
  around a vertex (not full tiling enumeration); orthogonal views are
  silhouette areas of cube stacks / idealised round-solid silhouettes.
- **Counting/probability/statistics** (`counting_probability`, `statistics`):
  combinations/arrangements/permutations/repetition/round-table counting;
  finite sample-space probability (dice, coins, urns with/without replacement);
  conditional probability; measures, quartiles (linear-interpolation
  percentile convention stated in-item), frequency tables; sampling-method
  identification scenarios — Block 5 now covered in computable form.
  *Approximation:* sampling plans are scenario-classification items.
- **Trig tangent/identities, polynomial division, binomial expansion**:
  `trig_function` gained `tangent_graph` + `identity` lenses; `polynomial`
  gained `division` (synthetic division/remainder theorem); `exponents`
  gained `expansion` (binomial/notable products).

Remaining partial/awkward items after the slice: divisibility/gcd-lcm drills,
proportion word problems, notable-products beyond binomial expansion,
Euclidean division by higher-degree divisors (linear divisor via synthetic
division only), trig degree-mode conversion, inequality types beyond
modular/rational (quadratic/trig inequalities), geometric proof/conjecture
items, full tiling enumeration, and infographic/survey interpretation beyond
frequency tables. Everything else in the tables below marked "Not covered"
should now be read as covered by the structures above.

**Fusion update:** `--fuvest` now generates `fused_problem` items only —
every problem combines at least two concepts with part (b) depending on
part (a) (e.g. law-of-cosines side → sine-formula area; frequency table →
two-draw probability; annuity geometric series). Items carry
`tags.concepts`/`blocks`; the oracle rejects fused items whose parameters
don't recompute from both concepts. Single-concept FUVEST drills remain
available via explicit `--structure`/`gen` without `--fuvest`.

## Block 1 — Numbers, measures & financial math

| FUVEST object | Status | Workbook evidence / gap |
|---|---|---|
| Natural/integer operations, inequalities | Partial | Exact rational arithmetic everywhere; no dedicated number/inequality drills |
| Divisibility, prime decomposition | Partial | Prime factorization happens *inside* radicals/log-expand builders; no gcd/lcm, divisibility rules, remainders |
| Rationals: operations, inequalities, ratio/proportion, decimal form | Partial | Exact-fraction arithmetic everywhere; proportion word problems and decimal representation not trained |
| Reals: operations, inequalities, absolute value | Partial | Real root expressions covered; absolute value absent (see modular functions) |
| SI units and conversions | **Not covered** | — |
| Counting bases (decimal/binary/sexagesimal) | **Not covered** | — |
| Scientific notation | **Not covered** | Powers of bases are trained; notation conversion/estimation is not |
| Significant figures, rounding, measurement error/estimation | **Not covered** | — |
| Sequences — PA/PG (linked to affine/exponential functions) | Covered | `seq_series` (identify/closed_form/sum/equation) |
| Percentage; financial math: simple/compound interest, rates, indices | **Not covered** | Only tangential: per-unit % in `exp_log_function/growth` |

## Block 2 — Analytic geometry & linear systems

| FUVEST object | Status | Workbook evidence / gap |
|---|---|---|
| Cartesian plane, point coordinates | Partial | Coordinates appear in `recurrence_2d` vectors; no coordinate-geometry exercises |
| Distance between points (and point–line) | **Not covered** | — |
| Line equation; parallel/perpendicular | **Not covered** | Perpendicular slope appears only inside calculus tangent/normal items |
| Circle equation; intersections (line–line, line–circle, circle–circle); relative positions | **Not covered** | `area_between_curves/intersections` is about function graphs, not circles |
| Linear systems ≤ 3×3, algebraic + geometric, resolution & discussion | Partial | 2×2 systems only (recurrence fixed points, Markov stationary/hitting); no 3×3, no unique/none/infinite discussion |

## Block 3 — Functions & algebra

| FUVEST object | Status | Workbook evidence / gap |
|---|---|---|
| Algebraic expressions; function concept; algebraic/graphical representation | Covered | `rational_function`, `polynomial`, `piecewise_function`, `exp_log_function`, `trig_function` graph lenses |
| Direct/inverse proportionality variation | Partial | Implicit in proportional recurrences; no dedicated variation problems |
| Graph: domain, image, growth/decay intervals, zeros | Covered | Graph/critical/sign lenses across function structures |
| Composition of functions | **Not covered** | No `f∘g` exercises (general case) |
| Inverse function | Partial | `exp_log_function/inverse` only; rational/trig/linear inverses absent |
| Algebraic operations & simplification | Covered | `exponents`, `radicals`, `logarithms` rules structures |
| Polynomials: factorization, notable products | Partial | Factorization is core to rational/polynomial builders; notable products `(a±b)²…` not trained directly |
| Euclidean division of polynomials | **Not covered** | Division appears as a step inside partial fractions; no dedicated division/remainder items |
| 1st-degree functions (linear growth) | Partial | Affine behaviour implicit (tangent lines, piecewise linear pieces, PA); no dedicated affine-function structure (slope/intercept/zero/applications) |
| 2nd-degree functions: graph, roots, vertex max/min, concavity | Partial | `polynomial` can be quadratic, but extrema are found by *calculus* (derivative roots), not vertex form/completing the square/discriminant cases the exam expects |
| Simple rational functions (num/den ≤ 2nd degree) | Covered | `rational_function` (superset: degrees up to 3 at difficulty 3) |
| Modular functions | **Not covered** | — |
| Exponentiation, root extraction | Covered | `exponents` + `radicals` structures |
| Logarithm; exponential & log functions; exp↔log variation | Covered | `logarithms` + `exp_log_function` |
| Angle units (degrees & radians) | Partial | Radians/π-units throughout trig; degree conversion and degree-mode triangle trig absent |
| Trig operations & identities | **Not covered** | Special-angle *values* are trained (`trig_function/evaluation`); identity simplification (`sin²+cos²=1`, double-angle, …) is not |
| Unit circle; sine/cosine/**tangent** functions; periodic modeling | Partial | Sine/cosine + modeling covered; tangent function and unit-circle point/coordinate items absent |
| Equations & inequalities (poly 1st/2nd, exp, log, modular, trig) | Partial | Exp/log/trig *equations* covered; inequalities only via rational `sign_chart`; quadratic/modular/trig inequalities absent |
| Piecewise-defined functions, multi-sentence graphs | Covered | `piecewise_function` (lenses are calculus-flavoured: limits/continuity/derivative at the junction) |
| Function behaviour on intervals | Covered | Sign/monotonicity intervals in rational, polynomial, exp lenses |

## Block 4 — Geometry (plane & spatial) — the largest gap

| FUVEST object | Status | Workbook evidence / gap |
|---|---|---|
| Basic figures, elements/properties, perimeter & area | **Not covered** | Integral area between function graphs (`area_between_curves`) is not polygon/circle metric area |
| Area by decomposition/composition/approximation | **Not covered** | — |
| Congruence, triangle similarity | **Not covered** | — |
| Metric relations (triangles, regular polygons, circles) | **Not covered** | — |
| Plane tilings (pavimentações) | **Not covered** | See "awkward fits" below |
| Symmetries; isometries (translation/reflection/rotation compositions); homothety & scale effects on perimeter/area/volume | Partial (tangential only) | `recurrence_2d/geometric` maps the unit square under a matrix (area scale = \|det\|); no synthetic transformations or similarity-scale reasoning |
| Trig in triangles; sine/cosine laws | **Not covered** | `trig_function` is about graphs/periods, not solving triangles |
| Relative positions of figures (tangent/secant/external) | **Not covered** | — |
| Polyhedra & round solids; prisms, pyramids, frustums, cylinder, cone, sphere — areas, volumes, capacity | **Not covered** | — |
| Nets (planificações) of polyhedra | **Not covered** | — |
| Inscribed/circumscribed solids | **Not covered** | — |
| Orthogonal views of spatial figures | **Not covered** | See "awkward fits" below |

## Block 5 — Counting, probability & statistics

| FUVEST object | Status | Workbook evidence / gap |
|---|---|---|
| Fundamental counting principle; additive/multiplicative; tree diagrams | **Not covered** | — |
| Arrangements, permutations, combinations | **Not covered** | — |
| Sample spaces; equiprobable/non-equiprobable events; probability in finite spaces; union/intersection, disjoint, independence, conditional probability | **Not covered** | `markov_2state` is an advanced stochastic *process*, not high-school sample-space probability |
| Population & sample; planning a survey; sampling methods; interpreting published graphs/infographics | **Not covered** | — |
| Descriptive statistics: tables, diagrams, graphs (histogram, box-plot, stem-and-leaf, frequency polygon) | **Not covered** | — |
| Central tendency (mean/median/mode), dispersion (range, mean deviation, variance, std. dev., CV), position measures (quartiles/deciles/percentiles) | **Not covered** | — |

## Not covered but straightforward to generate

These fit the existing engine (constraint-first sampling + symbolic oracle)
with no new machinery — listed in suggested implementation order:

1. **Plane geometry** — triangle metrics (Pythagorean triples, sine/cosine
   laws), similarity ratios (side/area/volume scales), circle sector/arc/chord
   metrics, coordinate transformations.
2. **Solid geometry** — volume/surface formulas for prisms, pyramids,
   frustums, cylinder, cone, sphere; similar-solids ratios; inscribed solids.
3. **Counting / probability / statistics** — combinatorics with exact integer
   counts; finite sample-space probability by explicit enumeration;
   descriptive statistics on generated datasets (with the quartile/percentile
   convention stated in the item).
4. **Analytic geometry + 3×3 linear systems** — line/circle equations from
   constructed points, distances (simplified radicals), intersections,
   system classification (unique/none/infinite).
5. **Financial math + quantities** — percent, simple/compound interest
   (amount/rate/time/compare), unit conversions, scientific notation,
   rounding/significant figures/measurement error, binary base conversion.
6. **Modular functions, quadratic vertex form, tangent function & trig
   identities, polynomial division** — small lenses/structures on existing
   themes; polynomial division and notable products slot into `polynomial`.

## Not covered and awkward for this engine

Possible, but only as approximations (coordinate/table/multiple-choice items
rather than symbolic computation), or partially gradeable:

- **Tilings/pavimentações** — small cases can be enumerated, but genuine
  tiling reasoning is combinatorial/visual.
- **Orthogonal views** — cube-stack projections are generatable from voxel
  coordinates, but rendering/understanding is diagrammatic.
- **Sampling plans & infographic interpretation** — scenario/multiple-choice
  classification items are feasible; open interpretation is not auto-gradable.
- **Geometric proof/conjecture items** (properties of quadrilaterals,
  symmetry conjectures) — the engine computes values; it cannot grade proofs.
- **Area by approximation** — only the decomposition/composition half is
  natural here; estimation-by-grid is a poor fit for exact answers.

## Not in the FUVEST program at all (not gaps)

Present in the workbook as enrichment, absent from the official math program
(grep-verified against the extracted program text): complex numbers,
matrices/determinants/eigenvalues, calculus (limits, derivatives, integrals),
ODEs, conics beyond the circle, multivariable topics. None of these need to
be "fixed" for FUVEST coverage; conversely, none of the calculus slice
substitutes for the missing high-school blocks above.
