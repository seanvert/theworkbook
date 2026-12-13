"""Constrained samplers + role-swap builders (SPEC.md §4.2, §6a).

Design notes
------------
* **Constraint-first sampling.**  We never dice-roll a raw matrix and hope.
  Markov matrices are row-stochastic *by construction* (pick ``a, b``, set
  ``P = [[1-a, a], [b, 1-b]]``); recurrence matrices are built backward from
  clean eigenvalues/eigenvectors (``A = V·diag(λ)·V⁻¹`` over ``Rational``),
  so answers stay hand-checkable.  Anything that loses the "nice numbers"
  property is rejected inside the sampler.
* **Roles are policies.**  A builder receives the sampled object plus a
  lens and produces the question.  The same object with a different lens is
  a different exercise — that swap is the fusion mechanism (SPEC.md §3).
* **Every item is oracle-verified** before it leaves ``generate_item``
  (see ``oracle.py``); the returned ``checks`` are the checks that passed.
"""

from __future__ import annotations

import random
from typing import Any, Callable

from sympy import (
    cos,
    exp,
    latex,
    limit,
    log,
    oo,
    pi,
    sin,
    sqrt,
    symbols,
    sympify,
    tan,
    Matrix,
    Rational,
)

from . import GENERATOR_VERSION
from .ir import (
    DEFAULT_CONSTRAINT,
    Item,
    STRUCTURE_CONSTRAINTS,
    STRUCTURE_LENSES,
)

BRIDGE_TYPE = {
    "linear_system": "representation",
    "eigen": "representation",
    "closed_form": "representation",
    "geometric": "representation",
    "recurrence": "constraint_coupling",
    # precalculus lenses
    "graph": "representation",
    "sign_chart": "representation",
    "partial_fractions": "representation",
    "evaluation": "representation",
    "equation": "constraint_coupling",
    "inverse": "representation",
    "growth": "constraint_coupling",
    "modeling": "representation",
    "identify": "representation",
    "sum": "representation",
    # calculus lenses
    "critical_points": "representation",
    "tangent_line": "representation",
    "optimization": "constraint_coupling",
    "integral": "representation",
    "limits": "representation",
    "continuity": "representation",
    "derivative_at_junction": "representation",
    "parameter_continuity": "constraint_coupling",
    "area": "representation",
    "average_difference": "representation",
    "intersections": "representation",
    "setup_integral": "representation",
    "solve": "representation",
    "slope_at_point": "representation",
    "long_term": "representation",
    "doubling_time": "constraint_coupling",
    "limit_at_hole": "constraint_coupling",
    "derivative": "representation",
    # algebra-rules lenses
    "simplify": "representation",
    "missing_exponent": "constraint_coupling",
    "equivalent": "representation",
    "product": "representation",
    "quotient": "representation",
    "rationalize": "representation",
    "expand": "representation",
    "condense": "representation",
    "amount": "representation",
    "rate": "representation",
    "time": "constraint_coupling",
    "compare": "representation",
    "scientific_notation": "representation",
    "unit_conversion": "representation",
    "rounding_error": "representation",
    "number_bases": "representation",
    "graph_features": "representation",
    "inequality": "constraint_coupling",
    "values": "representation",
    "vertex_graph": "representation",
    "roots": "representation",
    "optimization_interval": "constraint_coupling",
    "equation_value": "constraint_coupling",
    "slope_intercept": "representation",
    "parallel_perpendicular": "representation",
    "zero_monotonic": "representation",
    "table_values": "representation",
    "composition_formula": "representation",
    "composition_evaluate": "representation",
    "composition_equation": "constraint_coupling",
    "tangent_graph": "representation",
    "identity": "representation",
    "division": "representation",
    "expansion": "representation",
    "line_equation": "representation",
    "circle_equation": "representation",
    "distance": "representation",
    "intersection": "representation",
    "linear_system": "representation",
    "triangle_metrics": "representation",
    "similarity": "representation",
    "circle_metrics": "representation",
    "transformation": "representation",
    "tiling": "representation",
    "volume": "representation",
    "surface_area": "representation",
    "similar_solids": "representation",
    "inscribed": "representation",
    "orthogonal_views": "representation",
    "counting": "representation",
    "probability": "representation",
    "conditional_probability": "constraint_coupling",
    "measures": "representation",
    "quartiles": "representation",
    "frequency_table": "representation",
    "sampling_method": "representation",
    "finance_sequences": "fusion",
    "geometry_trig_area": "fusion",
    "analytic_radical_area": "fusion",
    "counting_probability_urn": "fusion",
    "statistics_probability": "fusion",
    "exponents_radicals": "fusion",
    "logs_exponents_equation": "fusion",
    "quadratic_analytic_intersection": "fusion",
    "composition_quadratic_equation": "fusion",
    "finance_log_doubling": "fusion",
}

_CONSTRAINT_NOTES = {
    "stochastic": "Your answer must be a genuine probability distribution (non-negative, components sum to $1$).",
    "non_negative": "Every component of your answer must be non-negative — check this explicitly.",
    "convergent": "Your answer must also address convergence to the long-run limit, and why it does or does not occur.",
    "invertible": "In this item the defining matrix is invertible; use that fact, or explicitly rule out needing it.",
    "none": "",
    # precalculus constraints
    "has_hole": "This function has a removable hole — locate it (or prove where it must be).",
    "has_vertical_asymptote": "This function has at least one vertical asymptote — locate it (or prove where it must be).",
    "horizontal_asymptote": "Numerator and denominator have equal degree here — find the horizontal asymptote.",
    "multiple_root": "One root has multiplicity greater than $1$ — identify it and account for its effect.",
    "growing": "This exponential is growing — justify the growth classification from its base.",
    "decaying": "This exponential is decaying — justify the decay classification from its base.",
    "vertical_shift": "A vertical shift is present — identify it in your answer.",
    "has_x_intercept": "This graph crosses the $x$-axis — find where (exactly).",
    "has_phase_shift": "A phase shift is present — quantify it in your answer.",
    "integer_frequency": "The frequency $B$ is an integer in this item.",
    "amplitude_gt_1": "The amplitude exceeds $1$ here — state its exact value.",
    "touches_x_axis": "This graph touches the $x$-axis — find the touching point(s).",
    "increasing": "This sequence is increasing — justify it from its parameters.",
    "decreasing": "This sequence is decreasing — justify it from its parameters.",
    "alternating": "This sequence alternates in sign — account for the oscillation.",
    "fractional_terms": "Terms of this sequence are not all integers — keep exact fractions.",
    # calculus constraints
    "multiple_critical_root": "A critical point has multiplicity — classify it carefully (sign change or not).",
    "has_local_max": "This graph has a local maximum — locate and classify it.",
    "has_local_min": "This graph has a local minimum — locate and classify it.",
    "continuous": "Continuity at the junction is part of the problem — verify it explicitly.",
    "differentiable_at_junction": "Differentiability at the junction is at stake — check continuity first, then one-sided derivatives.",
    "corner_at_junction": "The junction is a corner (continuous, not differentiable) — prove both halves.",
    "two_intersections": "The curves intersect exactly twice — find both points.",
    "three_intersections": "The curves intersect exactly three times — account for all of them.",
    "constant_lower": "The lower curve is a horizontal line in this item.",
    "stable_equilibrium": "The equilibrium is stable — justify from the sign of $k$.",
    "unstable_equilibrium": "The equilibrium is unstable — justify from the sign of $k$.",
    "constant_solution": "The initial value sits exactly on the equilibrium — recognise the constant solution.",
    # algebra-rules constraints
    "negative_exponents": "Negative exponents appear — the simplified form must have positive exponents only (move factors across the fraction bar).",
    "fractional_exponents": "Fractional exponents appear — treat them as roots while simplifying.",
    "nested_powers": "A power of a power appears — multiply the exponents first.",
    "numeric_bases": "All bases are numeric — the simplified form is a power expression you can also evaluate.",
    "cube_roots": "Cube roots appear — extraction works by threes, not twos.",
    "perfect_power_inside": "A radicand hides a perfect power factor — extract it.",
    "single_radical_result": "The result collapses to a single radical term.",
    "fractional_coefficient": "Coefficients are fractional — keep them exact.",
    "quotient_present": "A quotient (subtraction of logs / division inside) appears — account for the minus sign.",
    "power_coefficients": "Coefficients in front of logarithms appear — they are exponents inside.",
    "fractional_result_argument": "The condensed argument is a fraction — the quotient rule is in play.",
    "base_not_ten": "The base is not ten — keep the base explicit in every step.",
    "compound_interest": "Compound interest applies — each period's interest earns interest too.",
    "simple_interest": "Simple interest applies — interest is computed on the principal only.",
    "fractional_rate": "The percentage rate is not a whole number — keep it as an exact fraction.",
    "amount_decreased": "The amount decreases over time (negative rate) — the factor is below 1.",
    "very_large": "The quantity is very large — notation/conversion care needed.",
    "very_small": "The quantity is very small — leading zeros matter.",
    "fractional_value": "The quantity is a fraction — keep it exact.",
    "upward_opening": "The graph opens upward (vertex is a minimum).",
    "downward_opening": "The graph opens downward (vertex is a maximum).",
    "two_zeros": "There are two distinct zeros — find both.",
    "two_distinct_roots": "Two distinct real roots — find both (discriminant > 0).",
    "double_root": "A double root (discriminant = 0) — the vertex lies on the axis.",
    "no_real_roots": "No real roots (discriminant < 0) — prove it, do not force factorisation.",
    "downward_parabola": "The parabola opens downward (a < 0, vertex is a maximum).",
    "increasing": "The function is increasing — justify from the sign of the slope.",
    "decreasing": "The function is decreasing — justify from the sign of the slope.",
    "through_origin": "The graph passes through the origin (b = 0).",
    "outer_quadratic": "The outer function is quadratic.",
    "outer_exponential": "The outer function is exponential.",
    "inner_linear": "The inner function is linear.",
    "noncommutative": "Composition is not commutative here — $f\\circ g \\ne g\\circ f$.",
    "integer_coordinates": "All coordinates are integers.",
    "large_coordinates": "Coordinates are large — arithmetic care needed.",
    "small_coordinates": "Coordinates are small (bounded by 3).",
    "right_triangle": "A right triangle is involved.",
    "fractional_dimensions": "Some dimensions are fractional — keep them exact.",
    "integer_dimensions": "All dimensions are integers.",
    "round_solid": "The solid is round (cylinder/cone/sphere family).",
    "polyhedral_solid": "The solid is polyhedral (prism/pyramid family).",
    "with_replacement": "Trials/draws are with replacement (independent).",
    "without_replacement": "Draws are without replacement (dependent).",
    "independent_events": "The events/trials are independent.",
    "even_count": "The dataset has an even number of values.",
    "repeated_values": "The dataset has repeated values (a mode exists).",
    "decimal_data": "The data are decimal (non-integer) values.",
}

X = symbols("x")
N = symbols("n", nonnegative=True, integer=True)


class GenerationError(RuntimeError):
    """No parameter set satisfied the fusion spec within the try budget."""


# --------------------------------------------------------------------------
# exact-arithmetic helpers
# --------------------------------------------------------------------------

def _rat(value: Any) -> Rational:
    return Rational(value)


def rat_str(value: Any) -> str:
    """Exact rational as a string: ``Rational(1, 5) -> '1/5'``."""
    return str(Rational(value))


def parse_matrix(rows: list[list[Any]]) -> Matrix:
    return Matrix([[Rational(v) for v in row] for row in rows])


def parse_vector(values: list[Any]) -> Matrix:
    return Matrix([Rational(v) for v in values])


def matrix_params(mat: Matrix) -> list[list[str]]:
    return [[rat_str(mat[i, j]) for j in range(mat.cols)] for i in range(mat.rows)]


def vector_params(vec: Matrix) -> list[str]:
    return [rat_str(vec[i]) for i in range(vec.rows)]


def fmt(value: Any) -> str:
    """LaTeX for a rational scalar."""
    return latex(Rational(value))


def fmt_vec(vec: Matrix) -> str:
    return latex(Matrix(vec))


def fmt_mat(mat: Matrix) -> str:
    return latex(Matrix(mat))


def _pow_str(base_latex: str, exponent: str) -> str:
    """Parenthesised power: ``(-1/3)^n``, never ``-1/3^n``."""
    return f"({base_latex})^{{{exponent}}}"


def _signed_terms(terms: list[tuple[int, str]]) -> str:
    """Join ``(coeff, body)`` pairs without ``+ -1`` artefacts."""
    parts: list[str] = []
    for coeff, body in terms:
        if coeff == 0:
            continue
        if not parts:
            parts.append(f"{coeff}{body}")
        elif coeff > 0:
            parts.append(f"+ {coeff}{body}")
        else:
            parts.append(f"- {abs(coeff)}{body}")
    return " ".join(parts) if parts else "0"


SUPPORTED_LANGS = ("en", "pt", "es")
# Structures with full PT/ES builder translations (others raise for lang != en)
LANG_SUPPORTED_STRUCTURES = {"fused_problem", "quadratic"}


def _tr(lang: str, en: str, pt: str, es: str) -> str:
    """Pick a builder string by language (en = canonical source text)."""
    return {"pt": pt, "es": es}.get(lang, en)


_CONSTRAINT_NOTES_I18N: dict[str, dict[str, str]] = {
    "pt": {
        "two_distinct_roots": "Duas raízes reais distintas — encontre ambas (discriminante > 0).",
        "double_root": "Uma raiz dupla (discriminante = 0) — o vértice está sobre o eixo.",
        "no_real_roots": "Sem raízes reais (discriminante < 0) — prove isso, não force fatoração.",
        "downward_parabola": "A parábola abre para baixo (a < 0, vértice é máximo).",
    },
    "es": {
        "two_distinct_roots": "Dos raíces reales distintas — halle ambas (discriminante > 0).",
        "double_root": "Una raíz doble (discriminante = 0) — el vértice está sobre el eje.",
        "no_real_roots": "Sin raíces reales (discriminante < 0) — pruébelo, no fuerce la factorización.",
        "downward_parabola": "La parábola abre hacia abajo (a < 0, el vértice es un máximo).",
    },
}


def _constraint_note(constraint: str, lang: str = "en") -> str:
    note = _CONSTRAINT_NOTES_I18N.get(lang, {}).get(constraint) \
        or _CONSTRAINT_NOTES.get(constraint, "")
    if not note:
        return ""
    prefix = {"pt": " Restrição: ", "es": " Restricción: "}.get(lang, " Constraint: ")
    return f"{prefix}{note}"


def _denominator_bound(entry: Rational) -> int:
    return entry.q  # Rational denominator


# --------------------------------------------------------------------------
# Markov sampler:  P = [[1-a, a], [b, 1-b]],  a, b in (0, 1) clean rationals
# --------------------------------------------------------------------------

_MARKOV_POOLS = {
    1: ["1/4", "1/3", "1/2", "2/3", "3/4"],
    2: ["1/5", "1/4", "1/3", "2/5", "1/2", "3/5", "2/3", "3/4", "4/5"],
    3: ["1/6", "1/5", "1/4", "1/3", "2/5", "1/2", "3/5", "2/3", "3/4", "4/5", "5/6"],
}

_MARKOV_X0 = [
    [Rational(1), Rational(0)],
    [Rational(0), Rational(1)],
    [Rational(1, 2), Rational(1, 2)],
    [Rational(2, 5), Rational(3, 5)],
    [Rational(3, 5), Rational(2, 5)],
    [Rational(1, 4), Rational(3, 4)],
]


def _markov_satisfies(a: Rational, b: Rational, constraint: str) -> bool:
    if constraint in ("stochastic", "non_negative", "none"):
        return True  # true by construction for a, b in (0, 1)
    if constraint == "convergent":
        return 0 < a + b < 2
    if constraint == "invertible":
        return (1 - a - b) != 0  # det(P) != 0
    return False


def _sample_markov(rng: random.Random, difficulty: int, constraint: str,
                   lens: str | None = None) -> dict[str, Any]:
    pool = [Rational(s) for s in _MARKOV_POOLS[difficulty]]
    for _ in range(200):
        a, b = rng.choice(pool), rng.choice(pool)
        if not _markov_satisfies(a, b, constraint):
            continue
        if lens == "closed_form" and a + b == 1:
            continue  # λ₂ = 0 would make λ₂ⁿ ambiguous at n = 0
        p_mat = Matrix([[1 - a, a], [b, 1 - b]])
        n_steps = rng.randint(3 + difficulty, 5 + 2 * difficulty)
        x0 = rng.choice(_MARKOV_X0)
        return {
            "a": a,
            "b": b,
            "P": p_mat,
            "pi": Matrix([[b / (a + b), a / (a + b)]]),  # row vector
            "lambda2": 1 - a - b,
            "x0": list(x0),
            "n_steps": n_steps,
            "from_state": rng.choice([0, 1]),
        }
    raise GenerationError(f"could not sample Markov parameters for constraint {constraint!r}")


def _markov_parameters(s: dict[str, Any]) -> dict[str, Any]:
    return {
        "a": rat_str(s["a"]),
        "b": rat_str(s["b"]),
        "P": matrix_params(s["P"]),
        "x0": [rat_str(v) for v in s["x0"]],
        "n_steps": int(s["n_steps"]),
        "from_state": int(s["from_state"]),
    }


# --------------------------------------------------------------------------
# Recurrence sampler: pick clean λ₁,λ₂ + eigenvectors, build A = V D V⁻¹
# --------------------------------------------------------------------------

_LAMBDA_POOLS = {
    1: ["-1", "-1/2", "0", "1/2", "1", "2"],
    2: ["-3/2", "-2/3", "-1/2", "-1/3", "0", "1/3", "1/2", "2/3", "1", "3/2", "2"],
    3: ["-2", "-3/2", "-4/3", "-3/4", "-1/2", "-1/4", "0", "1/4", "1/3", "1/2",
        "3/4", "1", "4/3", "3/2", "5/2"],
}

_EIGENVECTOR_PAIRS = [
    ((1, 1), (1, -1)),
    ((1, 0), (1, 1)),
    ((1, 1), (0, 1)),
    ((2, 1), (1, 1)),
    ((1, 2), (1, -1)),
    ((2, 1), (1, -2)),
    ((3, 1), (1, 1)),
    ((1, 3), (-1, 1)),
]


def _recurrence_satisfies(lams: tuple[Rational, Rational], a_mat: Matrix,
                          x0: Matrix, constraint: str) -> bool:
    if constraint == "none":
        return True
    if constraint == "invertible":
        return all(lam != 0 for lam in lams)
    if constraint == "convergent":
        return all(abs(lam) < 1 for lam in lams)
    if constraint == "non_negative":
        vec = x0
        for _ in range(9):  # x0 .. x8
            if any(v < 0 for v in vec):
                return False
            vec = a_mat * vec
        return True
    return False


def _sample_recurrence(rng: random.Random, difficulty: int, constraint: str,
                       lens: str | None = None) -> dict[str, Any]:
    pool = [Rational(s) for s in _LAMBDA_POOLS[difficulty]]
    denom_cap = 6 if difficulty < 3 else 8
    coeff_pool = [-1, 0, 1, 2] if difficulty == 1 else [-2, -1, 0, 1, 2, 3]
    if difficulty == 3:
        coeff_pool = [-3, -2, -1, 0, 1, 2, 3]
    for _ in range(500):
        lam1, lam2 = rng.sample(pool, 2)
        if constraint == "invertible" and (lam1 == 0 or lam2 == 0):
            continue
        if constraint == "convergent" and not (abs(lam1) < 1 and abs(lam2) < 1):
            continue
        if lens == "closed_form" and (lam1 == 0 or lam2 == 0):
            continue  # 0ⁿ is ambiguous at n = 0 in a "valid for all n" formula
        (v1t, v2t) = rng.choice(_EIGENVECTOR_PAIRS)
        v1, v2 = Matrix(v1t), Matrix(v2t)
        v_mat = Matrix.hstack(v1, v2)
        if v_mat.det() == 0:
            continue
        a_mat = v_mat * Matrix.diag(lam1, lam2) * v_mat.inv()
        if any(_denominator_bound(a_mat[i, j]) > denom_cap or abs(a_mat[i, j]) > 6
               for i in range(2) for j in range(2)):
            continue
        c1, c2 = rng.choice(coeff_pool), rng.choice(coeff_pool)
        if c1 == 0 and c2 == 0:
            continue
        x0 = c1 * v1 + c2 * v2
        if not _recurrence_satisfies((lam1, lam2), a_mat, x0, constraint):
            continue
        max_abs = max(abs(lam1), abs(lam2))
        if max_abs > 1:
            n_steps = rng.randint(3, 6)
        elif difficulty == 1:
            n_steps = rng.randint(4, 6)
        elif difficulty == 2:
            n_steps = rng.randint(5, 9)
        else:
            n_steps = rng.randint(6, 12)
        return {
            "A": a_mat,
            "eigenvalues": (lam1, lam2),
            "eigenvectors": (v1, v2),
            "coeffs": (c1, c2),
            "x0": x0,
            "n_steps": n_steps,
        }
    raise GenerationError(f"could not sample recurrence parameters for constraint {constraint!r}")


def _recurrence_parameters(s: dict[str, Any]) -> dict[str, Any]:
    return {
        "A": matrix_params(s["A"]),
        "x0": vector_params(s["x0"]),
        "eigenvalues": [rat_str(l) for l in s["eigenvalues"]],
        "eigenvectors": [vector_params(v) for v in s["eigenvectors"]],
        "coeffs": [int(c) for c in s["coeffs"]],
        "n_steps": int(s["n_steps"]),
    }


# --------------------------------------------------------------------------
# Markov builders (lens = the question asked about the same sampled chain)
# --------------------------------------------------------------------------

def _build_markov_linear_system(s, meta):
    a, b, pi = s["a"], s["b"], s["pi"]
    p0, p1 = pi[0], pi[1]
    statement = (
        f"A two-state Markov chain has transition matrix $P = {fmt_mat(s['P'])}$ "
        f"(rows = current state $0, 1$; columns = next state). Find the "
        f"stationary distribution $\\pi = (\\pi_0, \\pi_1)$ satisfying "
        f"$\\pi P = \\pi$ and $\\pi_0 + \\pi_1 = 1$.{_constraint_note(meta['constraint'])}"
    )
    hints = (
        "Write $\\pi = (p, 1-p)$ so the sum condition is built in, then use the first component of $\\pi P = \\pi$.",
        f"That first component reads $p = {fmt(1-a)}p + {fmt(b)}(1-p)$; solve for $p$.",
    )
    steps = (
        f"Set $\\pi = (p, 1-p)$. First component of $\\pi P = \\pi$: $p = {fmt(1-a)}p + {fmt(b)}(1-p)$.",
        f"Collect $p$: ${fmt(a + b)}p = {fmt(b)}$, so $p = \\frac{{{fmt(b)}}}{{{fmt(a+b)}}} = {fmt(p0)}$.",
        f"Then $\\pi_1 = 1 - p = {fmt(p1)}$. Check: $\\pi P = ({fmt(p0)}, {fmt(p1)}) = \\pi$ and the components sum to $1$.",
    )
    answer = f"$\\pi = ({fmt(p0)},\\ {fmt(p1)})$"
    return statement, hints, steps, answer


def _build_markov_eigen(s, meta):
    a, b, pi, lam2 = s["a"], s["b"], s["pi"], s["lambda2"]
    behaviour = (
        "tends to $\\pi$ from any start, alternating around it"
        if lam2 < 0 else "tends to $\\pi$ from any start"
    )
    statement = (
        f"A two-state Markov chain has transition matrix $P = {fmt_mat(s['P'])}$. "
        f"Find the eigenvalues of $P$ and its (right) eigenvectors. Then identify "
        f"the *left* eigenvector for eigenvalue $1$ and explain what it gives you. "
        f"Finally: starting from any distribution $x_0$, what does $x_n = x_0 P^n$ "
        f"tends to, and how does the sign of the second eigenvalue affect the approach?"
        f"{_constraint_note(meta['constraint'])}"
    )
    hints = (
        "Use the trace and determinant: the characteristic polynomial is $\\lambda^2 - (\\mathrm{tr}\\,P)\\lambda + \\det P$.",
        "Rows of $P$ sum to $1$, so $(1,1)^{\\top}$ is an eigenvector — of which eigenvalue? The stationary distribution is a *left* eigenvector for the same eigenvalue.",
    )
    steps = (
        f"$\\mathrm{{tr}}\\,P = {fmt(2 - a - b)}$ and $\\det P = {fmt(1 - a - b)}$, so "
        f"$\\lambda^2 - {fmt(2-a-b)}\\lambda + {fmt(1-a-b)} = (\\lambda - 1)(\\lambda - {fmt(lam2)})$: eigenvalues $1$ and ${fmt(lam2)}$.",
        f"Right eigenvector for $1$: $(1, 1)^{{\\top}}$ (each row sums to $1$). For ${fmt(lam2)}$: solve $(P - {fmt(lam2)}I)v = 0$ to get $({fmt(a)}, -{fmt(b)})^{{\\top}}$ (check: $P({fmt(a)}, -{fmt(b)})^{{\\top}} = {fmt(lam2)}({fmt(a)}, -{fmt(b)})^{{\\top}}$).",
        f"The left eigenvector for $1$ is the stationary distribution $\\pi = ({fmt(pi[0])}, {fmt(pi[1])})$: $\\pi P = \\pi$.",
        f"Since $|{fmt(lam2)}| = {fmt(abs(lam2))} < 1$, the second eigencoordinate dies out and $x_n$ {behaviour}."
        + (" The negative eigenvalue makes consecutive iterates alternate sides of $\\pi$." if lam2 < 0 else " The positive eigenvalue makes the approach one-sided (no alternation)."),
    )
    answer = (
        f"Eigenvalues $1, {fmt(lam2)}$; right eigenvectors $(1,1)^{{\\top}}$ and $({fmt(a)}, -{fmt(b)})^{{\\top}}$; "
        f"left eigenvector for $1$ is $\\pi = ({fmt(pi[0])}, {fmt(pi[1])})$; $x_n \\to \\pi$"
        + (" with alternating approach." if lam2 < 0 else ".")
    )
    return statement, hints, steps, answer


def _build_markov_closed_form(s, meta):
    x0 = Matrix([list(s["x0"])])  # row vector (1, 2)
    pi, lam2, n = s["pi"], s["lambda2"], s["n_steps"]
    xn = x0 * (s["P"] ** n)
    statement = (
        f"A two-state Markov chain has transition matrix $P = {fmt_mat(s['P'])}$ and "
        f"stationary distribution $\\pi = ({fmt(pi[0])}, {fmt(pi[1])})$. Starting from "
        f"$x_0 = ({fmt(x0[0])}, {fmt(x0[1])})$, find a closed form for $x_n = x_0 P^n$ "
        f"(any $n \\ge 0$) and compute $x_{{{n}}}$ exactly."
        f"{_constraint_note(meta['constraint'])}"
    )
    hints = (
        "Subtract the stationary distribution: $x_0 - \\pi$ is along the second eigendirection, so it only gets scaled by the second eigenvalue each step.",
        "Try $x_n = \\pi + \\lambda_2^{\\,n}(x_0 - \\pi)$ and verify it satisfies $x_{n+1} = x_n P$ with $x_0$ at $n = 0$.",
    )
    steps = (
        f"The second eigenvalue is $\\lambda_2 = 1 - a - b = {fmt(lam2)}$, and $x_0 - \\pi = ({fmt(x0[0]-pi[0])}, {fmt(x0[1]-pi[1])})$ lies in its eigendirection.",
        f"Hence $x_n = \\pi + ({fmt(lam2)})^n \\cdot ({fmt(x0[0]-pi[0])}, {fmt(x0[1]-pi[1])})$.",
        f"For $n = {n}$: $({fmt(lam2)})^{{{n}}} = {fmt(lam2**n)}$, so "
        f"$x_{{{n}}} = ({fmt(pi[0])} + {fmt(lam2**n * (x0[0]-pi[0]))},\\ {fmt(pi[1])} + {fmt(lam2**n * (x0[1]-pi[1]))}) = ({fmt(xn[0])}, {fmt(xn[1])})$.",
    )
    answer = (
        f"$x_n = \\pi + ({fmt(lam2)})^n (x_0 - \\pi)$; "
        f"$x_{{{n}}} = ({fmt(xn[0])}, {fmt(xn[1])})$"
    )
    return statement, hints, steps, answer


def _build_markov_recurrence(s, meta):
    src = s["from_state"]
    dst = 1 - src
    p = s["P"][src, dst]
    h = 1 / p
    statement = (
        f"A two-state Markov chain has transition matrix $P = {fmt_mat(s['P'])}$. "
        f"Starting in state ${src}$, what is the expected number of steps until the "
        f"chain first reaches state ${dst}$? Set up and solve a first-step equation "
        f"for the expected remaining time.{_constraint_note(meta['constraint'])}"
    )
    hints = (
        "Let $h$ be the expected remaining steps. Condition on the first step: you either arrive immediately, or you stay and start over.",
        f"Here the move probability is ${fmt(p)}$, so $h = 1 + (1 - {fmt(p)})h$.",
    )
    steps = (
        f"First-step conditioning: with probability ${fmt(p)}$ the chain moves to state ${dst}$ in one step; with probability ${fmt(1-p)}$ it stays in state ${src}$ and the remaining expected time is again $h$.",
        f"So $h = {fmt(p)}\\cdot 1 + {fmt(1-p)}(1 + h) = 1 + {fmt(1-p)}h$.",
        f"Solve: ${fmt(p)}h = 1$, hence $h = {fmt(h)}$ steps.",
    )
    answer = f"Expected hitting time from state ${src}$ to state ${dst}$ is ${fmt(h)}$ steps"
    return statement, hints, steps, answer


# --------------------------------------------------------------------------
# Recurrence builders (x_{n+1} = A x_n, column vectors)
# --------------------------------------------------------------------------

def _coordinate_behaviour(lam: Rational, vec: Matrix) -> str:
    if lam == 0:
        return f"along $v = {fmt_vec(vec)}$ the coordinate is $0$ from $n \\ge 1$ on"
    if abs(lam) < 1:
        return f"along $v = {fmt_vec(vec)}$ the coordinate tends to $0$ (factor ${_pow_str(fmt(lam), 'n')}$)"
    if lam == 1:
        return f"along $v = {fmt_vec(vec)}$ the coordinate stays constant for good"
    if lam == -1:
        return f"along $v = {fmt_vec(vec)}$ the coordinate alternates sign and never settles (unless it starts at $0$)"
    alt = ", alternating in sign," if lam < 0 else ""
    return f"along $v = {fmt_vec(vec)}$ the coordinate grows without bound{alt} like ${_pow_str(fmt(lam), 'n')}$"


def _build_recurrence_eigen(s, meta):
    a_mat, (lam1, lam2), (v1, v2) = s["A"], s["eigenvalues"], s["eigenvectors"]
    trace, det = a_mat.trace(), a_mat.det()
    statement = (
        f"Consider the recurrence $x_{{n+1}} = A x_n$ with $A = {fmt_mat(a_mat)}$ "
        f"(column vectors). Find the eigenvalues and eigenvectors of $A$, the "
        f"invariant lines through the origin, and describe the long-term behaviour "
        f"of $x_n$ for a generic starting vector — coordinate by coordinate in "
        f"the eigenbasis.{_constraint_note(meta['constraint'])}"
    )
    hints = (
        f"The characteristic polynomial is $\\lambda^2 - (\\mathrm{{tr}}\\,A)\\lambda + \\det A = \\lambda^2 - ({fmt(trace)})\\lambda + ({fmt(det)})$. Factor it.",
        "For each eigenvalue solve $(A - \\lambda I)v = 0$. The span of each eigenvector is an invariant line: $A$ scales vectors on it by $\\lambda$.",
    )
    steps = (
        f"$\\mathrm{{tr}}\\,A = {fmt(trace)}$ and $\\det A = {fmt(det)}$, so the characteristic polynomial is "
        f"$\\lambda^2 - ({fmt(trace)})\\lambda + ({fmt(det)}) = (\\lambda - {fmt(lam1)})(\\lambda - {fmt(lam2)})$: eigenvalues ${fmt(lam1)}, {fmt(lam2)}$.",
        f"Solving $(A - {fmt(lam1)}I)v = 0$ gives $v_1 = {fmt_vec(v1)}$; solving $(A - {fmt(lam2)}I)v = 0$ gives $v_2 = {fmt_vec(v2)}$ (up to scale).",
        f"Invariant lines: $\\mathrm{{span}}\\{{{fmt_vec(v1)}}}$ (scaled by ${fmt(lam1)}$) and $\\mathrm{{span}}\\{{{fmt_vec(v2)}}}$ (scaled by ${fmt(lam2)}$).",
        "Write $x_0 = c_1 v_1 + c_2 v_2$. Then $x_n = c_1 \\lambda_1^n v_1 + c_2 \\lambda_2^n v_2$, so: "
        + _coordinate_behaviour(lam1, v1) + "; and " + _coordinate_behaviour(lam2, v2) + ".",
    )
    answer = (
        f"Eigenvalues ${fmt(lam1)}, {fmt(lam2)}$ with eigenvectors {fmt_vec(v1)}, {fmt_vec(v2)}$; "
        f"invariant lines $\\mathrm{{span}}\\{{{fmt_vec(v1)}}}$, $\\mathrm{{span}}\\{{{fmt_vec(v2)}}}$; "
        f"generic long-term behaviour: " + _coordinate_behaviour(lam1, v1) + ", and "
        + _coordinate_behaviour(lam2, v2) + "."
    )
    return statement, hints, steps, answer


def _build_recurrence_closed_form(s, meta):
    a_mat, (lam1, lam2), (v1, v2) = s["A"], s["eigenvalues"], s["eigenvectors"]
    c1, c2 = s["coeffs"]
    x0, n = s["x0"], s["n_steps"]
    xn = (a_mat ** n) * x0
    statement = (
        f"The recurrence $x_{{n+1}} = A x_n$ has $A = {fmt_mat(a_mat)}$ and "
        f"$x_0 = {fmt_vec(x0)}$. Find a closed form for $x_n$ valid for all "
        f"$n \\ge 0$, and compute $x_{{{n}}}$ exactly."
        f"{_constraint_note(meta['constraint'])}"
    )
    decomp = _signed_terms([(c1, "v_1"), (c2, "v_2")])
    formula = _signed_terms([
        (c1, f"{_pow_str(fmt(lam1), 'n')} {fmt_vec(v1)}"),
        (c2, f"{_pow_str(fmt(lam2), 'n')} {fmt_vec(v2)}"),
    ])
    numeric = _signed_terms([
        (c1, f"\\cdot {_pow_str(fmt(lam1), str(n))} \\cdot {fmt_vec(v1)}"),
        (c2, f"\\cdot {_pow_str(fmt(lam2), str(n))} \\cdot {fmt_vec(v2)}"),
    ])
    hints = (
        "Diagonalise: express $x_0$ as a combination of the eigenvectors of $A$ first; powers of $A$ then act diagonally.",
        f"You should find $x_0 = {decomp}$ for the eigenvectors $v_1, v_2$ of $A$ — verify this before raising anything to a power.",
    )
    steps = (
        f"Eigenvalues of $A$ are ${fmt(lam1)}$ and ${fmt(lam2)}$, with eigenvectors $v_1 = {fmt_vec(v1)}$, $v_2 = {fmt_vec(v2)}$.",
        f"Decompose the start: $x_0 = {decomp} = {fmt_vec(x0)}$. ✓",
        f"Apply $A$ $n$ times: $x_n = {formula}$ (with $v_1, v_2$ the eigenvectors above).",
        f"At $n = {n}$: $x_{{{n}}} = {numeric} = {fmt_vec(xn)}$. "
        f"(Direct iteration $x_{{k+1}} = A x_k$ agrees.)",
    )
    answer = (
        f"$x_n = {formula}$; "
        f"$x_{{{n}}} = {fmt_vec(xn)}$"
    )
    return statement, hints, steps, answer


def _build_recurrence_geometric(s, meta):
    a_mat, (lam1, lam2), (v1, v2) = s["A"], s["eigenvalues"], s["eigenvectors"]
    e1, e2 = Matrix([1, 0]), Matrix([0, 1])
    t1, t2 = a_mat * e1, a_mat * e2
    det = a_mat.det()
    verts = [Matrix([0, 0]), t1, t1 + t2, t2]
    verts_latex = ", ".join(fmt_vec(v) for v in verts)
    statement = (
        f"Let $T(v) = A v$ with $A = {fmt_mat(a_mat)}$. (a) Compute $T(e_1)$ and "
        f"$T(e_2)$ and the images of the four vertices of the unit square "
        f"$(0,0), (1,0), (1,1), (0,1)$. (b) By what factor does $T$ scale areas, "
        f"and why? (c) Which lines through the origin does $T$ map into themselves, "
        f"and by what factor on each?{_constraint_note(meta['constraint'])}"
    )
    hints = (
        "The columns of $A$ are exactly $T(e_1)$ and $T(e_2)$ — read them off, then use linearity for the other vertices.",
        "Area scaling is $|\\det A|$; the invariant lines are the spans of the eigenvectors.",
    )
    steps = (
        f"Columns of $A$: $T(e_1) = {fmt_vec(t1)}$, $T(e_2) = {fmt_vec(t2)}$. By linearity $T(1,1) = {fmt_vec(t1+t2)}$, and $T(0,0) = (0,0)$.",
        f"The unit square maps to the parallelogram with vertices {verts_latex}.",
        f"Its area is $|\\det[T(e_1)\\ T(e_2)]| = |\\det A| = {fmt(abs(det))}$ times the original area ($\\det A = {fmt(det)}$; the sign records orientation).",
        f"Eigenvectors $v_1 = {fmt_vec(v1)}$ and $v_2 = {fmt_vec(v2)}$ span the invariant lines; $T$ scales $v_1$ by ${fmt(lam1)}$ and $v_2$ by ${fmt(lam2)}$. Every other direction is sheared/rotated between them.",
    )
    answer = (
        f"$T(e_1) = {fmt_vec(t1)}$, $T(e_2) = {fmt_vec(t2)}$; unit-square vertices map to {verts_latex}; "
        f"area scale $|\\det A| = {fmt(abs(det))}$; invariant lines $\\mathrm{{span}}\\{{{fmt_vec(v1)}}}$ "
        f"(factor ${fmt(lam1)}$) and $\\mathrm{{span}}\\{{{fmt_vec(v2)}}}$ (factor ${fmt(lam2)}$)"
    )
    return statement, hints, steps, answer


def _build_recurrence_linear_system(s, meta):
    a_mat = s["A"]
    fixed = (a_mat - Matrix.eye(2)).nullspace()
    statement = (
        f"Consider the recurrence $x_{{n+1}} = A x_n$ with $A = {fmt_mat(a_mat)}$. "
        f"Find *all* fixed points — every $x$ with $A x = x$ — and say whether the "
        f"fixed-point set is a single point, a line, or all of $\\mathbb{{R}}^2$. "
        f"Justify with the rank of $A - I$.{_constraint_note(meta['constraint'])}"
    )
    hints = (
        "Fixed points are exactly the nullspace of $A - I$: solve the homogeneous system $(A - I)x = 0$, don't guess.",
        "The fixed set's dimension is $2 - \\mathrm{rank}(A - I)$; eigenvalue $1$ is precisely the obstruction to uniqueness.",
    )
    if not fixed:
        steps = (
            f"Form $A - I = {fmt_mat(a_mat - Matrix.eye(2))}$ and row-reduce: it has rank $2$, so $(A - I)x = 0$ forces $x = 0$.",
            "Equivalently, $1$ is not an eigenvalue of $A$, so $A - I$ is invertible and the only fixed point is the origin. Everywhere else the recurrence moves.",
        )
        answer = "Unique fixed point: $x = 0$ only"
    elif len(fixed) == 1:
        (basis,) = fixed
        steps = (
            f"Form $A - I = {fmt_mat(a_mat - Matrix.eye(2))}$ and row-reduce: rank $1$ with nullspace spanned by ${fmt_vec(basis)}$.",
            f"Check: $A{fmt_vec(basis)} = {fmt_vec(a_mat*basis)} = 1\\cdot{fmt_vec(basis)}$, so every scalar multiple is fixed.",
            "The fixed-point set is the line $\\mathrm{span}\\{" + fmt_vec(basis) + "\\}$ (eigenvalue $1$ direction); points off it move, approaching the line only if the other eigencoordinate decays.",
        )
        answer = f"Fixed points: the line $\\mathrm{{span}}\\{{{fmt_vec(basis)}}}$ (all scalar multiples), and no others"
    else:  # A == I — sampler can produce this only if both eigenvalues are 1; excluded (distinct λ), kept for safety
        steps = (f"$A - I = 0$, so every $x$ satisfies $Ax = x$.",)
        answer = "Every point of $\\mathbb{R}^2$ is fixed"
    return statement, hints, steps, answer


# --------------------------------------------------------------------------
# Pre-calculus: rational functions  f(x) = c·Π(x−rᵢ) / Π(x−sⱼ)
# Built in factored form so holes/poles/zeros/end-behaviour are exact.
# --------------------------------------------------------------------------

def _poly_from_roots(lead: Rational, roots: list[Rational]):
    expr = lead
    for r in roots:
        expr *= (X - r)
    return expr.expand()


def _root_counts(roots: list[Rational]) -> dict[Rational, int]:
    counts: dict[Rational, int] = {}
    for r in roots:
        counts[r] = counts.get(r, 0) + 1
    return counts


def _rational_features(s: dict[str, Any]) -> dict[str, Any]:
    lead = s["lead"]
    num_counts = _root_counts(s["num_roots"])
    den_counts = _root_counts(s["den_roots"])

    def remaining_value(root: Rational) -> Rational:
        """Limit of f at a common root, via the cancelled (remaining) factors."""
        num_val, den_val = lead, Rational(1)
        for r, cnt in num_counts.items():
            extra = cnt - den_counts.get(r, 0)
            if extra > 0:
                num_val *= (root - r) ** extra
        for r, cnt in den_counts.items():
            extra = cnt - num_counts.get(r, 0)
            if extra > 0:
                den_val *= (root - r) ** extra
        return num_val / den_val

    holes = [(r, remaining_value(r)) for r in sorted(set(num_counts) & set(den_counts))
             if num_counts[r] >= den_counts[r]]
    poles = sorted(r for r in den_counts if den_counts[r] > num_counts.get(r, 0))
    zeros = sorted(r for r in num_counts if num_counts[r] > den_counts.get(r, 0))
    return {
        "num_counts": num_counts,
        "den_counts": den_counts,
        "holes": holes,
        "poles": poles,
        "zeros": zeros,
        "excluded": sorted(den_counts),
        "deg_num": len(s["num_roots"]),
        "deg_den": len(s["den_roots"]),
    }


def _factored_latex(lead: Rational, num_roots, den_roots) -> str:
    def factors(roots) -> str:
        counts = _root_counts(list(roots))
        parts = []
        for r in sorted(counts):
            base = f"x" if r == 0 else (f"(x-{fmt(r)})" if r > 0 else f"(x+{fmt(-r)})")
            parts.append(base if counts[r] == 1 else f"{base}^{{{counts[r]}}}")
        return "".join(parts)

    num_part = factors(num_roots)
    den_part = factors(den_roots)
    top = f"{fmt(lead)}{num_part}" if lead != 1 else num_part
    if not den_part:
        return top or "1"
    if not num_part:
        return f"\\frac{{{top}}}{{{den_part}}}"
    return f"\\frac{{{top}}}{{{den_part}}}"


def _rational_satisfies(num_roots, den_roots, constraint: str) -> bool:
    nc, dc = _root_counts(num_roots), _root_counts(den_roots)
    if constraint == "none":
        return True
    if constraint == "has_hole":
        return any(dc[r] >= 1 and nc.get(r, 0) >= dc[r] for r in dc)
    if constraint == "has_vertical_asymptote":
        return any(dc[r] > nc.get(r, 0) for r in dc)
    if constraint == "horizontal_asymptote":
        return len(num_roots) >= 1 and len(num_roots) == len(den_roots)
    if constraint == "multiple_root":
        return any(v > 1 for v in nc.values()) or any(v > 1 for v in dc.values())
    return False


_RATIONAL_ROOT_POOLS = {
    1: [str(i) for i in range(-2, 3)],
    2: [str(i) for i in range(-3, 4)] + ["-3/2", "-1/2", "1/2", "3/2"],
    3: [str(i) for i in range(-4, 5)] + ["-5/2", "-3/2", "-1/2", "1/2", "3/2", "5/2",
                                        "-2/3", "-1/3", "1/3", "2/3"],
}


def _sample_rational(rng: random.Random, difficulty: int, constraint: str,
                     lens: str | None = None) -> dict[str, Any]:
    pool = [Rational(v) for v in _RATIONAL_ROOT_POOLS[difficulty]]
    lead_pool = [Rational(v) for v in
                 (["1", "-1", "2", "-2"] if difficulty == 1
                  else ["1", "-1", "2", "-2", "1/2", "-1/2", "3"])]
    for _ in range(800):
        if lens == "partial_fractions":
            # distinct denominator roots; numerator may repeat, share a hole
            # root, or match denominator degree (polynomial part) — the
            # builder cancels common factors and divides out any quotient.
            deg_den = rng.choice([2, 3] if difficulty > 1 else [2])
            if constraint == "horizontal_asymptote":
                deg_num = deg_den
            else:
                deg_num = max(1, deg_den - rng.choice([1, 1, 2]))
            if constraint == "multiple_root":
                deg_num = max(deg_num, 2)
            den_roots = rng.sample(pool, deg_den)
            rest = [r for r in pool if r not in den_roots]
            if constraint == "has_hole":
                hole = rng.choice(den_roots)
                num_roots = [hole] + [rng.choice(rest) for _ in range(deg_num - 1)]
                rng.shuffle(num_roots)
            elif constraint == "multiple_root" and deg_num >= 2:
                rep = rng.choice(rest)
                num_roots = [rep, rep] + [rng.choice(rest) for _ in range(deg_num - 2)]
            else:
                num_roots = [rng.choice(rest) for _ in range(deg_num)]
        else:
            deg_num = rng.choice([1, 2] if difficulty == 1 else [1, 2, 3])
            deg_den = rng.choice([0, 1, 2] if difficulty < 3 else [0, 1, 2, 3])
            if constraint == "horizontal_asymptote":
                deg_den = deg_num
            num_roots = [rng.choice(pool) for _ in range(deg_num)]
            den_roots = [rng.choice(pool) for _ in range(deg_den)]
        if not _rational_satisfies(num_roots, den_roots, constraint):
            continue
        if lens == "partial_fractions" and len(set(den_roots)) != len(den_roots):
            continue
        lead = rng.choice(lead_pool)
        sampled = {"lead": lead, "num_roots": num_roots, "den_roots": den_roots}
        feats = _rational_features(sampled)
        if lens == "limit_at_hole" and not feats["holes"]:
            continue
        regular = [r for r in pool if r not in feats["excluded"]]
        proj = {
            **sampled,
            "P": _poly_from_roots(lead, num_roots),
            "Q": _poly_from_roots(Rational(1), den_roots) if den_roots else Rational(1),
        }
        proj["features"] = feats
        if lens == "evaluation":
            points = [rng.choice(regular)]
            if feats["holes"]:
                points.append(feats["holes"][0][0])
            if feats["poles"]:
                points.append(feats["poles"][0])
            while len(points) < 2:
                points.append(rng.choice(regular))
            proj["eval_points"] = points[:3]
        else:
            proj["eval_points"] = [rng.choice(regular)]
        return proj
    raise GenerationError(f"could not sample rational function for constraint {constraint!r}")


def _rational_parameters(s: dict[str, Any]) -> dict[str, Any]:
    from sympy import Poly

    # expanded coefficients are a redundant representation: the oracle
    # cross-checks them against the factored form, so a tampered root is caught
    return {
        "lead": rat_str(s["lead"]),
        "num_roots": [rat_str(r) for r in s["num_roots"]],
        "den_roots": [rat_str(r) for r in s["den_roots"]],
        "eval_points": [rat_str(v) for v in s["eval_points"]],
        "num_coeffs": [rat_str(c) for c in Poly(s["P"], X).all_coeffs()],
        "den_coeffs": [rat_str(c) for c in Poly(s["Q"], X).all_coeffs()],
    }


def _rational_end_behaviour(s: dict[str, Any]) -> tuple[str, str]:
    """(steps sentence, answer fragment) for end behaviour."""
    feats = s["features"]
    dn, dd = feats["deg_num"], feats["deg_den"]
    if dn < dd:
        return (f"Degrees: numerator {dn} < denominator {dd}, so $f(x) \\to 0$ as $x \\to \\pm\\infty$ "
                f"(horizontal asymptote $y = 0$).",
                "horizontal asymptote $y=0$")
    if dn == dd:
        return (f"Degrees are equal ({dn} = {dd}), so $f(x) \\to$ the ratio of leading coefficients "
                f"$= {fmt(s['lead'])}$ as $x \\to \\pm\\infty$ (horizontal asymptote $y = {fmt(s['lead'])}$).",
                f"horizontal asymptote $y={fmt(s['lead'])}$")
    if dn == dd + 1:
        from sympy import div
        quotient, _remainder = div(s["P"], s["Q"], X)
        q_latex = latex(quotient.expand())
        return (f"Numerator degree exceeds denominator by $1$ ({dn} vs {dd}): long division gives "
                f"$f(x) = {q_latex} + \\frac{{\\text{{remainder}}}}{{Q(x)}}$, so the slant asymptote is $y = {q_latex}$.",
                f"slant asymptote $y={q_latex}$")
    return (f"Numerator degree exceeds denominator by {dn - dd} ({dn} vs {dd}), so $|f(x)| \\to \\infty$ "
            f"at both ends (signs set by the leading coefficient ${fmt(s['lead'])}$ and the end).",
            "no horizontal/slant asymptote; $|f|\\to\\infty$ at both ends")


def _build_rational_graph(s, meta):
    feats = s["features"]
    excl = feats["excluded"]
    domain = ("all real $x$" if not excl else
              "$\\mathbb{R}$ except $" + ", ".join(fmt(r) for r in excl) + "$")
    holes_txt = ("none" if not feats["holes"] else
                 "; ".join(f"hole at $({fmt(r)}, {fmt(y)})$" for r, y in feats["holes"]))
    poles_txt = ("none" if not feats["poles"] else
                 "; ".join(f"vertical asymptote $x = {fmt(r)}$" for r in feats["poles"]))
    zeros_txt = ("none" if not feats["zeros"] else
                 ", ".join(fmt(r) for r in feats["zeros"]))
    y_int = ("undefined ($x=0$ is excluded from the domain)"
             if any(r == 0 for r in excl) else fmt(s["P"].subs(X, 0) / s["Q"].subs(X, 0)))
    end_step, end_answer = _rational_end_behaviour(s)
    statement = (
        f"Let $f(x) = {_factored_latex(s['lead'], s['num_roots'], s['den_roots'])} "
        f"(factored form; expanded: $f(x) = {latex(s['P'] / s['Q'])}$). Analyse the graph: "
        f"state the domain, any holes and vertical asymptotes, $x$-intercepts, the $y$-intercept, "
        f"and the end behaviour.{_constraint_note(meta['constraint'])}"
    )
    hints = (
        "Factor-and-classify: at each denominator root compare numerator and denominator multiplicities — equal-or-greater numerator multiplicity means a hole, greater denominator multiplicity means a pole.",
        "End behaviour is a degree contest: compare numerator and denominator degrees before computing anything.",
    )
    steps = (
        f"Domain: denominator roots are {', '.join(fmt(r) for r in excl) if excl else 'none'} (they stay excluded even where a factor cancels), so the domain is {domain}.",
        f"Holes (common roots where the factor cancels completely): {holes_txt}. Poles: {poles_txt}.",
        f"$x$-intercepts are the numerator roots that survive cancellation: {zeros_txt}. $y$-intercept: $f(0) = {y_int}$.",
        end_step,
    )
    answer = (f"domain {domain}; holes: {holes_txt}; poles: {poles_txt}; "
              f"$x$-intercepts at {zeros_txt}; $f(0) = {y_int}$; {end_answer}")
    return statement, hints, steps, answer


def _interval_label(lo, hi) -> str:
    left = "-\\infty" if lo is None else fmt(lo)
    right = "\\infty" if hi is None else fmt(hi)
    return f"({left}, {right})"


def _build_rational_sign_chart(s, meta):
    feats = s["features"]
    crit = sorted(set(s["num_roots"]) | set(s["den_roots"]))
    bounds = [None] + crit + [None]
    intervals = []
    for lo, hi in zip(bounds[:-1], bounds[1:]):
        if lo is None and hi is None:
            sample = Rational(0)
        elif lo is None:
            sample = hi - 1
        elif hi is None:
            sample = lo + 1
        else:
            sample = (lo + hi) / 2
        value = s["P"].subs(X, sample) / s["Q"].subs(X, sample)
        intervals.append((_interval_label(lo, hi), sample, value))
    pos = [label for label, _smp, v in intervals if v > 0]
    neg = [label for label, _smp, v in intervals if v < 0]
    statement = (
        f"Let $f(x) = {_factored_latex(s['lead'], s['num_roots'], s['den_roots'])}$. "
        f"Using a sign chart (test one point in each interval between consecutive "
        f"zeros/poles), determine exactly where $f(x) > 0$ and where $f(x) < 0$. "
        f"Points where $f$ is undefined belong to neither set.{_constraint_note(meta['constraint'])}"
    )
    hints = (
        "The only places the sign can change are the real zeros and poles — list them all first, then test one point per interval.",
        "A repeated (even-multiplicity) root does not flip the sign; your test points will show that.",
    )
    steps = tuple(
        [f"Critical points (zeros and poles): {', '.join(fmt(r) for r in crit) if crit else 'none — the sign is constant'}."]
        + [f"On ${label}$ test $x = {fmt(smp)}$: $f({fmt(smp)}) = {fmt(v)}$ ({'positive' if v > 0 else 'negative'})."
           for label, smp, v in intervals]
    )
    answer = (f"$f(x) > 0$ on ${' \\cup '.join(pos) if pos else '\\emptyset'}$; "
              f"$f(x) < 0$ on ${' \\cup '.join(neg) if neg else '\\emptyset'}$")
    return statement, hints, steps, answer


def _build_rational_partial_fractions(s, meta):
    from sympy import div

    # work with the simplified function: cancel common numerator/denominator
    # factors (holes), then divide out any polynomial quotient
    nc, dc = _root_counts(s["num_roots"]), _root_counts(s["den_roots"])
    simp_num = [r for r in sorted(nc) for _ in range(max(nc[r] - dc.get(r, 0), 0))]
    simp_den = [r for r in sorted(dc) for _ in range(max(dc[r] - nc.get(r, 0), 0))]
    p_simp = _poly_from_roots(s["lead"], simp_num) if simp_num else Rational(0)
    q_simp = _poly_from_roots(Rational(1), simp_den) if simp_den else Rational(1)
    quotient, remainder = div(p_simp, q_simp, X)
    common = sorted(set(nc) & set(dc))
    roots = sorted(set(simp_den))
    coeffs = []
    for r in roots:
        denom = Rational(1)
        for other in roots:
            if other != r:
                denom *= (r - other)
        coeffs.append(remainder.subs(X, r) / denom)

    def term(a: Rational, r: Rational) -> str:
        den = "x" if r == 0 else (f"x-{fmt(r)}" if r > 0 else f"x+{fmt(-r)}")
        return f"\\frac{{{fmt(abs(a))}}}{{{den}}}"

    pieces: list[str] = []
    if quotient != 0:
        pieces.append(latex(quotient.expand()))
    for a, r in zip(coeffs, roots):
        if a == 0:
            continue
        body = term(a, r)
        if not pieces:
            pieces.append(body if a >= 0 else f"-{body}")
        else:
            pieces.append(f"+ {body}" if a >= 0 else f"- {body}")
    decomp = " ".join(pieces) if pieces else "0"
    statement = (
        f"Find the partial-fraction decomposition of $f(x) = {latex(s['P'] / s['Q'])}$ "
        f"(include a polynomial part if the fraction is improper, and simplify any "
        f"cancelling factors first — the identity is required wherever $f$ is defined)."
        f"{_constraint_note(meta['constraint'])}"
    )
    hints = (
        "Cover-up method: set $x$ equal to a denominator root; every term but one vanishes, leaving that coefficient.",
        "For a root $r$, the coefficient is $P(r)\\,/\\,Q'(r)$ where $Q$ is the (monic) denominator — equivalently $P(r)$ divided by the product of $(r - r_j)$ over the other roots.",
    )
    opening: list[str] = []
    if common:
        opening.append(
            f"Cancel the common factor(s) at $x = {', '.join(fmt(r) for r in common)}$ "
            f"(removable hole(s) of the original function): where defined, "
            f"$f(x) = {latex(p_simp / q_simp)}$."
        )
    opening.append(
        f"Simplified denominator roots (distinct): {', '.join(fmt(r) for r in roots)}."
    )
    if quotient != 0:
        opening.append(
            f"Divide numerator by denominator: polynomial part $= {latex(quotient.expand())}$ "
            f"with a proper remainder fraction to decompose."
        )
    else:
        opening.append("The simplified fraction is proper, so no polynomial part is needed.")
    steps = tuple(
        opening
        + [f"Cover-up at $x = {fmt(r)}$: coefficient $= R({fmt(r)}) / \\prod_{{j\\ne i}}({fmt(r)}-r_j) = {fmt(a)}$, where $R$ is the remainder numerator after division."
           for r, a in zip(roots, coeffs) if a != 0]
        + [f"Assemble (and verify over a common denominator): $f(x) = {decomp}$ where defined."]
    )
    answer = f"$f(x) = {decomp}$"
    return statement, hints, steps, answer


def _build_rational_evaluation(s, meta):
    feats = s["features"]
    holes = {r: y for r, y in feats["holes"]}
    poles = set(feats["poles"])
    excl = set(feats["excluded"])
    points = s["eval_points"]
    results = []
    steps = [f"Use the factored form $f(x) = {_factored_latex(s['lead'], s['num_roots'], s['den_roots'])}$ — the domain excludes $x \\in \\{{{', '.join(fmt(r) for r in feats['excluded']) if feats['excluded'] else 'nothing'}\\}}$."]
    for pt in points:
        if pt in holes:
            results.append(f"f({fmt(pt)})$ is undefined (hole; limit ${fmt(holes[pt])}$)")
            steps.append(f"At $x = {fmt(pt)}$ numerator and denominator are both $0$: a removable hole. $f$ is undefined there; the simplified limit is ${fmt(holes[pt])}$, which is not the function value.")
        elif pt in poles or pt in excl:
            results.append(f"f({fmt(pt)})$ is undefined (vertical asymptote)")
            steps.append(f"At $x = {fmt(pt)}$ the denominator vanishes but the numerator does not fully cancel: vertical asymptote, $f$ undefined.")
        else:
            value = s["P"].subs(X, pt) / s["Q"].subs(X, pt)
            results.append(f"f({fmt(pt)}) = {fmt(value)}")
            steps.append(f"$f({fmt(pt)}) = {fmt(s['P'].subs(X, pt))} / {fmt(s['Q'].subs(X, pt))} = {fmt(value)}$.")
    statement = (
        f"Let $f(x) = {_factored_latex(s['lead'], s['num_roots'], s['den_roots'])}$. "
        f"Evaluate $f$ at each of $x = {', '.join(fmt(p) for p in points)}$, stating "
        f"'undefined' (with the reason) wherever the function has no value."
        f"{_constraint_note(meta['constraint'])}"
    )
    hints = (
        "Cancel common factors on paper first — but a cancelled point is still not in the domain of the original function.",
        "Substitute into the factored form: a zero of the denominator (after considering cancellation) decides undefined vs computable.",
    )
    answer = "; ".join(results)
    return statement, hints, tuple(steps), answer


# --------------------------------------------------------------------------
# Pre-calculus: exponentials  f(x) = a·b^(x−h) + d   (b > 0, b ≠ 1, exact)
# --------------------------------------------------------------------------

def _exp_value(s: dict[str, Any], xval: Rational) -> Rational:
    return s["a"] * s["b"] ** (xval - s["h"]) + s["d"]


def _sample_exp_log(rng: random.Random, difficulty: int, constraint: str,
                    lens: str | None = None) -> dict[str, Any]:
    a_pool = [Rational(v) for v in
              (["1", "-1", "2", "-2", "3"] if difficulty == 1
               else ["1", "-1", "2", "-2", "3", "-3", "1/2", "-1/2"])]
    if constraint == "growing":
        b_pool = [Rational(v) for v in ["2", "3", "4"]]
    elif constraint == "decaying":
        b_pool = [Rational(v) for v in ["1/2", "1/3", "1/4"]]
    else:
        b_pool = [Rational(v) for v in ["2", "3", "4", "1/2", "1/3", "1/4"]]
    if difficulty == 3 and constraint == "none":
        b_pool += [Rational(10), Rational(1, 10)]
    d_pool = [Rational(v) for v in
              ["-3", "-2", "-1", "-1/2", "0", "1/2", "1", "2", "3"]]
    h_range = range(-2, 3) if difficulty < 3 else range(-3, 4)
    for _ in range(300):
        a = rng.choice(a_pool)
        b = rng.choice(b_pool)
        h = Rational(rng.choice(list(h_range)))
        d = rng.choice(d_pool)
        if constraint == "vertical_shift" and d == 0:
            continue
        if constraint == "has_x_intercept":
            t = rng.choice([-2, -1, 0, 1, 2])
            d = -a * b ** t
        offsets = rng.sample([-2, -1, 0, 1, 2], 2)
        eval_points = [h + off for off in offsets]
        eq_x0 = h + rng.choice([-2, -1, 0, 1, 2])
        sampled = {"a": a, "b": b, "h": h, "d": d,
                   "eval_points": eval_points, "equation_x0": eq_x0}
        sampled["equation_c"] = _exp_value(sampled, eq_x0)
        sampled["expr"] = a * b ** (X - h) + d
        return sampled
    raise GenerationError(f"could not sample exponential for constraint {constraint!r}")


def _exp_parameters(s: dict[str, Any]) -> dict[str, Any]:
    return {
        "a": rat_str(s["a"]), "b": rat_str(s["b"]),
        "h": rat_str(s["h"]), "d": rat_str(s["d"]),
        "eval_points": [rat_str(v) for v in s["eval_points"]],
        "eval_values": [rat_str(_exp_value(s, v)) for v in s["eval_points"]],
        "equation_x0": rat_str(s["equation_x0"]),
        "equation_c": rat_str(s["equation_c"]),
    }


def _exp_range_text(s: dict[str, Any]) -> str:
    if s["a"] > 0:
        return f"$({fmt(s['d'])}, \\infty)$"
    return f"$(-\\infty, {fmt(s['d'])})$"


def _build_exp_graph(s, meta):
    increasing = (s["a"] > 0) == (s["b"] > 1)
    rhs = -s["d"] / s["a"]
    if rhs > 0:
        xint_latex = latex(s["h"] + log(rhs, s["b"]))
        xint_txt = f"$x = {xint_latex}$ (solve $a\\,b^{{x-h}} = -d$; the value is exact in logarithm form unless the right side is a power of the base)"
        xint_answer = f"$x$-intercept at $x = {xint_latex}$"
    else:
        xint_txt = "none — the range does not contain $0$"
        xint_answer = "no $x$-intercept"
    statement = (
        f"Let $f(x) = {latex(s['expr'])}$. Analyse the graph: domain, range, "
        f"horizontal asymptote, $y$-intercept, $x$-intercept(s), and whether $f$ is "
        f"increasing or decreasing.{_constraint_note(meta['constraint'])}"
    )
    hints = (
        f"The exponential part $b^{{x-h}}$ is always positive (base ${fmt(s['b'])}$), so the graph lives on one side of $y = {fmt(s['d'])}$ — which side is set by the sign of $a = {fmt(s['a'])}$.",
        "As $x \\to -\\infty$ the exponential dies to $0$; as $x \\to +\\infty$ it dominates. The $y$-intercept is just $f(0)$.",
    )
    steps = (
        f"Domain: all real $x$ (an exponential is defined everywhere). Range: the exponential part is positive, multiplied by $a = {fmt(s['a'])}$, then shifted by $d = {fmt(s['d'])}$: range {_exp_range_text(s)}.",
        f"Horizontal asymptote $y = {fmt(s['d'])}$ as $x \\to -\\infty$ (the exponential term tends to $0$).",
        f"$y$-intercept: $f(0) = {fmt(_exp_value(s, Rational(0)))}$.",
        f"$x$-intercept: {xint_txt}.",
        f"Monotonicity: {'increasing' if increasing else 'decreasing'} (sign of $a$ {'matches' if increasing else 'opposes'} the growth of the base ${fmt(s['b'])}$).",
    )
    answer = (f"domain $\\mathbb{{R}}$; range {_exp_range_text(s)}; horizontal asymptote "
              f"$y={fmt(s['d'])}$; $y$-intercept {fmt(_exp_value(s, Rational(0)))}; "
              f"{xint_answer}; {'increasing' if increasing else 'decreasing'}")
    return statement, hints, steps, answer


def _build_exp_equation(s, meta):
    a, b, h, d = s["a"], s["b"], s["h"], s["d"]
    c, x0 = s["equation_c"], s["equation_x0"]
    t = x0 - h
    rhs = (c - d) / a
    statement = (
        f"Solve ${latex(s['expr'])} = {fmt(c)}$ exactly for $x$. "
        f"Give the unique solution and justify uniqueness."
        f"{_constraint_note(meta['constraint'])}"
    )
    hints = (
        "Isolate the exponential first: get $b^{x-h}$ alone on one side, then take $\\log_b$ of both sides.",
        f"The right side simplifies to a power of ${fmt(b)}$ — spot which power, and injectivity of the exponential does the rest.",
    )
    steps = (
        f"Isolate: ${fmt(a)} \\cdot {fmt(b)}^{{x-({fmt(h)})}} = {fmt(c - d)}$, so ${fmt(b)}^{{x-({fmt(h)})}} = {fmt(rhs)}$.",
        f"The right side is ${fmt(b)}^{{{rat_str(t)}}}$ (a ${fmt(b)}$-power). By injectivity of $x \\mapsto {fmt(b)}^x$, the exponents must agree: $x - ({fmt(h)}) = {rat_str(t)}$.",
        f"Hence $x = {fmt(x0)}$. Uniqueness: the difference $f(x) - {fmt(c)}$ is strictly monotonic in its exponential part, so at most one solution exists — and this one checks.",
    )
    answer = f"$x = {fmt(x0)}$ (unique solution)"
    return statement, hints, steps, answer


def _build_exp_inverse(s, meta):
    a, b, h, d = s["a"], s["b"], s["h"], s["d"]
    inv_expr = h + log((X - d) / a, b)
    arg = f"x-({fmt(d)})" if a == 1 else f"\\frac{{x-({fmt(d)})}}{{{fmt(a)}}}"
    prefix = "" if h == 0 else (f"{fmt(h)} + " if h > 0 else f"{fmt(h)} + ")
    if h < 0:
        prefix = f"- {fmt(-h)} + "
    inv_latex = f"{prefix}\\log_{{{fmt(b)}}}\\left({arg}\\right)"
    statement = (
        f"Let $f(x) = {latex(s['expr'])}$. Find a formula for the inverse function "
        f"$f^{{-1}}(x)$ and state its domain and range."
        f"{_constraint_note(meta['constraint'])}"
    )
    hints = (
        "Swap $x$ and $y$, then solve for $y$: undo the vertical shift, undo the coefficient, then undo the exponential with a logarithm.",
        f"Taking $\\log_{{{fmt(b)}}}$ of both sides is the undoing step for base ${fmt(b)}$.",
    )
    steps = (
        f"Write $y = {latex(s['expr'])}$. Swap: $x = {fmt(a)} \\cdot {fmt(b)}^{{y-({fmt(h)})}} + ({fmt(d)})$ (with the same $a, b, h, d$).",
        f"Isolate the exponential: ${fmt(b)}^{{y-({fmt(h)})}} = \\frac{{x - ({fmt(d)})}}{{{fmt(a)}}}$.",
        f"Take $\\log_{{{fmt(b)}}}$: $y - ({fmt(h)}) = \\log_{{{fmt(b)}}} \\frac{{x - ({fmt(d)})}}{{{fmt(a)}}}$, so "
        f"$f^{{-1}}(x) = {inv_latex}$.",
        f"Domain of $f^{{-1}}$ = range of $f$ = {_exp_range_text(s)}; range of $f^{{-1}}$ = domain of $f$ = all real numbers.",
    )
    answer = f"$f^{{-1}}(x) = {inv_latex}$; domain {_exp_range_text(s)}, range $\\mathbb{{R}}$"
    return statement, hints, steps, answer


def _build_exp_growth(s, meta):
    b = s["b"]
    growing = b > 1
    target = Rational(2) if growing else Rational(1, 2)
    delta = log(target) / log(b)
    pct = (b - 1) * 100 if growing else (1 - b) * 100
    kind = "doubles" if growing else "halves"
    pct_kind = "increase" if growing else "decrease"
    statement = (
        f"For $f(x) = {latex(s['expr'])}$, consider its exponential part "
        f"${fmt(s['a'])} \\cdot {fmt(b)}^{{x-({fmt(s['h'])})}}$. (a) By what factor does "
        f"it multiply for each increase of $x$ by $1$ (equivalently, what is the "
        f"percentage {pct_kind} per unit)? (b) After how long does it {kind}? Give "
        f"an exact value and a decimal approximation.{_constraint_note(meta['constraint'])}"
    )
    hints = (
        "Each step in $x$ multiplies the exponential by the base — read the factor off directly.",
        f"For part (b) solve ${fmt(b)}^{{\\Delta}} = {fmt(target)}$ by taking natural logs: $\\Delta = \\ln({fmt(target)}) / \\ln({fmt(b)})$.",
    )
    steps = (
        f"Per unit $x$: the exponential part is multiplied by the base ${fmt(b)}$ — a {pct_kind} of ${fmt(pct)}\\%$ per unit.",
        f"{'Doubling' if growing else 'Halving'} time $\\Delta$ solves ${fmt(b)}^{{\\Delta}} = {fmt(target)}$.",
        f"Take logs: $\\Delta = \\frac{{\\ln {fmt(target)}}}{{\\ln {fmt(b)}}} = {latex(delta)} \\approx {float(delta.evalf()):.4f}$.",
    )
    answer = (f"factor ${fmt(b)}$ per unit (${fmt(pct)}\\%$ {pct_kind}); "
              f"{kind} after $\\Delta = {latex(delta)} \\approx {float(delta.evalf()):.4f}$ units")
    return statement, hints, steps, answer


# --------------------------------------------------------------------------
# Pre-calculus: sinusoids  f(x) = A·trig(Bx + φπ) + D   (φ, x measured in π units)
# --------------------------------------------------------------------------

_SIN_SPECIALS = [  # (sin value, arcsin in π units)
    (Rational(-1), Rational(-1, 2)),
    (-sqrt(2) / 2, Rational(-1, 4)),
    (Rational(-1, 2), Rational(-1, 6)),
    (Rational(0), Rational(0)),
    (Rational(1, 2), Rational(1, 6)),
    (sqrt(2) / 2, Rational(1, 4)),
    (Rational(1), Rational(1, 2)),
]
_COS_SPECIALS = [  # (cos value, arccos in π units)
    (Rational(1), Rational(0)),
    (sqrt(2) / 2, Rational(1, 4)),
    (Rational(1, 2), Rational(1, 3)),
    (Rational(0), Rational(1, 2)),
    (Rational(-1, 2), Rational(2, 3)),
    (-sqrt(2) / 2, Rational(3, 4)),
    (Rational(-1), Rational(1)),
]
_SPECIAL_ARGS = [Rational(v) for v in
                 ["-5/6", "-2/3", "-1/2", "-1/3", "-1/4", "-1/6", "0", "1/6", "1/4",
                  "1/3", "1/2", "2/3", "5/6", "1", "7/6", "4/3", "3/2", "5/3", "2"]]


def _trig_fn(form: str):
    if form == "sin":
        return sin
    if form == "tan":
        return tan
    return cos


def _trig_expr(s: dict[str, Any]):
    return s["a"] * _trig_fn(s["form"])(s["b_freq"] * X + s["phi"] * pi) + s["d"]


def _trig_equation_solutions(form: str, s_expr, b_freq: Rational,
                             phi: Rational) -> list[Rational]:
    """All x/π coefficients in [0, 2) solving trig(Bx + φπ) = s_expr (special s)."""
    table = _SIN_SPECIALS if form == "sin" else _COS_SPECIALS
    alpha = None
    for value, angle in table:
        if (value - s_expr).simplify() == 0:
            alpha = angle
            break
    if alpha is None:
        raise GenerationError(f"no special-angle table entry for {s_expr}")
    bases = [alpha, 1 - alpha] if form == "sin" else [alpha, -alpha]
    sols = set()
    for base in bases:
        for k in range(-12, 13):
            xc = (base + 2 * k - phi) / b_freq
            if 0 <= xc < 2:
                sols.add(xc)
    return sorted(sols)


def _sample_trig(rng: random.Random, difficulty: int, constraint: str,
                 lens: str | None = None) -> dict[str, Any]:
    a_pool = [Rational(v) for v in
              (["1", "-1", "2", "-2"] if difficulty == 1
               else ["1", "-1", "2", "-2", "3", "-3", "1/2", "-1/2"])]
    if lens == "equation":
        b_pool = [Rational(v) for v in ["1", "2", "3"]]
    elif difficulty == 1:
        b_pool = [Rational(v) for v in ["1", "2"]]
    else:
        b_pool = [Rational(v) for v in ["1", "2", "3", "1/2", "3/2"]]
    phi_pool = [Rational(v) for v in
                ["-2/3", "-1/2", "-1/3", "-1/4", "-1/6", "0", "1/6", "1/4", "1/3", "1/2", "2/3"]]
    d_pool = [Rational(v) for v in ["-3", "-2", "-1", "-1/2", "0", "1/2", "1", "2", "3"]]
    for _ in range(400):
        if lens == "tangent_graph":
            form = "tan"
        elif lens in ("modeling", "identity"):
            form = "sin"
        else:
            form = rng.choice(["sin", "cos"])
        a = rng.choice([v for v in a_pool if v > 0] if lens == "modeling" else a_pool)
        b = rng.choice(b_pool)
        phi = rng.choice(phi_pool)
        d = rng.choice(d_pool)
        if constraint == "touches_x_axis":
            d = rng.choice([abs(a), -abs(a)])
        if constraint == "has_phase_shift" and phi == 0:
            continue
        if constraint == "integer_frequency" and b.q != 1:
            continue
        if constraint == "amplitude_gt_1" and abs(a) <= 1:
            continue
        sampled: dict[str, Any] = {
            "a": a, "b_freq": b, "phi": phi, "d": d, "form": form,
            "eval_coeffs": [], "target_s": None, "context": "",
            "identity_template": None,
        }
        if lens == "identity":
            sampled["identity_template"] = rng.choice(
                ["pythagorean", "quotient_tan", "double_sin", "cos_double", "quotient_sin"])
        # evaluation points: choose special *arguments*, solve back for x
        eval_coeffs = []
        for arg in rng.sample(_SPECIAL_ARGS, 2):
            if form == "tan" and (arg * 2) % 2 == 1:
                continue  # tan poles at odd multiples of π/2
            xc = (arg - phi) / b
            if -1 <= xc <= 2:
                eval_coeffs.append(xc)
        if lens == "evaluation" and len(eval_coeffs) < 2:
            continue
        if eval_coeffs:
            sampled["eval_coeffs"] = eval_coeffs
        elif form == "tan":
            sampled["eval_coeffs"] = [-phi / b]  # argument 0: tan = 0, always safe
        else:
            sampled["eval_coeffs"] = [Rational(0)]
        if lens == "equation":
            table = _SIN_SPECIALS if form == "sin" else _COS_SPECIALS
            sampled["target_s"] = rng.choice(table)[0]
        if lens == "modeling":
            sampled["context"] = rng.choice(["tide", "temperature"])
        sampled["expr"] = _trig_expr(sampled)
        return sampled
    raise GenerationError(f"could not sample trig function for constraint {constraint!r}")


def _trig_parameters(s: dict[str, Any]) -> dict[str, Any]:
    params = {
        "a": rat_str(s["a"]), "b_freq": rat_str(s["b_freq"]),
        "phi": rat_str(s["phi"]), "d": rat_str(s["d"]),
        "form": s["form"],
        "eval_coeffs": [rat_str(v) for v in s["eval_coeffs"]],
        "eval_values": [str(s["expr"].subs(X, v * pi).simplify()) for v in s["eval_coeffs"]],
        "target_s": (None if s["target_s"] is None else str(s["target_s"])),
        "target_y": (None if s["target_s"] is None else str(s["d"] + s["a"] * s["target_s"])),
        "context": s["context"],
    }
    if s.get("identity_template") is not None:
        params["identity_template"] = s["identity_template"]
    return params


def _period_coeff_latex(b_freq: Rational) -> str:
    coeff = Rational(2) / b_freq
    return "2\\pi" if coeff == 2 else f"{fmt(coeff)}\\pi"


def _build_trig_graph(s, meta):
    a, b, phi, d = s["a"], s["b_freq"], s["phi"], s["d"]
    phase_coeff = -phi / b
    phase_txt = ("no phase shift ($\\phi = 0$)" if phi == 0 else
                 f"phase shift of ${fmt(phase_coeff)}\\pi$ (the graph is shifted "
                 f"{'right' if phase_coeff > 0 else 'left'} by ${fmt(abs(phase_coeff))}\\pi$)")
    statement = (
        f"Let $f(x) = {latex(s['expr'])}$. Analyse the graph: amplitude, period, "
        f"midline, range, maximum and minimum values, and phase shift."
        f"{_constraint_note(meta['constraint'])}"
    )
    hints = (
        "|A| is the amplitude; the period is $2\\pi/B$; the midline is $y = D$. Read each parameter straight off the formula, then assemble range/max/min.",
        "Phase shift: solve $Bx + \\phi\\pi = 0$ for $x$ — that $x$ (a multiple of $\\pi$) is the shift.",
    )
    steps = (
        f"Amplitude $= |A| = {fmt(abs(a))}$; midline $y = {fmt(d)}$; maximum value ${fmt(d + abs(a))}$, minimum value ${fmt(d - abs(a))}$.",
        f"Period $= 2\\pi/B = {_period_coeff_latex(b)}$, with $B = {fmt(b)}$.",
        f"Range: $[{fmt(d - abs(a))},\\ {fmt(d + abs(a))}]$ (domain: all real $x$).",
        f"Phase shift: $Bx + \\phi\\pi = 0$ gives $x = {fmt(phase_coeff)}\\pi$ — {phase_txt}.",
    )
    answer = (f"amplitude ${fmt(abs(a))}$; period ${_period_coeff_latex(b)}$; midline $y={fmt(d)}$; "
              f"range $[{fmt(d-abs(a))}, {fmt(d+abs(a))}]$; max ${fmt(d+abs(a))}$, min ${fmt(d-abs(a))}$; "
              f"phase shift ${fmt(phase_coeff)}\\pi$")
    return statement, hints, steps, answer


def _build_trig_evaluation(s, meta):
    fn = _trig_fn(s["form"])
    coeffs = s["eval_coeffs"]
    step_list = []
    results = []
    for xc in coeffs:
        arg = s["b_freq"] * xc + s["phi"]
        trig_val = fn(arg * pi)
        value = (s["a"] * trig_val + s["d"])
        value = value.simplify() if hasattr(value, "simplify") else value
        x_latex = "0" if xc == 0 else f"{fmt(xc)}\\pi"
        step_list.append(
            f"At $x = {x_latex}$ the argument is ${fmt(s['b_freq'])}({fmt(xc)})\\pi + ({fmt(s['phi'])})\\pi = {fmt(arg)}\\pi$, "
            f"where {s['form']} takes the special value ${latex(trig_val)}$."
        )
        step_list.append(f"So $f({x_latex}) = {fmt(s['a'])} \\cdot {latex(trig_val)} + ({fmt(s['d'])}) = {latex(value)}$.")
        results.append(f"$f({x_latex}) = {latex(value)}$")
    statement = (
        f"Let $f(x) = {latex(s['expr'])}$. Evaluate $f$ exactly at "
        f"$x = {', '.join('$0$' if c == 0 else f'${fmt(c)}\\pi$' for c in coeffs)}$, "
        f"using special-angle values (no calculator approximations)."
        f"{_constraint_note(meta['constraint'])}"
    )
    hints = (
        "First simplify the argument $Bx + \\phi\\pi$ to a multiple of $\\pi$ with denominator $6$, $4$ or $3$ — a special angle.",
        "Special values: $\\sin(\\pi/6) = 1/2$, $\\cos(\\pi/3) = 1/2$, $\\sin(\\pi/4) = \\cos(\\pi/4) = \\sqrt{2}/2$, and quadrant symmetries get the rest.",
    )
    steps = tuple(
        [f"Write each $x$ as a multiple of $\\pi$ and compute the argument $B x + \\phi\\pi$."]
        + step_list
    )
    answer = "; ".join(results)
    return statement, hints, steps, answer


def _build_trig_equation(s, meta):
    a, b, phi, d = s["a"], s["b_freq"], s["phi"], s["d"]
    s_val = s["target_s"]
    target_y = d + a * s_val
    sols = _trig_equation_solutions(s["form"], s_val, b, phi)
    fam_txt = (f"$\\theta = \\alpha + 2k\\pi$ or $\\theta = \\pi - \\alpha + 2k\\pi$"
               if s["form"] == "sin" else
               f"$\\theta = \\pm\\alpha + 2k\\pi$")
    sol_txt = ", ".join("0" if c == 0 else f"{fmt(c)}\\pi" for c in sols)
    statement = (
        f"Solve ${latex(s['expr'])} = {latex(target_y)}$ for $x$ in the interval "
        f"$[0, 2\\pi)$. Find *all* solutions in the interval."
        f"{_constraint_note(meta['constraint'])}"
    )
    hints = (
        f"Isolate the trig function first: it must equal the special value ${latex(s_val)}$. Then use the general solution families, not just the obvious angle.",
        f"Set $\\theta = {fmt(b)}x + ({fmt(phi)})\\pi$. Solutions come in families {fam_txt} — intersect them with $[0, 2\\pi)$ in $x$.",
    )
    steps = (
        f"Isolate: ${s['form']}\\theta = {latex(s_val)}$ where $\\theta = {fmt(b)}x + ({fmt(phi)})\\pi$ (divide by $A = {fmt(a)}$, subtract $D = {fmt(d)}$).",
        f"General solutions for $\\theta$: {fam_txt} for integer $k$, with $\\alpha$ the special angle whose {s['form']} is ${latex(s_val)}$.",
        f"Solve each family for $x = (\\theta - ({fmt(phi)})\\pi)/{fmt(b)}$ and keep values with $x/\\pi \\in [0, 2)$: $x \\in \\{{{sol_txt}\\}}$.",
        "Endpoints: $x = 2\\pi$ is excluded (same point as $0$ on the circle), so no solution is missed or double-counted.",
    )
    answer = f"$x \\in \\{{{sol_txt}\\}}$"
    return statement, hints, steps, answer


def _build_trig_modeling(s, meta):
    a, b, phi, d = s["a"], s["b_freq"], s["phi"], s["d"]
    phase_coeff = -phi / b
    period_latex = _period_coeff_latex(b)
    context = s["context"] or "sinusoidal quantity"
    subject = ("the height (in metres) of a tide after $x$ hours" if context == "tide"
               else "a temperature (in degrees) after $x$ time units")
    statement = (
        f"A sinusoidal model describes {subject}. Its maximum value is "
        f"${fmt(d + a)}$, its minimum value is ${fmt(d - a)}$, its period is "
        f"${period_latex}$, and its graph is phase-shifted so that the underlying "
        f"sine curve satisfies $\\sin(Bx + \\phi\\pi)$ with phase-shift "
        f"${fmt(phase_coeff)}\\pi$. Write the model as $f(x) = D + A\\sin(Bx + \\phi\\pi)$ "
        f"with $A > 0$, determining $A, B, \\phi, D$."
        f"{_constraint_note(meta['constraint'])}"
    )
    hints = (
        "Midline $D$ is the average of max and min; amplitude $A$ is half their difference.",
        "Period $2\\pi/B$ fixes $B$; the phase shift $x_s$ fixes $\\phi = -B x_s / \\pi$ in $\\pi$ units.",
    )
    steps = (
        f"Midline: $D = ({fmt(d + a)} + ({fmt(d - a)}))/2 = {fmt(d)}$. Amplitude: $A = ({fmt(d + a)} - ({fmt(d - a)}))/2 = {fmt(a)}$.",
        f"Period ${period_latex} = 2\\pi/B$ gives $B = {fmt(b)}$.",
        f"Phase shift ${fmt(phase_coeff)}\\pi$ means $-\\phi\\pi/B = {fmt(phase_coeff)}\\pi$, so $\\phi = {fmt(phi)}$.",
        f"Assemble: $f(x) = {latex(s['expr'])}$.",
    )
    answer = f"$f(x) = {latex(s['expr'])}$ (with $A={fmt(a)}$, $B={fmt(b)}$, $\\phi={fmt(phi)}$, $D={fmt(d)}$)"
    return statement, hints, steps, answer


# --------------------------------------------------------------------------
# Pre-calculus: sequences & series (arithmetic / geometric, indices from n=1)
# --------------------------------------------------------------------------

def _seq_term(s: dict[str, Any], k: int) -> Rational:
    if s["kind"] == "arithmetic":
        return s["a1"] + (k - 1) * s["difference"]
    return s["a1"] * s["ratio"] ** (k - 1)


def _seq_satisfies(s: dict[str, Any], constraint: str) -> bool:
    if constraint == "none":
        return True
    if constraint == "fractional_terms":
        return s["a1"].q != 1 or s.get("difference", Rational(0)).q != 1 \
            or s.get("ratio", Rational(0)).q != 1
    if constraint == "alternating":
        return s["kind"] == "geometric" and s["ratio"] < 0
    terms = [_seq_term(s, k) for k in range(1, 7)]
    diffs = [terms[i + 1] - terms[i] for i in range(len(terms) - 1)]
    if constraint == "increasing":
        return all(d > 0 for d in diffs)
    if constraint == "decreasing":
        return all(d < 0 for d in diffs)
    return False


def _sample_seq(rng: random.Random, difficulty: int, constraint: str,
                lens: str | None = None) -> dict[str, Any]:
    a_pool = [Rational(v) for v in
              (["-2", "-1", "1", "2", "3", "4"] if difficulty == 1
               else ["-3", "-2", "-1", "-1/2", "1/2", "1", "2", "3", "4", "5"])]
    d_pool = [Rational(v) for v in
              (["-3", "-2", "-1", "1", "2", "3"] if difficulty == 1
               else ["-5/2", "-2", "-3/2", "-1", "-1/2", "1/2", "1", "3/2", "2", "5/2", "3"])]
    r_pool = [Rational(v) for v in
              (["2", "3", "-2", "1/2", "-1/2"] if difficulty == 1
               else ["2", "3", "-2", "1/2", "-1/2", "3/2", "-3/2", "2/3", "-2/3", "1/3", "-1/3"])]
    if difficulty == 3:
        r_pool += [Rational(v) for v in ["4", "-4", "1/4", "-1/4", "5/2", "-5/2", "4/3", "-4/3"]]
    for _ in range(600):
        if constraint == "alternating":
            kind = "geometric"
        else:
            kind = rng.choice(["arithmetic", "geometric"])
        if kind == "arithmetic":
            sampled: dict[str, Any] = {"kind": kind, "a1": rng.choice(a_pool),
                                       "difference": rng.choice(d_pool)}
        else:
            if lens == "equation" and constraint == "alternating":
                pool = [r for r in r_pool if r < 0 and r != -1]
            elif lens == "equation":
                pool = [r for r in r_pool if r > 0]
            else:
                pool = r_pool
            sampled = {"kind": kind, "a1": rng.choice(a_pool), "ratio": rng.choice(pool)}
        if not _seq_satisfies(sampled, constraint):
            continue
        if kind == "geometric" and abs(sampled["ratio"]) > 1:
            sampled["eval_n"] = rng.randint(4, 6)
            sampled["sum_n"] = rng.randint(4, 7)
            sampled["target_n"] = rng.randint(2, 5)
        elif kind == "geometric":
            sampled["eval_n"] = rng.randint(5, 9)
            sampled["sum_n"] = rng.randint(5, 9)
            sampled["target_n"] = rng.randint(2, 7)
        else:
            sampled["eval_n"] = rng.randint(4, 6 + difficulty)
            sampled["sum_n"] = rng.randint(5, 7 + difficulty)
            sampled["target_n"] = rng.randint(2, 8)
        return sampled
    raise GenerationError(f"could not sample sequence for constraint {constraint!r}")


def _seq_parameters(s: dict[str, Any]) -> dict[str, Any]:
    params: dict[str, Any] = {"kind": s["kind"], "a1": rat_str(s["a1"])}
    if s["kind"] == "arithmetic":
        params["difference"] = rat_str(s["difference"])
    else:
        params["ratio"] = rat_str(s["ratio"])
    params.update({"eval_n": int(s["eval_n"]), "sum_n": int(s["sum_n"]),
                   "target_n": int(s["target_n"]),
                   "eval_value": rat_str(_seq_term(s, s["eval_n"])),
                   "sum_value": rat_str(sum(_seq_term(s, k) for k in range(1, s["sum_n"] + 1)))})
    return params


def _seq_definition_phrase(s: dict[str, Any]) -> str:
    if s["kind"] == "arithmetic":
        return (f"an arithmetic sequence with $a_1 = {fmt(s['a1'])}$ and common difference "
                f"$d = {fmt(s['difference'])}$ (indices start at $n = 1$)")
    return (f"a geometric sequence with $a_1 = {fmt(s['a1'])}$ and common ratio "
            f"$r = {fmt(s['ratio'])}$ (indices start at $n = 1$)")


def _build_seq_identify(s, meta):
    terms = [_seq_term(s, k) for k in range(1, 5)]
    nxt = [_seq_term(s, 5), _seq_term(s, 6)]
    if s["kind"] == "arithmetic":
        kind_step = (f"Successive differences: {', '.join(fmt(terms[i+1]-terms[i]) for i in range(3))} — "
                     f"constant, so the sequence is arithmetic with $d = {fmt(s['difference'])}$ (and not geometric: the ratio is not constant).")
        formula = f"a_n = {fmt(s['a1'])} + (n-1)({fmt(s['difference'])})"
        kind_answer = f"arithmetic, $d = {fmt(s['difference'])}$"
    else:
        kind_step = (f"Successive ratios: {', '.join(fmt(terms[i+1]/terms[i]) for i in range(3))} — "
                     f"constant, so the sequence is geometric with $r = {fmt(s['ratio'])}$ (and not arithmetic: the difference is not constant).")
        formula = f"a_n = {fmt(s['a1'])}({fmt(s['ratio'])})^{{n-1}}"
        kind_answer = f"geometric, $r = {fmt(s['ratio'])}$"
    terms_latex = ", ".join(fmt(t) for t in terms)
    statement = (
        f"A sequence begins $a_1, a_2, a_3, a_4 = {terms_latex}$. Classify it "
        f"(arithmetic or geometric), determine the common difference or ratio, "
        f"find the next two terms, and give a closed form for $a_n$."
        f"{_constraint_note(meta['constraint'])}"
    )
    hints = (
        "Check both patterns: are successive differences constant? Are successive ratios constant? Exactly one should be.",
        "Once classified, iterate the pattern two more steps for the next terms, and write the $n$-th term from $a_1$ and the pattern in one step.",
    )
    steps = (
        kind_step,
        f"Next terms by continuing the pattern: $a_5 = {fmt(nxt[0])}$, $a_6 = {fmt(nxt[1])}$.",
        f"Closed form (indices from $n=1$): ${formula}$ — check it reproduces $a_1 = {fmt(terms[0])}$ at $n=1$.",
    )
    answer = (f"{kind_answer}; next terms ${fmt(nxt[0])}, {fmt(nxt[1])}$; ${formula}$")
    return statement, hints, steps, answer


def _build_seq_closed_form(s, meta):
    n_eval = s["eval_n"]
    value = _seq_term(s, n_eval)
    if s["kind"] == "arithmetic":
        formula = f"a_n = {fmt(s['a1'])} + (n-1)({fmt(s['difference'])})"
        steps = (
            f"Each step adds $d = {fmt(s['difference'])}$; after $n-1$ steps from $a_1$: $a_n = a_1 + (n-1)d$.",
            f"Substitute: ${formula}$.",
            f"At $n = {n_eval}$: $a_{{{n_eval}}} = {fmt(s['a1'])} + ({n_eval - 1})({fmt(s['difference'])}) = {fmt(value)}$.",
        )
    else:
        formula = f"a_n = {fmt(s['a1'])}({fmt(s['ratio'])})^{{n-1}}"
        steps = (
            f"Each step multiplies by $r = {fmt(s['ratio'])}$; after $n-1$ steps from $a_1$: $a_n = a_1 r^{{n-1}}$.",
            f"Substitute: ${formula}$.",
            f"At $n = {n_eval}$: $a_{{{n_eval}}} = {fmt(s['a1'])}({fmt(s['ratio'])})^{{{n_eval - 1}}} = {fmt(value)}$.",
        )
    statement = (
        f"Consider {_seq_definition_phrase(s)}. Find a closed form for $a_n$ and "
        f"compute $a_{{{n_eval}}}$ exactly.{_constraint_note(meta['constraint'])}"
    )
    hints = (
        "Count steps from $a_1$: term $a_n$ is $n-1$ steps along the pattern, not $n$ steps.",
        "Write the first few terms from the recurrence and look for the one-step formula before substituting $n$.",
    )
    answer = f"${formula}$; $a_{{{n_eval}}} = {fmt(value)}$"
    return statement, hints, steps, answer


def _build_seq_sum(s, meta):
    total_n = s["sum_n"]
    if s["kind"] == "arithmetic":
        a1, d = s["a1"], s["difference"]
        value = total_n * (2 * a1 + (total_n - 1) * d) / 2
        formula_txt = f"S_{{{total_n}}} = \\frac{{{total_n}}}{2}\\left(2({fmt(a1)}) + ({total_n - 1})({fmt(d)})\\right)"
        steps = (
            f"Pair first with last: each of the {total_n} pairs sums to $a_1 + a_{{{total_n}}} = {fmt(a1)} + {fmt(_seq_term(s, total_n))} = {fmt(a1 + _seq_term(s, total_n))}$, and there are ${total_n}/2$ pairs.",
            f"Equivalently $S_n = \\frac{{n}}{2}(2a_1 + (n-1)d)$, so ${formula_txt}$.",
            f"Evaluate: $S_{{{total_n}}} = {fmt(value)}$ (adding the terms directly agrees).",
        )
        answer = f"$S_{{{total_n}}} = {fmt(value)}$"
    else:
        a1, r = s["a1"], s["ratio"]
        value = a1 * (r ** total_n - 1) / (r - 1)
        steps = (
            f"Write $S_{{{total_n}}} = {fmt(a1)} + {fmt(a1)}({fmt(r)}) + \\cdots + {fmt(a1)}({fmt(r)})^{{{total_n - 1}}}$ and multiply by $r$: subtracting eliminates all but the ends.",
            f"The geometric-sum formula $S_n = a_1 \\frac{{r^n - 1}}{{r - 1}}$ ($r \\ne 1$) gives $S_{{{total_n}}} = {fmt(a1)} \\cdot \\frac{{({fmt(r)})^{{{total_n}}} - 1}}{{{fmt(r - 1)}}} = {fmt(value)}$.",
            "Check by direct addition when $n$ is small — the telescope and the formula are the same computation.",
        )
        answer = f"$S_{{{total_n}}} = {fmt(value)}$"
    statement = (
        f"Consider {_seq_definition_phrase(s)}. Find the sum of the first "
        f"${total_n}$ terms, $S_{{{total_n}}}$, exactly."
        f"{_constraint_note(meta['constraint'])}"
    )
    hints = (
        "Don't add term by term: there is a closed formula for this kind of sum — derive or recall it, then substitute.",
        ("Pair $a_k$ with $a_{n+1-k}$: every pair has the same sum." if s["kind"] == "arithmetic"
         else "Multiply the sum by $(r-1)$ (equivalently $rS - S$) and watch the middle terms cancel."),
    )
    return statement, hints, steps, answer


def _build_seq_equation(s, meta):
    target_n = s["target_n"]
    target = _seq_term(s, target_n)
    if s["kind"] == "arithmetic":
        steps = (
            f"Set ${fmt(s['a1'])} + (n-1)({fmt(s['difference'])}) = {fmt(target)}$ and isolate $n$: "
            f"$(n-1) = \\frac{{{fmt(target - s['a1'])}}}{{{fmt(s['difference'])}}} = {target_n - 1}$.",
            f"Hence $n = {target_n}$. Uniqueness: with $d = {fmt(s['difference'])} \\ne 0$ the terms are strictly monotonic, so no other $n$ works.",
        )
    else:
        r = s["ratio"]
        if r < 0:
            steps = (
                f"Set ${fmt(s['a1'])}({fmt(r)})^{{n-1}} = {fmt(target)}$; divide by $a_1$: "
                f"$({fmt(r)})^{{n-1}} = {fmt(target / s['a1'])}$.",
                f"Take absolute values (logarithms need a positive base): $|r|^{{n-1}} = {fmt(abs(target / s['a1']))}$ with $|r| = {fmt(abs(r))} \\ne 1$. "
                f"The right side is $|r|^{{{target_n - 1}}}$, and $|r|^{{n-1}}$ is strictly monotonic in $n$, so $n - 1 = {target_n - 1}$ (the sign then matches automatically at this $n$).",
                f"Hence $n = {target_n}$, unique by the magnitude argument.",
            )
        else:
            steps = (
                f"Set ${fmt(s['a1'])}({fmt(r)})^{{n-1}} = {fmt(target)}$; divide by $a_1$: "
                f"$({fmt(r)})^{{n-1}} = {fmt(target / s['a1'])}$.",
                f"The right side is $({fmt(r)})^{{{target_n - 1}}}$; taking $\\log_{{{fmt(r)}}}$ (or injectivity of the exponential) gives $n - 1 = {target_n - 1}$.",
                f"Hence $n = {target_n}$, unique because $r = {fmt(r)} > 0$, $r \\ne 1$ makes the terms strictly monotonic.",
            )
    statement = (
        f"Consider {_seq_definition_phrase(s)}. Find the positive integer $n$ "
        f"such that $a_n = {fmt(target)}$. Justify that the solution is unique."
        f"{_constraint_note(meta['constraint'])}"
    )
    hints = (
        "Substitute the closed form and solve for $n$ — the target was chosen to be an actual term, so the answer is a positive integer.",
        ("Isolate $(n-1)$ first." if s["kind"] == "arithmetic"
         else "Isolate the power of $r$ first, then take a logarithm (or recognise the power)."),
    )
    answer = f"$n = {target_n}$ (unique)"
    return statement, hints, steps, answer


# --------------------------------------------------------------------------
# Calculus: polynomials built from their derivative's roots.
#   f'(x) = C·Π(x−rᵢ)   ⇒   f(x) = ∫f' + K   (critical points exact by construction)
# --------------------------------------------------------------------------

def _poly_classifications(deriv_lead: Rational, deriv_roots: list[Rational]) -> list[dict[str, Any]]:
    distinct = sorted(set(deriv_roots))
    samples: list[Rational] = []
    if distinct:
        samples.append(distinct[0] - 1)
        samples += [(distinct[i] + distinct[i + 1]) / 2 for i in range(len(distinct) - 1)]
        samples.append(distinct[-1] + 1)
    signs = []
    for smp in samples:
        val = deriv_lead
        for r in deriv_roots:
            val *= (smp - r)
        signs.append(1 if val > 0 else (-1 if val < 0 else 0))
    out = []
    for idx, root in enumerate(distinct):
        left, right = signs[idx], signs[idx + 1]
        if left > 0 and right < 0:
            cls = "local maximum"
        elif left < 0 and right > 0:
            cls = "local minimum"
        else:
            cls = "neither (stationary inflection)"
        out.append({"root": root, "left_sign": left, "right_sign": right, "class": cls,
                    "multiplicity": deriv_roots.count(root)})
    return out, samples, signs


def _sample_polynomial(rng: random.Random, difficulty: int, constraint: str,
                       lens: str | None = None) -> dict[str, Any]:
    pool = [Rational(v) for v in
            (["-2", "-1", "0", "1", "2"] if difficulty == 1
             else ["-3", "-2", "-1", "-1/2", "0", "1/2", "1", "2", "3"])]
    lead_pool = [Rational(v) for v in ["1", "-1", "2", "-2", "3", "-3", "1/2"]]
    const_pool = [Rational(v) for v in ["-3", "-2", "-1", "0", "1", "2", "3"]]
    for _ in range(600):
        ddeg = rng.choice([1, 2] if difficulty == 1 else [2, 3] if difficulty == 2 else [2, 3, 3])
        if constraint == "multiple_critical_root":
            rep = rng.choice(pool)
            deriv_roots = [rep, rep] + [rng.choice(pool) for _ in range(ddeg - 2)] \
                if ddeg >= 2 else [rep, rep]
            ddeg = len(deriv_roots)
        else:
            deriv_roots = [rng.choice(pool) for _ in range(ddeg)]
        deriv_lead = rng.choice(lead_pool)
        classifications, _samples, _signs = _poly_classifications(deriv_lead, deriv_roots)
        classes = {c["class"] for c in classifications}
        if constraint == "multiple_critical_root" and not any(
                c["multiplicity"] > 1 for c in classifications):
            continue
        if constraint == "has_local_max" and "local maximum" not in classes:
            continue
        if constraint == "has_local_min" and "local minimum" not in classes:
            continue
        const_k = rng.choice(const_pool)
        fprime = deriv_lead
        for r in deriv_roots:
            fprime *= (X - r)
        fprime = fprime.expand()
        from sympy import integrate as _integrate
        fexpr = (_integrate(fprime, X) + const_k).expand()
        lo = min(deriv_roots) - rng.choice([Rational(1), Rational(3, 2), Rational(2)])
        hi = max(deriv_roots) + rng.choice([Rational(1), Rational(3, 2), Rational(2)])
        return {
            "deriv_roots": deriv_roots, "deriv_lead": deriv_lead, "const": const_k,
            "fprime": fprime, "f": fexpr, "point": rng.choice(pool),
            "interval": (lo, hi), "classifications": classifications,
        }
    raise GenerationError(f"could not sample polynomial for constraint {constraint!r}")


def _polynomial_parameters(s: dict[str, Any]) -> dict[str, Any]:
    from sympy import Poly

    return {
        "deriv_roots": [rat_str(r) for r in s["deriv_roots"]],
        "deriv_lead": rat_str(s["deriv_lead"]),
        "const": rat_str(s["const"]),
        "point": rat_str(s["point"]),
        "interval": [rat_str(s["interval"][0]), rat_str(s["interval"][1])],
        # redundant representations for oracle tamper-detection
        "poly_coeffs": [rat_str(c) for c in Poly(s["f"], X).all_coeffs()],
        "deriv_coeffs": [rat_str(c) for c in Poly(s["fprime"], X).all_coeffs()],
    }


def _sign_word(sign: int) -> str:
    return "positive" if sign > 0 else "negative" if sign < 0 else "zero"


def _build_poly_critical_points(s, meta):
    classifications, samples, signs = _poly_classifications(s["deriv_lead"], s["deriv_roots"])
    factored = _factored_latex(s["deriv_lead"], s["deriv_roots"], [])
    steps = [f"Differentiate: $f'(x) = {factored}$ (factored form). Critical points are its roots: {', '.join(fmt(c['root']) for c in classifications)}."]
    for sample, sign in zip(samples, signs):
        steps.append(f"Sign of $f'$: at the test point $x = {fmt(sample)}$, $f'$ is {_sign_word(sign)}.")
    for c in classifications:
        steps.append(
            f"At $x = {fmt(c['root'])}$ (multiplicity {c['multiplicity']}): $f'$ changes "
            f"{'sign' if c['left_sign'] != c['right_sign'] else 'no sign'} ({_sign_word(c['left_sign'])} → {_sign_word(c['right_sign'])}), "
            f"so it is a {c['class']} with $f({fmt(c['root'])}) = {fmt(s['f'].subs(X, c['root']))}$."
        )
    answer = "; ".join(
        f"$x = {fmt(c['root'])}$: {c['class']}" for c in classifications
    )
    statement = (
        f"Let $f(x) = {latex(s['f'])}$. Find all critical points of $f$ and classify "
        f"each one (local maximum, local minimum, or neither) using the sign chart "
        f"of $f'$.{_constraint_note(meta['constraint'])}"
    )
    hints = (
        "Factor $f'$ first — the sign chart is built from its roots and their multiplicities.",
        "A root where $f'$ changes sign gives a local extremum; where it does not (even multiplicity), the graph flattens through a stationary inflection.",
    )
    return statement, hints, tuple(steps), answer


def _build_poly_tangent_line(s, meta):
    a = s["point"]
    fa = s["f"].subs(X, a)
    fpa = s["fprime"].subs(X, a)
    from sympy import expand as _expand
    tangent = _expand(fa + fpa * (X - a))
    deriv_factors = _factored_latex(s["deriv_lead"], s["deriv_roots"], [])
    steps = [
        f"Point on the curve: $f({fmt(a)}) = {fmt(fa)}$.",
        f"Slope: $f'({fmt(a)}) = {fmt(fpa)}$ (from $f'(x) = {deriv_factors}$).",
        f"Tangent line: $y = {fmt(fa)} + ({fmt(fpa)})(x - ({fmt(a)}))$, i.e. $y = {latex(tangent)}$.",
    ]
    if fpa != 0:
        normal_slope = -1 / fpa
        normal = _expand(fa + normal_slope * (X - a))
        steps.append(f"Normal line (perpendicular slope $-1/f'({fmt(a)}) = {fmt(normal_slope)}$): $y = {latex(normal)}$.")
        normal_txt = f"normal line $y = {latex(normal)}$"
    else:
        steps.append("The tangent is horizontal here, so the normal line is the vertical line $x = {}$.".format(fmt(a)))
        normal_txt = f"normal line $x = {fmt(a)}$ (vertical)"
    statement = (
        f"Let $f(x) = {latex(s['f'])}$. Find the equations of the tangent line and "
        f"the normal line to the graph of $f$ at $x = {fmt(a)}$."
        f"{_constraint_note(meta['constraint'])}"
    )
    hints = (
        "The tangent slope at $a$ is $f'(a)$ — differentiate first, then use point-slope form with the point $(a, f(a))$.",
        "The normal slope is the negative reciprocal (unless the tangent is horizontal, when the normal is vertical).",
    )
    answer = f"tangent $y = {latex(tangent)}$; {normal_txt}"
    return statement, hints, tuple(steps), answer


def _build_poly_optimization(s, meta):
    lo, hi = s["interval"]
    classifications = s["classifications"]
    candidates = [lo] + [c["root"] for c in classifications if lo < c["root"] < hi] + [hi]
    values = [(cand, s["f"].subs(X, cand)) for cand in candidates]
    max_val = max(v for _c, v in values)
    min_val = min(v for _c, v in values)
    max_at = [c for c, v in values if v == max_val]
    min_at = [c for c, v in values if v == min_val]
    steps = [f"On the closed interval $[{fmt(lo)}, {fmt(hi)}]$ a continuous $f$ attains its extrema at critical points inside or at the endpoints. Candidates: {', '.join(fmt(c) for c in candidates)}."]
    for cand, val in values:
        kind = "endpoint" if cand in (lo, hi) else "critical point"
        steps.append(f"$f({fmt(cand)}) = {fmt(val)}$ ({kind}).")
    steps.append(f"Largest candidate value is ${fmt(max_val)}$ and smallest is ${fmt(min_val)}$ — those are the absolute maximum and minimum.")
    statement = (
        f"Let $f(x) = {latex(s['f'])}$. Find the absolute maximum and absolute minimum "
        f"of $f$ on the closed interval $[{fmt(lo)}, {fmt(hi)}]$, including where "
        f"each occurs.{_constraint_note(meta['constraint'])}"
    )
    hints = (
        "Closed Interval Method: evaluate $f$ at every critical point inside the interval and at both endpoints; the largest/smallest values win.",
        "Don't stop at critical points — the winner is often an endpoint.",
    )
    answer = (f"absolute maximum ${fmt(max_val)}$ at $x = {', '.join(fmt(c) for c in max_at)}$; "
              f"absolute minimum ${fmt(min_val)}$ at $x = {', '.join(fmt(c) for c in min_at)}$")
    return statement, hints, tuple(steps), answer


def _build_poly_integral(s, meta):
    from sympy import integrate as _integrate

    lo, hi = s["interval"]
    antiderivative = _integrate(s["f"], X)
    value = antiderivative.subs(X, hi) - antiderivative.subs(X, lo)
    value = value.simplify()
    statement = (
        f"Let $f(x) = {latex(s['f'])}$. Evaluate $\\int_{{{fmt(lo)}}}^{{{fmt(hi)}}} f(x)\\,dx$ "
        f"exactly using the Fundamental Theorem of Calculus."
        f"{_constraint_note(meta['constraint'])}"
    )
    hints = (
        "Find an antiderivative $F$ first (power rule term by term), then the integral is $F$ at the top bound minus $F$ at the bottom bound.",
        "Keep fractions exact until the final subtraction.",
    )
    steps = (
        f"An antiderivative is $F(x) = {latex(antiderivative)}$ (power rule; constant arbitrary).",
        f"$F({fmt(hi)}) = {latex(antiderivative.subs(X, hi))}$ and $F({fmt(lo)}) = {latex(antiderivative.subs(X, lo))}$.",
        f"By the Fundamental Theorem of Calculus the integral equals $F({fmt(hi)}) - F({fmt(lo)}) = {latex(value)}$.",
    )
    answer = f"$\\int_{{{fmt(lo)}}}^{{{fmt(hi)}}} f(x)\\,dx = {latex(value)}$"
    return statement, hints, steps, answer


# --------------------------------------------------------------------------
# Calculus: piecewise polynomials with a junction at x = c.
#   left  L(x) = a₂x² + a₁x + a₀            (x < c)
#   value v                                  (x = c)
#   right R(x) = A(x−c)² + B(x−c) + t        (x > c)
# Limits/derivatives at the junction are exact polynomial evaluations.
# --------------------------------------------------------------------------

def _pw_left_value(s: dict[str, Any], xval: Rational) -> Rational:
    a2, a1, a0 = s["left_coeffs"]
    return a2 * xval ** 2 + a1 * xval + a0


def _pw_left_deriv(s: dict[str, Any], xval: Rational) -> Rational:
    a2, a1, _a0 = s["left_coeffs"]
    return 2 * a2 * xval + a1


def _pw_right_value(s: dict[str, Any], xval: Rational) -> Rational:
    return s["right_a"] * (xval - s["c"]) ** 2 + s["right_b"] * (xval - s["c"]) + s["right_const"]


def _pw_derived(s: dict[str, Any]) -> dict[str, Rational]:
    return {
        "left_limit": _pw_left_value(s, s["c"]),
        "right_limit": s["right_const"],
        "f_at_c": s["junction_value"],
        "left_deriv": _pw_left_deriv(s, s["c"]),
        "right_deriv": s["right_b"],
    }


def _sample_piecewise(rng: random.Random, difficulty: int, constraint: str,
                      lens: str | None = None) -> dict[str, Any]:
    c_pool = [Rational(v) for v in ["-2", "-1", "-1/2", "0", "1/2", "1", "2"]]
    quad_pool = [Rational(v) for v in ["0", "1", "-1", "2", "-2"]] \
        if difficulty == 1 else [Rational(v) for v in ["0", "1", "-1", "2", "-2", "1/2", "-1/2"]]
    slope_pool = [Rational(v) for v in ["-3", "-2", "-1", "1", "2", "3"]] \
        if difficulty == 1 else \
        [Rational(v) for v in ["-3", "-2", "-3/2", "-1", "-1/2", "1/2", "1", "3/2", "2", "3"]]
    const_pool = [Rational(v) for v in ["-3", "-2", "-1", "0", "1", "2", "3"]]
    ab_pool = [Rational(v) for v in ["0", "1", "-1", "2", "-2", "1/2", "-1/2", "3"]]
    delta_pool = [Rational(v) for v in ["-2", "-1", "-1/2", "1/2", "1", "2"]]
    for _ in range(400):
        c = rng.choice(c_pool)
        left_coeffs = (rng.choice(quad_pool), rng.choice(slope_pool), rng.choice(const_pool))
        probe = {"left_coeffs": left_coeffs, "c": c}
        left_at_c = _pw_left_value(probe, c)
        left_deriv = _pw_left_deriv(probe, c)
        right_a = rng.choice(ab_pool)
        right_b = rng.choice(ab_pool)
        if lens == "parameter_continuity":
            right_const = left_at_c  # the intended k-solution
            junction_value = right_const
            if constraint == "differentiable_at_junction":
                right_b = left_deriv
            elif constraint == "corner_at_junction":
                choices = [v for v in ab_pool if v != left_deriv]
                right_b = rng.choice(choices)
        elif constraint in ("continuous", "differentiable_at_junction", "corner_at_junction"):
            right_const = left_at_c
            junction_value = right_const
            if constraint == "differentiable_at_junction":
                right_b = left_deriv
            elif constraint == "corner_at_junction":
                choices = [v for v in ab_pool if v != left_deriv]
                right_b = rng.choice(choices)
        else:  # none: mix continuous / removable / jump scenarios
            scenario = rng.choice(["continuous", "removable", "jump"])
            if scenario == "continuous":
                right_const = left_at_c
                junction_value = right_const
            elif scenario == "removable":
                right_const = left_at_c
                junction_value = left_at_c + rng.choice(delta_pool)
            else:
                right_const = left_at_c + rng.choice(delta_pool)
                junction_value = rng.choice([left_at_c, right_const])
        sampled = {
            "c": c, "left_coeffs": left_coeffs,
            "right_a": right_a, "right_b": right_b,
            "right_const": right_const, "junction_value": junction_value,
        }
        sampled["left_expr"] = (left_coeffs[0] * X ** 2 + left_coeffs[1] * X
                                + left_coeffs[2]).expand()
        sampled["right_expr"] = (right_a * (X - c) ** 2 + right_b * (X - c)
                                 + right_const).expand()
        sampled["derived"] = _pw_derived(sampled)
        return sampled
    raise GenerationError(f"could not sample piecewise function for constraint {constraint!r}")


def _piecewise_parameters(s: dict[str, Any]) -> dict[str, Any]:
    derived = _pw_derived(s)
    return {
        "c": rat_str(s["c"]),
        "left_coeffs": [rat_str(v) for v in s["left_coeffs"]],
        "right_a": rat_str(s["right_a"]),
        "right_b": rat_str(s["right_b"]),
        "right_const": rat_str(s["right_const"]),
        "junction_value": rat_str(s["junction_value"]),
        # redundant derived values: oracle cross-checks them against the pieces
        "left_limit": rat_str(derived["left_limit"]),
        "right_limit": rat_str(derived["right_limit"]),
        "f_at_c": rat_str(derived["f_at_c"]),
        "left_deriv": rat_str(derived["left_deriv"]),
        "right_deriv": rat_str(derived["right_deriv"]),
    }


def _pw_definition_latex(s: dict[str, Any], unknown_k: bool = False) -> str:
    c = s["c"]
    left = latex(s["left_expr"])
    if unknown_k:
        from sympy import symbols as _symbols

        k_sym = _symbols("k")
        right = latex((s["right_a"] * (X - c) ** 2 + s["right_b"] * (X - c) + k_sym).expand())
        return (f"f(x) = \\begin{{cases}} {left}, & x < {fmt(c)} \\\\ "
                f"{right}, & x \\ge {fmt(c)} \\end{{cases}}")
    right = latex(s["right_expr"])
    return (f"f(x) = \\begin{{cases}} {left}, & x < {fmt(c)} \\\\ "
            f"{fmt(s['junction_value'])}, & x = {fmt(c)} \\\\ "
            f"{right}, & x > {fmt(c)} \\end{{cases}}")


def _pw_classification(derived: dict[str, Rational]) -> str:
    if derived["left_limit"] == derived["right_limit"] == derived["f_at_c"]:
        return "continuous"
    if derived["left_limit"] == derived["right_limit"]:
        return "removable discontinuity"
    return "jump discontinuity"


def _build_pw_limits(s, meta):
    d = s["derived"]
    exists = d["left_limit"] == d["right_limit"]
    statement = (
        f"Let ${ _pw_definition_latex(s)}$ (with the value at $x = {fmt(s['c'])}$ shown "
        f"separately). Find $\\lim_{{x \\to {fmt(s['c'])}^-}} f(x)$, "
        f"$\\lim_{{x \\to {fmt(s['c'])}^+}} f(x)$, and $\\lim_{{x \\to {fmt(s['c'])}}} f(x)$ "
        f"(or state that it does not exist).{_constraint_note(meta['constraint'])}"
    )
    hints = (
        "Each side is a polynomial, so one-sided limits are just plug-ins: left into the left piece, right into the right piece — the middle row is irrelevant for limits.",
        "The two-sided limit exists exactly when the one-sided limits agree.",
    )
    steps = (
        f"Left-hand limit: $\\lim_{{x \\to {fmt(s['c'])}^-}} f(x) = {latex(s['left_expr'])} \\big|_{{x={fmt(s['c'])}}} = {fmt(d['left_limit'])}$.",
        f"Right-hand limit: $\\lim_{{x \\to {fmt(s['c'])}^+}} f(x) = {latex(s['right_expr'])} \\big|_{{x={fmt(s['c'])}}} = {fmt(d['right_limit'])}$.",
        (f"The one-sided limits agree, so $\\lim_{{x \\to {fmt(s['c'])}}} f(x) = {fmt(d['left_limit'])}$."
         if exists else
         f"The one-sided limits differ, so $\\lim_{{x \\to {fmt(s['c'])}}} f(x)$ does not exist (jump)."),
    )
    answer = (f"left limit ${fmt(d['left_limit'])}$; right limit ${fmt(d['right_limit'])}$; "
              f"limit ${fmt(d['left_limit'])}$" if exists else
              f"left limit ${fmt(d['left_limit'])}$; right limit ${fmt(d['right_limit'])}$; two-sided limit does not exist")
    return statement, hints, steps, answer


def _build_pw_continuity(s, meta):
    d = s["derived"]
    cls = _pw_classification(d)
    if cls == "continuous":
        concl = "All three agree, so $f$ is continuous at the junction."
        extra = ""
    elif cls == "removable discontinuity":
        concl = (f"The one-sided limits agree (both ${fmt(d['left_limit'])}$) but $f({fmt(s['c'])}) = {fmt(d['f_at_c'])} \\ne {fmt(d['left_limit'])}$: a removable discontinuity, fixed by redefining $f({fmt(s['c'])}) = {fmt(d['left_limit'])}$.")
        extra = f" removable at $x={fmt(s['c'])}$ (redefine $f({fmt(s['c'])})={fmt(d['left_limit'])}$)"
    else:
        concl = (f"The one-sided limits ${fmt(d['left_limit'])}$ and ${fmt(d['right_limit'])}$ differ: a jump discontinuity — no single value at the junction can fix it.")
        extra = " jump"
    statement = (
        f"Let ${_pw_definition_latex(s)}$. Determine whether $f$ is continuous at "
        f"$x = {fmt(s['c'])}$; if not, classify the discontinuity (removable or jump)."
        f"{_constraint_note(meta['constraint'])}"
    )
    hints = (
        "Continuity at a point needs three-way agreement: left limit = right limit = function value.",
        "If the one-sided limits agree with each other but not with $f(c)$, the hole is removable; if they disagree with each other, it's a jump.",
    )
    steps = (
        f"$\\lim_{{x \\to {fmt(s['c'])}^-}} f(x) = {fmt(d['left_limit'])}$ and $\\lim_{{x \\to {fmt(s['c'])}^+}} f(x) = {fmt(d['right_limit'])}$ (polynomial plug-ins).",
        f"Function value: $f({fmt(s['c'])}) = {fmt(d['f_at_c'])}$ by the middle row.",
        concl,
    )
    answer = f"{cls} at $x = {fmt(s['c'])}$" + (extra if cls != "continuous" else " (left limit = right limit = value)")
    return statement, hints, steps, answer


def _build_pw_derivative_at_junction(s, meta):
    d = s["derived"]
    continuous = _pw_classification(d) == "continuous"
    derivs_match = d["left_deriv"] == d["right_deriv"]
    if continuous and derivs_match:
        concl = (f"$f$ is continuous and the one-sided derivatives agree, so $f'({fmt(s['c'])}) = {fmt(d['left_deriv'])}$ exists.")
        verdict = f"differentiable, $f'({fmt(s['c'])}) = {fmt(d['left_deriv'])}$"
    elif continuous:
        concl = (f"$f$ is continuous but the one-sided derivatives differ: a corner at $x = {fmt(s['c'])}$, so $f'({fmt(s['c'])})$ does not exist.")
        verdict = "continuous but not differentiable (corner)"
    else:
        concl = (f"$f$ is not even continuous at $x = {fmt(s['c'])}$ (left limit ${fmt(d['left_limit'])}$, right limit ${fmt(d['right_limit'])}$, value ${fmt(d['f_at_c'])}$), so $f'({fmt(s['c'])})$ cannot exist.")
        verdict = "not differentiable (not continuous)"
    statement = (
        f"Let ${_pw_definition_latex(s)}$. Determine whether $f$ is differentiable at "
        f"$x = {fmt(s['c'])}$; give the one-sided derivatives and, if it exists, "
        f"$f'({fmt(s['c'])})$.{_constraint_note(meta['constraint'])}"
    )
    hints = (
        "Differentiability needs continuity first — check the three values agree before touching derivatives.",
        "One-sided derivatives at the junction are just the pieces' derivatives evaluated at $c$: left piece derivative, and right piece derivative (the quadratic term vanishes at $c$).",
    )
    steps = (
        f"Continuity check: left limit ${fmt(d['left_limit'])}$, right limit ${fmt(d['right_limit'])}$, $f({fmt(s['c'])}) = {fmt(d['f_at_c'])}$ — {'all agree' if continuous else 'not all equal'}.",
        f"Left derivative: derivative of the left piece at $x = {fmt(s['c'])}$ is ${fmt(d['left_deriv'])}$.",
        f"Right derivative: derivative of the right piece at $x = {fmt(s['c'])}$ is ${fmt(d['right_deriv'])}$ (the $(x-{fmt(s['c'])})^2$ term contributes $0$ there).",
        concl,
    )
    answer = f"left derivative ${fmt(d['left_deriv'])}$; right derivative ${fmt(d['right_deriv'])}$; {verdict}"
    return statement, hints, steps, answer


def _build_pw_parameter_continuity(s, meta):
    d = s["derived"]
    statement = (
        f"Let ${_pw_definition_latex(s, unknown_k=True)}$. Find the value of $k$ that "
        f"makes $f$ continuous at $x = {fmt(s['c'])}$, and the resulting value $f({fmt(s['c'])})$."
        f"{_constraint_note(meta['constraint'])}"
    )
    hints = (
        "For continuity the right-hand limit must match the left-hand limit. As $x \\to c^+$, every term with a factor $(x-c)$ dies — only $k$ survives.",
        "So $k$ must equal the left piece evaluated at $c$.",
    )
    steps = (
        f"Left-hand limit: $\\lim_{{x \\to {fmt(s['c'])}^-}} f(x) = {fmt(d['left_limit'])}$ (left piece plugged in at $c$).",
        f"Right-hand limit: $\\lim_{{x \\to {fmt(s['c'])}^+}} f(x) = k$ (both $(x-c)$ terms vanish at $c$).",
        f"Continuity forces $k = {fmt(d['left_limit'])}$. Then $f({fmt(s['c'])}) = {fmt(d['left_limit'])}$ and all three agree.",
    )
    answer = f"$k = {fmt(d['left_limit'])}$; then $f({fmt(s['c'])}) = {fmt(d['left_limit'])}$ (continuous)"
    return statement, hints, steps, answer


# --------------------------------------------------------------------------
# Calculus: area between curves.  f − g = D(x) = L·Π(x−rᵢ) by construction,
# so intersections are exactly the rᵢ and the signed area on [rᵢ, rᵢ₊₁] is
# ±∫D (the difference does not change sign between consecutive roots).
# --------------------------------------------------------------------------

def _sample_area(rng: random.Random, difficulty: int, constraint: str,
                 lens: str | None = None) -> dict[str, Any]:
    pool = [Rational(v) for v in
            (["-2", "-1", "0", "1", "2"] if difficulty == 1
             else ["-3", "-2", "-1", "0", "1", "2", "3"])]
    lead_pool = [Rational(v) for v in ["1", "-1", "2", "-2", "1/2", "-1/2"]]
    for _ in range(400):
        if constraint == "two_intersections":
            degree = 2
        elif constraint == "three_intersections":
            degree = 3
        else:
            degree = rng.choice([2, 3])
        roots = sorted(rng.sample(pool, degree))
        lead = rng.choice(lead_pool)
        if constraint == "constant_lower":
            g_coeffs = (Rational(0), Rational(0), rng.choice(
                [Rational(v) for v in ["-2", "-1", "0", "1", "2", "3"]]))
        else:
            g_coeffs = (rng.choice([Rational(0), Rational(1), Rational(-1)]),
                        rng.choice([Rational(v) for v in ["-2", "-1", "0", "1", "2"]]),
                        rng.choice([Rational(v) for v in ["-2", "-1", "0", "1", "2"]]))
        diff_expr = lead
        for r in roots:
            diff_expr *= (X - r)
        diff_expr = diff_expr.expand()
        g_expr = (g_coeffs[0] * X ** 2 + g_coeffs[1] * X + g_coeffs[2]).expand()
        f_expr = (g_expr + diff_expr).expand()
        pair_idx = rng.randrange(degree - 1)
        lo, hi = roots[pair_idx], roots[pair_idx + 1]
        sampled = {
            "roots": roots, "diff_lead": lead, "g_coeffs": g_coeffs,
            "diff_expr": diff_expr, "g_expr": g_expr, "f_expr": f_expr,
            "interval": (lo, hi),
        }
        sampled["signed_integral"] = _integrate_expr(diff_expr, lo, hi)
        sampled["area"] = abs(sampled["signed_integral"])
        return sampled
    raise GenerationError(f"could not sample area-between-curves for constraint {constraint!r}")


def _integrate_expr(expr, lo: Rational, hi: Rational) -> Rational:
    from sympy import integrate as _integrate

    anti = _integrate(expr, X)
    return anti.subs(X, hi) - anti.subs(X, lo)


def _area_parameters(s: dict[str, Any]) -> dict[str, Any]:
    from sympy import Poly

    return {
        "roots": [rat_str(r) for r in s["roots"]],
        "diff_lead": rat_str(s["diff_lead"]),
        "g_coeffs": [rat_str(v) for v in s["g_coeffs"]],
        "interval": [rat_str(s["interval"][0]), rat_str(s["interval"][1])],
        # redundant representations for oracle tamper-detection
        "diff_coeffs": [rat_str(c) for c in Poly(s["diff_expr"], X).all_coeffs()],
        "signed_integral": rat_str(s["signed_integral"]),
        "area": rat_str(s["area"]),
    }


def _area_top_bottom(s: dict[str, Any]) -> tuple[str, str, int]:
    """(top label, bottom label, sign of f−g on the sampled interval)."""
    lo, hi = s["interval"]
    mid = (lo + hi) / 2
    sign_val = s["diff_expr"].subs(X, mid)
    sign = 1 if sign_val > 0 else -1
    if sign > 0:
        return "$f$", "$g$", sign
    return "$g$", "$f$", sign


def _build_area_area(s, meta):
    lo, hi = s["interval"]
    top, bottom, sign = _area_top_bottom(s)
    from sympy import integrate as _integrate
    anti = _integrate(s["diff_expr"], X)
    statement = (
        f"Let $f(x) = {latex(s['f_expr'])}$ and $g(x) = {latex(s['g_expr'])}$. "
        f"Find the area of the region enclosed by the two curves between "
        f"$x = {fmt(lo)}$ and $x = {fmt(hi)}$ (consecutive intersection points)."
        f"{_constraint_note(meta['constraint'])}"
    )
    hints = (
        "The curves intersect where $f - g = 0$; between consecutive intersections $f-g$ keeps one sign, so area is an absolute-value-free integral once you fix top minus bottom.",
        f"On $[{fmt(lo)}, {fmt(hi)}]$ the top curve is {'$f$' if sign > 0 else '$g$'} — check the sign of $f-g$ at the midpoint.",
    )
    steps = (
        f"$f(x) - g(x) = {latex(s['diff_expr'])}$, with roots {', '.join(fmt(r) for r in s['roots'])} — the curves meet exactly there.",
        f"On $[{fmt(lo)}, {fmt(hi)}]$ ({'top $f$' if sign > 0 else 'top $g$'}), the enclosed area is "
        f"$\\int_{{{fmt(lo)}}}^{{{fmt(hi)}}} ({'f' if sign > 0 else 'g'} - {'g' if sign > 0 else 'f'})\\,dx = {'+' if sign > 0 else '-'} \\int_{{{fmt(lo)}}}^{{{fmt(hi)}}} (f-g)\\,dx$.",
        f"An antiderivative of $f-g$ is $F(x) = {latex(anti)}$; evaluating gives signed integral ${fmt(s['signed_integral'])}$, so the (positive) area is ${fmt(s['area'])}$.",
    )
    answer = f"area $= {fmt(s['area'])}$"
    return statement, hints, steps, answer


def _build_area_average_difference(s, meta):
    lo, hi = s["interval"]
    avg = s["signed_integral"] / (hi - lo)
    statement = (
        f"Let $f(x) = {latex(s['f_expr'])}$ and $g(x) = {latex(s['g_expr'])}$. "
        f"Find the average value of $f - g$ on $[{fmt(lo)}, {fmt(hi)}]$."
        f"{_constraint_note(meta['constraint'])}"
    )
    hints = (
        "Average value = (signed) integral over the interval divided by its length — sign matters here, unlike area.",
        f"Here $f - g = {latex(s['diff_expr'])}$; integrate it, then divide by ${fmt(hi - lo)}$.",
    )
    steps = (
        f"$f(x) - g(x) = {latex(s['diff_expr'])}$.",
        f"$\\int_{{{fmt(lo)}}}^{{{fmt(hi)}}} (f-g)\\,dx = {fmt(s['signed_integral'])}$ (antiderivative evaluated at the bounds).",
        f"Average $= \\frac{{1}}{{{fmt(hi - lo)}}} \\cdot {fmt(s['signed_integral'])} = {fmt(avg)}$.",
    )
    answer = f"average value of $f-g$ is ${fmt(avg)}$"
    return statement, hints, steps, answer


def _build_area_intersections(s, meta):
    pts = [(r, s["g_expr"].subs(X, r)) for r in s["roots"]]
    pt_txt = "; ".join(f"$({fmt(r)}, {fmt(y)})$" for r, y in pts)
    statement = (
        f"Let $f(x) = {latex(s['f_expr'])}$ and $g(x) = {latex(s['g_expr'])}$. "
        f"Find all intersection points of the two curves."
        f"{_constraint_note(meta['constraint'])}"
    )
    hints = (
        "Intersections solve $f(x) = g(x)$, i.e. $(f-g)(x) = 0$ — factor $f-g$ instead of expanding blindly.",
        "For each $x$ you find, the $y$-coordinate comes from either curve (they agree there).",
    )
    steps = tuple(
        [f"$f(x) - g(x) = {latex(s['diff_expr'])} = 0$ gives $x \\in \\{{{', '.join(fmt(r) for r in s['roots'])}\\}}$."]
        + [f"At $x = {fmt(r)}$: $y = g({fmt(r)}) = {fmt(y)}$ (and $f$ agrees)." for r, y in pts]
    )
    answer = f"intersections at {pt_txt}"
    return statement, hints, steps, answer


def _build_area_setup_integral(s, meta):
    lo, hi = s["interval"]
    top, bottom, sign = _area_top_bottom(s)
    statement = (
        f"Let $f(x) = {latex(s['f_expr'])}$ and $g(x) = {latex(s['g_expr'])}$. "
        f"Set up a definite integral (do not evaluate it) for the area between the "
        f"curves on $[{fmt(lo)}, {fmt(hi)}]$, justifying bounds and top/bottom."
        f"{_constraint_note(meta['constraint'])}"
    )
    hints = (
        "Bounds are consecutive roots of $f-g$; identify which curve is on top inside by testing the midpoint.",
        "Area $= \\int_{a}^{b} (\\text{top} - \\text{bottom})\\,dx$ — the integrand is a difference of the two given polynomials.",
    )
    steps = (
        f"$f(x) - g(x) = {latex(s['diff_expr'])}$ vanishes at $x = {', '.join(fmt(r) for r in s['roots'])}$; on $[{fmt(lo)}, {fmt(hi)}]$ the midpoint test (${fmt((lo+hi)/2)}$) shows {'$f$ is above $g$' if sign > 0 else '$g$ is above $f$'}.",
        f"Therefore the enclosed area is $A = \\int_{{{fmt(lo)}}}^{{{fmt(hi)}}} ({'f(x)' if sign > 0 else 'g(x)'} - {'g(x)' if sign > 0 else 'f(x)'})\\,dx = {'+' if sign > 0 else '-'} \\int_{{{fmt(lo)}}}^{{{fmt(hi)}}} [{latex(s['f_expr'])} - ({latex(s['g_expr'])})]\\,dx$.",
    )
    answer = f"$A = \\int_{{{fmt(lo)}}}^{{{fmt(hi)}}} ({'f(x)' if sign > 0 else 'g(x)'} - {'g(x)' if sign > 0 else 'f(x)'})\\,dx$"
    return statement, hints, steps, answer


# --------------------------------------------------------------------------
# Calculus: first-order linear ODE  y' = k·y + m,  equilibrium y* = −m/k,
# solution y(x) = y* + (y₀ − y*)·e^{k(x−x₀)} via the shift u = y − y*.
# --------------------------------------------------------------------------

def _ode_solution_value(s: dict[str, Any], xval: Rational):
    from sympy import exp as _exp

    return s["y_eq"] + (s["y0"] - s["y_eq"]) * _exp(s["k"] * (xval - s["x0"]))


def _sample_ode(rng: random.Random, difficulty: int, constraint: str,
                lens: str | None = None) -> dict[str, Any]:
    k_pool = [Rational(v) for v in
              (["1", "-1", "2", "-2"] if difficulty == 1
               else ["1", "-1", "2", "-2", "3", "-3", "1/2", "-1/2"])]
    for _ in range(300):
        k = rng.choice(k_pool)
        if constraint == "stable_equilibrium" and k >= 0:
            continue
        if constraint == "unstable_equilibrium" and k <= 0:
            continue
        y_eq = rng.choice([Rational(v) for v in ["-2", "-1", "0", "1", "2", "3"]])
        if constraint == "constant_solution":
            y0 = y_eq
        else:
            y0 = y_eq + rng.choice([Rational(v) for v in ["-3", "-2", "-1", "1", "2", "3"]])
        x0 = rng.choice([Rational(v) for v in ["0", "0", "1"]])
        eval_x = x0 + rng.choice([Rational(v) for v in ["1", "2", "3", "-1"]])
        return {"k": k, "y_eq": y_eq, "y0": y0, "x0": x0, "eval_x": eval_x,
                "m": -k * y_eq}
    raise GenerationError(f"could not sample ODE for constraint {constraint!r}")


def _ode_parameters(s: dict[str, Any]) -> dict[str, Any]:
    return {
        "k": rat_str(s["k"]), "y_eq": rat_str(s["y_eq"]), "m": rat_str(s["m"]),
        "y0": rat_str(s["y0"]), "x0": rat_str(s["x0"]),
        "eval_x": rat_str(s["eval_x"]),
        # redundant: solution value at the evaluation point (oracle cross-check)
        "eval_value": str(_ode_solution_value(s, s["eval_x"])),
    }


def _ode_solution_latex(s: dict[str, Any]) -> str:
    from sympy import exp as _exp

    dev = s["y0"] - s["y_eq"]
    if s["x0"] == 0:
        expr = s["y_eq"] + dev * _exp(s["k"] * X)
    else:
        expr = s["y_eq"] + dev * _exp(s["k"] * (X - s["x0"]))
    return latex(expr.expand())


def _build_ode_solve(s, meta):
    k, y_eq = s["k"], s["y_eq"]
    dev = s["y0"] - s["y_eq"]
    statement = (
        f"Solve the initial value problem $y' = {fmt(k)}y + ({fmt(s['m'])})$ with "
        f"$y({fmt(s['x0'])}) = {fmt(s['y0'])}$ exactly."
        f"{_constraint_note(meta['constraint'])}"
    )
    hints = (
        f"Shift to equilibrium: with $y^* = {fmt(y_eq)}$ a constant solution, substitute $u = y - y^*$ to get the separable equation $u' = {fmt(k)}u$.",
        "Then $u(x) = u(x_0)e^{k(x-x_0)}$; translate back and impose the initial condition.",
    )
    steps = (
        f"Constant solutions satisfy $0 = {fmt(k)}y + ({fmt(s['m'])})$, giving the equilibrium $y^* = {fmt(y_eq)}$. Let $u = y - {fmt(y_eq)}$: then $u' = {fmt(k)}u$.",
        f"Separate: $\\frac{{du}}{{u}} = {fmt(k)}\\,dx$, so $u(x) = C e^{{{fmt(k)}(x - ({fmt(s['x0'])}))}}$ in a form anchored at $x_0 = {fmt(s['x0'])}$.",
        f"Initial condition: $u({fmt(s['x0'])}) = {fmt(s['y0'])} - ({fmt(y_eq)}) = {fmt(dev)}$, fixing $C = {fmt(dev)}$.",
        f"Therefore $y(x) = {_ode_solution_latex(s)}$.",
    )
    answer = f"$y(x) = {_ode_solution_latex(s)}$"
    return statement, hints, steps, answer


def _build_ode_slope_at_point(s, meta):
    from sympy import exp as _exp

    x_eval = s["eval_x"]
    y_val = _ode_solution_value(s, x_eval)
    slope = s["k"] * y_val + s["m"]
    statement = (
        f"The function $y$ solves $y' = {fmt(s['k'])}y + ({fmt(s['m'])})$ with "
        f"$y({fmt(s['x0'])}) = {fmt(s['y0'])}$. Find $y({fmt(x_eval)})$ and the slope "
        f"$y'({fmt(x_eval)})$ exactly (as expressions in $e$)."
        f"{_constraint_note(meta['constraint'])}"
    )
    hints = (
        "You need the solution first (shift to equilibrium), or use the equation itself: once $y$ at the point is known, the slope is one substitution.",
        f"The solution is $y(x) = {_ode_solution_latex(s)}$; exponent arithmetic at $x = {fmt(x_eval)}$ gives a power of $e$.",
    )
    steps = (
        f"Solution (equilibrium shift): $y(x) = {_ode_solution_latex(s)}$.",
        f"At $x = {fmt(x_eval)}$: $y({fmt(x_eval)}) = {latex(y_val)}$.",
        f"Slope from the equation: $y'({fmt(x_eval)}) = {fmt(s['k'])} \\cdot {latex(y_val)} + ({fmt(s['m'])}) = {latex(slope)}$.",
    )
    answer = f"$y({fmt(x_eval)}) = {latex(y_val)}$; $y'({fmt(x_eval)}) = {latex(slope)}$"
    return statement, hints, steps, answer


def _build_ode_long_term(s, meta):
    k = s["k"]
    if s["y0"] == s["y_eq"]:
        behaviour = (f"$y$ is the constant equilibrium solution: $y(x) = {fmt(s['y_eq'])}$ for all $x$. "
                     "Neither attracting nor repelling in practice — it never leaves.")
        verdict = f"constant solution $y \\equiv {fmt(s['y_eq'])}$"
    elif k < 0:
        behaviour = (f"Since $k = {fmt(k)} < 0$, $e^{{k(x-x_0)}} \\to 0$ as $x \\to \\infty$, so "
                     f"$y(x) \\to {fmt(s['y_eq'])}$: the equilibrium is stable (attracting).")
        verdict = f"$y \\to {fmt(s['y_eq'])}$ as $x \\to \\infty$ (stable equilibrium)"
    else:
        behaviour = (f"Since $k = {fmt(k)} > 0$, $|e^{{k(x-x_0)}}| \\to \\infty$ and the deviation "
                     f"${fmt(s['y0'] - s['y_eq'])}$ is amplified: $|y(x)| \\to \\infty$ — the equilibrium "
                     f"$y = {fmt(s['y_eq'])}$ is unstable (repelling) unless started exactly on it.")
        verdict = f"$|y| \\to \\infty$ as $x \\to \\infty$ (unstable equilibrium)"
    statement = (
        f"The function $y$ solves $y' = {fmt(k)}y + ({fmt(s['m'])})$ with "
        f"$y({fmt(s['x0'])}) = {fmt(s['y0'])}$. Describe the long-term behaviour of "
        f"$y$ as $x \\to \\infty$ and classify the equilibrium."
        f"{_constraint_note(meta['constraint'])}"
    )
    hints = (
        f"The solution is $y(x) = {_ode_solution_latex(s)}$ — long-term behaviour is just the fate of the exponential term.",
        "The sign of $k$ alone decides stability; the initial deviation decides whether anything moves at all.",
    )
    steps = (
        f"Equilibrium shift gives $y(x) = {_ode_solution_latex(s)}$.",
        behaviour,
    )
    answer = verdict
    return statement, hints, steps, answer


def _build_ode_doubling_time(s, meta):
    k = s["k"]
    if s["y0"] == s["y_eq"] or k == 0:
        steps = ("The deviation from equilibrium is identically $0$, so there is no doubling/halving clock — the solution is constant.",)
        answer = "no doubling/halving time (constant solution)"
        statement = (
            f"The function $y$ solves $y' = {fmt(k)}y + ({fmt(s['m'])})$ with "
            f"$y({fmt(s['x0'])}) = {fmt(s['y0'])}$. How long does the deviation from "
            f"equilibrium take to double or halve?{_constraint_note(meta['constraint'])}"
        )
        hints = ("Look at the deviation $y - y^*$ first: if it starts at $0$ it stays there.",)
        return statement, hints, steps, answer
    growing = k > 0
    target = Rational(2) if growing else Rational(1, 2)
    delta = abs(log(target) / k)
    statement = (
        f"The deviation $u = y - {fmt(s['y_eq'])}$ for $y' = {fmt(k)}y + ({fmt(s['m'])})$ "
        f"satisfies $u(x) = {fmt(s['y0'] - s['y_eq'])} e^{{{fmt(k)}(x-({fmt(s['x0'])}))}}$. "
        f"After how long does $|u|$ {'double' if growing else 'halve'}? Give an exact "
        f"value ($\\ln 2$ form) and a decimal approximation."
        f"{_constraint_note(meta['constraint'])}"
    )
    hints = (
        f"Solve $e^{{{fmt(k)}\\Delta}} = {fmt(target)}$ for the elapsed $\\Delta$: take natural logs.",
        "Multiply the step by repeated doubling/halving to sanity-check multiples.",
    )
    steps = (
        f"$|u|$ is multiplied by $e^{{{fmt(k)}\\Delta}}$ after elapsed $\\Delta$. Set $e^{{{fmt(k)}\\Delta}} = {fmt(target)}$.",
        f"Take $\\ln$: ${fmt(k)}\\Delta = \\ln({fmt(target)})$, so $\\Delta = {latex(delta)} \\approx {float(delta.evalf()):.4f}$.",
    )
    answer = (f"{'doubling' if growing else 'halving'} time $\\Delta = {latex(delta)} \\approx {float(delta.evalf()):.4f}$")
    return statement, hints, steps, answer


# --------------------------------------------------------------------------
# Calculus lenses on the pre-existing function structures.
# Same objects, new role for calculus: derivative/integral/limit views.
# --------------------------------------------------------------------------

def _build_rational_limit_at_hole(s, meta):
    feats = s["features"]
    hole_root, hole_limit = feats["holes"][0]
    nc, dc = _root_counts(s["num_roots"]), _root_counts(s["den_roots"])
    simp_num = [r for r in sorted(nc) for _ in range(max(nc[r] - dc.get(r, 0), 0))]
    simp_den = [r for r in sorted(dc) for _ in range(max(dc[r] - nc.get(r, 0), 0))]
    p_simp = _poly_from_roots(s["lead"], simp_num) if simp_num else Rational(0)
    q_simp = _poly_from_roots(Rational(1), simp_den) if simp_den else Rational(1)
    statement = (
        f"Let $f(x) = {_factored_latex(s['lead'], s['num_roots'], s['den_roots'])}$. "
        f"The function is not defined at $x = {fmt(hole_root)}$ (a removable hole). "
        f"Find $\\lim_{{x \\to {fmt(hole_root)}}} f(x)$."
        f"{_constraint_note(meta['constraint'])}"
    )
    hints = (
        "Direct substitution gives $0/0$ — useless. Factor and cancel the common factor first, then substitute into the simplified function.",
        "The limit is the simplified function's value at the hole (the function itself stays undefined there).",
    )
    steps = (
        f"Substituting $x = {fmt(hole_root)}$ gives $0/0$: numerator and denominator both vanish (common factor $(x - ({fmt(hole_root)}))$).",
        f"Cancel the common factor(s): where defined, $f(x) = \\frac{{{latex(p_simp)}}}{{{latex(q_simp)}}}$.",
        f"Now substitute: $\\lim_{{x \\to {fmt(hole_root)}}} f(x) = {fmt(hole_limit)}$ (the simplified value; $f({fmt(hole_root)})$ itself remains undefined).",
    )
    answer = f"$\\lim_{{x \\to {fmt(hole_root)}}} f(x) = {fmt(hole_limit)}$"
    return statement, hints, steps, answer


def _build_rational_derivative(s, meta):
    from sympy import diff as _diff

    pt = s["eval_points"][0]
    dexpr = _diff(s["P"] / s["Q"], X)
    dexpr_simpl = dexpr.simplify()
    from sympy import diff as _d2
    p_val, q_val = s["P"].subs(X, pt), s["Q"].subs(X, pt)
    pp_val, qp_val = _d2(s["P"], X).subs(X, pt), _d2(s["Q"], X).subs(X, pt)
    d_val = dexpr_simpl.subs(X, pt)
    statement = (
        f"Let $f(x) = {_factored_latex(s['lead'], s['num_roots'], s['den_roots'])}$. "
        f"Find $f'(x)$ (simplified) and the exact value $f'({fmt(pt)})$."
        f"{_constraint_note(meta['constraint'])}"
    )
    hints = (
        "Quotient rule: $f' = (P'Q - PQ')/Q^2$ with $P, Q$ the numerator and denominator polynomials — differentiate each first.",
        f"For the numeric value you only need $P, Q, P', Q'$ at $x = {fmt(pt)}$.",
    )
    steps = (
        f"Write $f = P/Q$ with $P(x) = {latex(s['P'])}$ and $Q(x) = {latex(s['Q'])}$.",
        f"Quotient rule, simplified: $f'(x) = {latex(dexpr_simpl)}$.",
        f"At $x = {fmt(pt)}$: $P = {fmt(p_val)}$, $Q = {fmt(q_val)}$, $P' = {fmt(pp_val)}$, $Q' = {fmt(qp_val)}$, so "
        f"$f'({fmt(pt)}) = \\frac{{({fmt(pp_val)})({fmt(q_val)}) - ({fmt(p_val)})({fmt(qp_val)})}}{{({fmt(q_val)})^2}} = {fmt(d_val) if d_val.is_Rational else latex(d_val)}$.",
    )
    answer = f"$f'(x) = {latex(dexpr_simpl)}$; $f'({fmt(pt)}) = {fmt(d_val) if d_val.is_Rational else latex(d_val)}$"
    return statement, hints, steps, answer


def _build_exp_derivative(s, meta):
    from sympy import diff as _diff

    pt = s["eval_points"][0]
    dexpr = _diff(s["expr"], X)
    d_val = dexpr.subs(X, pt).simplify()
    statement = (
        f"Let $f(x) = {latex(s['expr'])}$. Differentiate: find $f'(x)$ and the exact "
        f"value $f'({fmt(pt)})$ (expressions in $\\ln({fmt(s['b'])})$ are expected)."
        f"{_constraint_note(meta['constraint'])}"
    )
    hints = (
        f"Differentiating $b^{{x}}$ brings down $\\ln b$: $\\frac{{d}}{{dx}} {fmt(s['b'])}^{{x-h}} = \\ln({fmt(s['b'])}) \\cdot {fmt(s['b'])}^{{x-h}}$; constants vanish.",
        "Chain rule with inner derivative $1$ from $(x-h)$ — no extra factor here.",
    )
    steps = (
        f"$f(x) = {fmt(s['a'])} \\cdot {fmt(s['b'])}^{{x-({fmt(s['h'])})}} + ({fmt(s['d'])})$: only the exponential term differentiates.",
        f"$f'(x) = {fmt(s['a'])} \\ln({fmt(s['b'])}) \\cdot {fmt(s['b'])}^{{x-({fmt(s['h'])})}} = {latex(dexpr)}$.",
        f"At $x = {fmt(pt)}$: $f'({fmt(pt)}) = {latex(d_val)}$.",
    )
    answer = f"$f'(x) = {latex(dexpr)}$; $f'({fmt(pt)}) = {latex(d_val)}$"
    return statement, hints, steps, answer


def _build_exp_integral(s, meta):
    from sympy import integrate as _integrate

    lo, hi = sorted(s["eval_points"])
    anti = _integrate(s["expr"], X)
    value = (anti.subs(X, hi) - anti.subs(X, lo)).simplify()
    statement = (
        f"Evaluate $\\int_{{{fmt(lo)}}}^{{{fmt(hi)}}} {latex(s['expr'])}\\,dx$ exactly "
        f"(your answer will involve $\\ln({fmt(s['b'])})$ in a denominator)."
        f"{_constraint_note(meta['constraint'])}"
    )
    hints = (
        f"Antiderivative of ${fmt(s['b'])}^{{x}}$ is ${fmt(s['b'])}^{{x}} / \\ln({fmt(s['b'])})$ — division by the log of the base, not multiplication.",
        "The constant term integrates to $d\\cdot x$; then Fundamental Theorem: top minus bottom.",
    )
    steps = (
        f"An antiderivative is $F(x) = {latex(anti)}$.",
        f"$F({fmt(hi)}) - F({fmt(lo)}) = {latex(anti.subs(X, hi))} - ({latex(anti.subs(X, lo))})$.",
        f"Simplifying (collect the $1/\\ln({fmt(s['b'])})$ terms): the integral equals ${latex(value)}$.",
    )
    answer = f"$\\int_{{{fmt(lo)}}}^{{{fmt(hi)}}} f(x)\\,dx = {latex(value)}$"
    return statement, hints, steps, answer


def _build_trig_derivative(s, meta):
    from sympy import diff as _diff

    xc = s["eval_coeffs"][0]
    dexpr = _diff(s["expr"], X)
    x_latex = "0" if xc == 0 else f"{fmt(xc)}\\pi"
    d_val = dexpr.subs(X, xc * pi).simplify()
    statement = (
        f"Let $f(x) = {latex(s['expr'])}$. Differentiate: find $f'(x)$ and the exact "
        f"value $f'({x_latex})$ (special-angle value)."
        f"{_constraint_note(meta['constraint'])}"
    )
    hints = (
        f"Chain rule: derivative of ${s['form']}(Bx + \\phi\\pi)$ is $B$ times the complementary trig function — for ${s['form']}$ that's ${'cos' if s['form'] == 'sin' else '-sin'}$.",
        "The constant midline term vanishes.",
    )
    steps = (
        f"$f'(x) = {latex(dexpr)}$ (amplitude $A$ and frequency $B = {fmt(s['b_freq'])}$ multiply the complementary function).",
        f"At $x = {x_latex}$ the argument is ${fmt(s['b_freq'] * xc + s['phi'])}\\pi$, a special angle.",
        f"So $f'({x_latex}) = {latex(d_val)}$.",
    )
    answer = f"$f'(x) = {latex(dexpr)}$; $f'({x_latex}) = {latex(d_val)}$"
    return statement, hints, steps, answer


def _build_trig_integral(s, meta):
    from sympy import integrate as _integrate

    b, d = s["b_freq"], s["d"]
    period_coeff = Rational(2) / b
    anti = _integrate(s["expr"], X)
    value = (anti.subs(X, period_coeff * pi) - anti.subs(X, 0)).simplify()
    statement = (
        f"Evaluate $\\int_{{0}}^{{{fmt(period_coeff)}\\pi}} {latex(s['expr'])}\\,dx$ "
        f"exactly (one full period).{_constraint_note(meta['constraint'])}"
    )
    hints = (
        "An antiderivative of the trig part at the two bounds differs by a whole period — its values there are equal, so only the constant term survives.",
        "Integral over one period = midline × period for a pure sinusoid-plus-constant.",
    )
    steps = (
        f"An antiderivative is $F(x) = {latex(anti)}$.",
        f"The trig part of $F$ is periodic with period ${fmt(period_coeff)}\\pi$, so its values at $0$ and ${fmt(period_coeff)}\\pi$ cancel in $F({fmt(period_coeff)}\\pi) - F(0)$.",
        f"Remains $D \\cdot {fmt(period_coeff)}\\pi = {latex(value)}$ (with $D = {fmt(d)}$).",
    )
    answer = f"$\\int_{{0}}^{{{fmt(period_coeff)}\\pi}} f(x)\\,dx = {latex(value)}$"
    return statement, hints, steps, answer


# --------------------------------------------------------------------------
# Algebra rules: exponents.  Expressions are products of power factors;
# the simplified form is the per-base exponent sum (exact rationals).
# --------------------------------------------------------------------------

def _render_power_factors(factors: list[dict[str, Any]]) -> str:
    parts = []
    for f in factors:
        base = f["base"]
        exp = f["exp"]
        outer = int(f["outer"])
        if exp == "k":
            core = f"{base}^{{k}}"
        elif Rational(exp) == 1:
            core = f"{base}"
        else:
            core = f"{base}^{{{fmt(Rational(exp))}}}"
        if outer != 1:
            core = f"({core})^{{{outer}}}"
        parts.append(core)
    return " \\cdot ".join(parts) if parts else "1"


def _render_simplified_targets(targets: dict[str, Rational]) -> str:
    num, den = [], []
    for base, exp in targets.items():
        if exp == 0:
            continue
        term = f"{base}" if abs(exp) == 1 else f"{base}^{{{fmt(abs(exp))}}}"
        (num if exp > 0 else den).append(term)
    num_s = " \\cdot ".join(num) if num else "1"
    if not den:
        return num_s
    return f"\\frac{{{num_s}}}{{{' \\cdot '.join(den)}}}"


def _perfect_root(base: int, denom: int) -> int | None:
    if denom == 1:
        return base
    guess = round(base ** (1.0 / denom))
    for cand in range(max(0, guess - 2), guess + 3):
        if cand ** denom == base:
            return cand
    return None


def _exponent_satisfies(factors: list[dict[str, Any]], constraint: str) -> bool:
    exps = [f["exp"] for f in factors if f["exp"] != "k"]
    if constraint == "none":
        return True
    if constraint == "negative_exponents":
        return any(Rational(e) < 0 for e in exps)
    if constraint == "fractional_exponents":
        return any(Rational(e).q != 1 for e in exps)
    if constraint == "nested_powers":
        return any(int(f["outer"]) != 1 for f in factors)
    if constraint == "numeric_bases":
        return all(str(f["base"]).isdigit() for f in factors)
    return False


def _sample_exponents(rng: random.Random, difficulty: int, constraint: str,
                      lens: str | None = None) -> dict[str, Any]:
    if lens == "expansion":
        from math import comb as _comb2

        coeff_pool = [Rational(v) for v in ["-3", "-2", "-1", "1", "2", "3", "-1/2", "1/2"]]
        if difficulty >= 2:
            coeff_pool += [Rational(v) for v in ["3/2", "-3/2"]]
        for _ in range(600):
            u = rng.choice(coeff_pool)
            v = rng.choice(coeff_pool)
            var1, var2 = rng.sample(["x", "y", "z"], 2)
            n_pow = rng.choice([2] if difficulty == 1 else [2, 3, 3, 4])
            def _exp_ok() -> bool:
                if constraint == "negative_exponents":
                    return u < 0 or v < 0
                if constraint == "fractional_exponents":
                    return u.q != 1 or v.q != 1
                if constraint == "nested_powers":
                    return True  # the outer power n >= 2 is the nesting
                if constraint == "numeric_bases":
                    return u.q == 1 and v.q == 1  # numeric integer coefficients
                return True
            if not _exp_ok():
                continue
            expanded_terms = []
            for k in range(n_pow + 1):
                expanded_terms.append({
                    "coeff": _comb2(n_pow, k) * u ** (n_pow - k) * v ** k,
                    "p1": n_pow - k, "p2": k,
                })
            # rendered answer string (also stored for the builder)
            pieces = []
            for t in expanded_terms:
                coeff_abs = abs(t["coeff"])
                body = ""
                if t["p1"]:
                    body += var1 + (f"^{{{t['p1']}}}" if t["p1"] > 1 else "")
                if t["p2"]:
                    body += var2 + (f"^{{{t['p2']}}}" if t["p2"] > 1 else "")
                term_txt = body if coeff_abs == 1 else f"{fmt(coeff_abs)}{body}"
                if not pieces:
                    pieces.append(term_txt if t["coeff"] >= 0 else f"-{term_txt}")
                else:
                    pieces.append(f"+ {term_txt}" if t["coeff"] >= 0 else f"- {term_txt}")
            return {
                "factors": [], "targets": {}, "bases": [var1, var2],
                "eval_value": None, "unknown_index": None, "unknown_value": None,
                "options": None, "correct_index": None,
                "binomial": {"u": u, "v": v, "var1": var1, "var2": var2,
                             "n": n_pow, "expanded_terms": expanded_terms},
                "expanded_latex": " ".join(pieces),
            }
        raise GenerationError("could not sample binomial expansion")
    if lens == "evaluate" or constraint == "numeric_bases":
        base_pool = ["2", "3", "4", "5", "8", "9", "16", "25", "27"]
    else:
        base_pool = ["x", "y", "z", "2", "3", "5"]
    exp_pool = [Rational(v) for v in ["-3", "-2", "-1", "1", "2", "3", "-1/2", "1/2"]]
    if difficulty >= 2:
        exp_pool += [Rational(v) for v in ["-5/2", "-3/2", "3/2", "5/2"]]
    if difficulty == 3:
        exp_pool += [Rational(v) for v in ["-4/3", "-2/3", "-1/3", "4/3", "2/3", "1/3"]]
    outer_pool = [1, 1, 1, 2] if difficulty == 1 else [1, 1, 1, 2, 3]
    denom_cap = 3 if difficulty == 3 else 2
    for _ in range(900):
        n_bases = rng.choice([1, 2] if difficulty == 1 else [1, 2, 2, 3])
        bases = rng.sample(base_pool, n_bases)
        if lens == "missing_exponent" and constraint != "numeric_bases" and "x" not in bases:
            bases[-1] = "x"
            bases = list(dict.fromkeys(bases))
        factors: list[dict[str, Any]] = []
        for base in bases:
            for _j in range(rng.choice([1, 2, 2, 3])):
                exp = rng.choice(exp_pool)
                outer = rng.choice(outer_pool)
                if exp == 1:
                    outer = 1
                factors.append({"base": base, "exp": exp, "outer": outer})
        if len(factors) < 2:
            continue
        targets: dict[str, Rational] = {b: Rational(0) for b in bases}
        for f in factors:
            targets[f["base"]] += Rational(f["exp"]) * int(f["outer"])
        if any(t.q > denom_cap or abs(t) > 6 for t in targets.values()):
            continue
        if all(t == 0 for t in targets.values()):
            continue
        unsimplified = (len(factors) > len(bases)
                        or any(int(f["outer"]) != 1 for f in factors)
                        or any(Rational(f["exp"]) < 0 for f in factors))
        if lens == "simplify" and not unsimplified:
            continue
        if lens == "missing_exponent" and not any(int(f["outer"]) == 1 for f in factors):
            continue
        eval_value = None
        if lens == "evaluate":
            value = Rational(1)
            ok = True
            for f in factors:
                root = _perfect_root(int(f["base"]), Rational(f["exp"]).q)
                if root is None:
                    ok = False
                    break
                value *= Rational(root) ** (Rational(f["exp"]).p * int(f["outer"]))
            if not ok or value == 0:
                continue
            eval_value = value
        if not _exponent_satisfies(factors, constraint):
            continue
        rng.shuffle(factors)
        sampled: dict[str, Any] = {
            "factors": factors, "targets": targets, "bases": bases,
            "eval_value": eval_value, "unknown_index": None, "unknown_value": None,
            "options": None, "correct_index": None,
        }
        if lens == "missing_exponent":
            candidates = [i for i, f in enumerate(factors) if int(f["outer"]) == 1]
            # the unknown factor must not be the sole witness for the
            # constraint (e.g. the only fractional exponent), or the oracle
            # constraint check on the displayed factors would fail
            preserving = []
            for i in candidates:
                trial = [{**f, "exp": "k"} if j == i else f
                         for j, f in enumerate(factors)]
                if _exponent_satisfies(trial, constraint):
                    preserving.append(i)
            if not preserving:
                continue
            idx = rng.choice(preserving)
            sampled["unknown_index"] = idx
            sampled["unknown_value"] = Rational(factors[idx]["exp"])
            factors[idx] = {**factors[idx], "exp": "k"}
        if lens == "equivalent":
            options: list[dict[str, Rational]] = [dict(targets)]
            seen = {tuple(sorted((b, str(v)) for b, v in targets.items()))}
            tries = 0
            while len(options) < 4 and tries < 60:
                tries += 1
                mutated = dict(targets)
                base = rng.choice(bases)
                mutated[base] = mutated[base] + rng.choice([Rational(1), Rational(-1)])
                key = tuple(sorted((b, str(v)) for b, v in mutated.items()))
                if key not in seen and mutated[base].q <= 3:
                    seen.add(key)
                    options.append(mutated)
            if len(options) < 4:
                continue
            rng.shuffle(options)
            sampled["options"] = options
            sampled["correct_index"] = next(
                i for i, opt in enumerate(options) if opt == targets)
        return sampled
    raise GenerationError(f"could not sample exponent expression for constraint {constraint!r}")


def _exponents_parameters(s: dict[str, Any]) -> dict[str, Any]:
    return {
        "factors": [
            {"base": f["base"],
             "exp": "k" if f["exp"] == "k" else rat_str(f["exp"]),
             "outer": int(f["outer"])}
            for f in s["factors"]
        ],
        "targets": {b: rat_str(v) for b, v in s["targets"].items()},
        "eval_value": (None if s["eval_value"] is None else rat_str(s["eval_value"])),
        "unknown_index": s["unknown_index"],
        "unknown_value": (None if s["unknown_value"] is None else rat_str(s["unknown_value"])),
        "options": (None if s["options"] is None else [
            {b: rat_str(v) for b, v in opt.items()} for opt in s["options"]]),
        "correct_index": s["correct_index"],
        "binomial": (None if s.get("binomial") is None else {
            "u": rat_str(s["binomial"]["u"]), "v": rat_str(s["binomial"]["v"]),
            "var1": s["binomial"]["var1"], "var2": s["binomial"]["var2"],
            "n": int(s["binomial"]["n"]),
            "expanded_terms": [
                {"coeff": rat_str(t["coeff"]), "p1": int(t["p1"]), "p2": int(t["p2"])}
                for t in s["binomial"]["expanded_terms"]],
        }),
        "expanded_latex": s.get("expanded_latex"),
    }


def _base_contributions(s: dict[str, Any], base: str, skip_index: int | None = None):
    parts = []
    total = Rational(0)
    for i, f in enumerate(s["factors"]):
        if f["base"] != base or i == skip_index or f["exp"] == "k":
            continue
        contrib = Rational(f["exp"]) * int(f["outer"])
        total += contrib
        rendered = _render_power_factors([f])
        if int(f["outer"]) != 1:
            rendered += f" \\to {fmt(contrib)}"
        parts.append((rendered, contrib))
    return parts, total


def _build_exp_simplify(s, meta):
    steps = []
    for base in s["targets"]:
        parts, total = _base_contributions(s, base)
        if not parts:
            continue
        joined = " + ".join(f"({term})" if " \\to " in term or term.startswith("-") else term
                            for term, _c in parts)
        steps.append(f"Base ${base}$: exponents add (power-of-a-power multiplies): {joined} $= {fmt(total)}$.")
    steps.append("Collect each base; move negative exponents to the denominator to finish in positive-exponent form.")
    statement = (
        f"Simplify ${ _render_power_factors(s['factors'])}$ using the exponent rules, "
        f"writing the result with positive exponents only."
        f"{_constraint_note(meta['constraint'])}"
    )
    hints = (
        "Same base? Add exponents (product rule) or subtract (quotient rule). Power of a power? Multiply exponents first.",
        "Finish by moving any negative-exponent factors across the fraction bar flipping the sign of the exponent.",
    )
    answer = f"${_render_simplified_targets(s['targets'])}$"
    return statement, hints, tuple(steps), answer


def _build_exp_evaluate(s, meta):
    steps = []
    for f in s["factors"]:
        base_i = int(f["base"])
        exp = Rational(f["exp"])
        root = _perfect_root(base_i, exp.q)
        value = Rational(root) ** (exp.p * int(f["outer"]))
        steps.append(f"${_render_power_factors([f])} = {fmt(value)}$" + (" (root first, then the power)" if exp.q != 1 else ""))
    joined = " \\cdot ".join(fmt(v) for v in
                              [Rational(_perfect_root(int(f["base"]), Rational(f["exp"]).q))
                               ** (Rational(f["exp"]).p * int(f["outer"])) for f in s["factors"]])
    steps.append(f"Multiply: ${joined} = {fmt(s['eval_value'])}$.")
    statement = (
        f"Evaluate ${ _render_power_factors(s['factors'])}$ exactly as a rational number."
        f"{_constraint_note(meta['constraint'])}"
    )
    hints = (
        "Fractional exponents are roots: evaluate each root/power factor first (every piece here is a perfect power), then multiply.",
        "Negative exponents become reciprocals at the end — keep everything as exact fractions.",
    )
    answer = f"${_render_power_factors(s['factors'])} = {fmt(s['eval_value'])}$"
    return statement, hints, tuple(steps), answer


def _build_exp_missing_exponent(s, meta):
    idx = s["unknown_index"]
    unknown_factor = s["factors"][idx]
    base = unknown_factor["base"]
    target_base = s["targets"][base]
    _parts, known_sum = _base_contributions(s, base, skip_index=idx)
    statement = (
        f"The expression ${_render_power_factors(s['factors'])}$ simplifies to "
        f"${_render_simplified_targets(s['targets'])}$. Find $k$."
        f"{_constraint_note(meta['constraint'])}"
    )
    hints = (
        f"Focus only on base ${base}$: its known exponents add to ${fmt(known_sum)}$, then $k$ must bring the total to ${fmt(target_base)}$.",
        "Other bases cancel out of the equation — they are already correct on both sides.",
    )
    steps = (
        f"For base ${base}$, the known factors contribute exponent ${fmt(known_sum)}$ in total.",
        f"Adding the unknown: ${fmt(known_sum)} + k = {fmt(target_base)}$.",
        f"So $k = {fmt(s['unknown_value'])}$.",
    )
    answer = f"$k = {fmt(s['unknown_value'])}$"
    return statement, hints, steps, answer


def _build_exp_equivalent(s, meta):
    letters = ["A", "B", "C", "D"]
    options_txt = "\n".join(
        f"{letters[i]}. ${_render_simplified_targets(opt)}$"
        for i, opt in enumerate(s["options"])
    )
    steps = []
    for base in s["targets"]:
        parts, total = _base_contributions(s, base)
        if parts:
            steps.append(f"Base ${base}$: total exponent ${fmt(total)}$.")
    steps.append(f"Simplified form: ${_render_simplified_targets(s['targets'])}$ — that is option {letters[s['correct_index']]}.")
    statement = (
        f"Which of the following is equivalent to "
        f"${_render_power_factors(s['factors'])}$?\n\n{options_txt}"
        f"{_constraint_note(meta['constraint'])}"
    )
    hints = (
        "Simplify base by base (add exponents for products, multiply for powers of powers) and compare with each option.",
        "Eliminate options whose exponent for any single base disagrees with your total.",
    )
    answer = f"option {letters[s['correct_index']]}: ${_render_simplified_targets(s['targets'])}$"
    return statement, hints, tuple(steps), answer


# --------------------------------------------------------------------------
# Algebra rules: radicals.  Terms are c·ⁿ√R; extraction pulls perfect
# nth powers out of R (prime exponents ≥ n), leaving a power-free core.
# --------------------------------------------------------------------------

def _extract_radical(coeff: Rational, index: int, radicand: int) -> tuple[Rational, int, int]:
    """(new coeff, extracted factor s, power-free core) for coeff·ⁿ√radicand."""
    from sympy import factorint

    s_val, core = 1, 1
    for prime, exp_e in factorint(radicand).items():
        s_val *= int(prime) ** (exp_e // index)
        core *= int(prime) ** (exp_e % index)
    return coeff * s_val, s_val, core


def _radical_abs_latex(coeff: Any, index: int, radicand: int) -> str:
    coeff = abs(Rational(coeff))
    if radicand == 1:
        return fmt(coeff)
    root = f"\\sqrt{{{radicand}}}" if index == 2 else f"\\sqrt[{index}]{{{radicand}}}"
    return root if coeff == 1 else f"{fmt(coeff)}{root}"


def _join_radical_terms(terms: list[dict[str, Any]], value_key: str = "radicand") -> str:
    pieces: list[str] = []
    for term in terms:
        coeff = Rational(term["coeff"])
        if coeff == 0:
            continue
        body = _radical_abs_latex(abs(coeff), int(term["index"]), int(term[value_key]))
        if not pieces:
            pieces.append(body if coeff > 0 else f"-{body}")
        else:
            pieces.append(f"+ {body}" if coeff > 0 else f"- {body}")
    return " ".join(pieces) if pieces else "0"


def _power_free_core(rng: random.Random, index: int) -> int:
    for _try in range(25):
        core = 1
        for prime in (2, 3, 5, 7, 11):
            if rng.random() < 0.45:
                core *= prime ** rng.randint(1, index - 1)
        if core == 1:
            core = rng.choice([2, 3, 5, 7])
        if core <= 60:
            return core
    return rng.choice([2, 3, 5, 7])


def _radical_coeff(rng: random.Random, difficulty: int) -> Rational:
    pool = ["-3", "-2", "-1", "1", "2", "3", "-1/2", "1/2"]
    if difficulty >= 2:
        pool += ["-3/2", "3/2"]
    return Rational(rng.choice(pool))


def _sample_radicals(rng: random.Random, difficulty: int, constraint: str,
                     lens: str | None = None) -> dict[str, Any]:
    from sympy import divisors as _divisors
    from sympy import factorint as _factorint

    def pick_index() -> int:
        return 3 if constraint == "cube_roots" else rng.choice([2, 2, 3])

    for _ in range(900):
        sampled: dict[str, Any] = {"op": lens, "terms": [], "numerator": None,
                                   "denominator": None, "numerator_coeff": None,
                                   "result_terms": []}
        if lens == "simplify":
            n_terms = rng.choice([1, 2] if difficulty == 1 else [1, 2, 2, 3])
            for _i in range(n_terms):
                index = pick_index()
                core = _power_free_core(rng, index)
                s_val = rng.choice([1, 1, 2, 3])
                radicand = core * s_val ** index
                if radicand > 600:
                    break
                sampled["terms"].append({"coeff": _radical_coeff(rng, difficulty),
                                         "index": index, "radicand": radicand})
            if len(sampled["terms"]) != n_terms or not sampled["terms"]:
                continue
            combined: dict[tuple[int, int], Rational] = {}
            order: list[tuple[int, int]] = []
            for term in sampled["terms"]:
                coeff_out, _s, core = _extract_radical(term["coeff"], term["index"],
                                                       term["radicand"])
                key = (term["index"], core)
                if key not in combined:
                    order.append(key)
                combined[key] = combined.get(key, Rational(0)) + coeff_out
            sampled["result_terms"] = [
                {"coeff": combined[k], "index": k[0], "core": k[1]}
                for k in order if combined[k] != 0
            ]
            if not sampled["result_terms"] or len(sampled["result_terms"]) > 3:
                continue
            expr_terms = sampled["terms"]
        elif lens == "product":
            index = pick_index()
            core = _power_free_core(rng, index)
            s_val = rng.choice([1, 2, 3])
            radicand_total = core * s_val ** index
            proper = [int(d) for d in _divisors(radicand_total) if 1 < int(d) < radicand_total]
            if not proper:
                continue
            r1 = rng.choice(proper)
            r2 = radicand_total // r1
            c1, c2 = _radical_coeff(rng, difficulty), _radical_coeff(rng, difficulty)
            sampled["terms"] = [{"coeff": c1, "index": index, "radicand": r1},
                                {"coeff": c2, "index": index, "radicand": r2}]
            sampled["result_terms"] = [{"coeff": c1 * c2 * s_val, "index": index, "core": core}]
            expr_terms = sampled["terms"]
        elif lens == "quotient":
            index = pick_index()
            core = _power_free_core(rng, index)
            s_val = rng.choice([1, 2, 3])
            used_primes = set(_factorint(core * s_val).keys())
            t_primes = [p for p in (2, 3, 5, 7, 11, 13) if p not in used_primes]
            if not t_primes:
                continue
            t_val = rng.choice(t_primes)
            u_radicand = core * s_val ** index
            v_radicand = t_val ** index
            common = rng.choice([1, 1, 2, 3])
            c_num = _radical_coeff(rng, difficulty)
            c_den = _radical_coeff(rng, difficulty)
            sampled["numerator"] = {"coeff": c_num, "index": index,
                                    "radicand": u_radicand * common}
            sampled["denominator"] = {"coeff": c_den, "index": index,
                                      "radicand": v_radicand * common}
            sampled["result_terms"] = [{
                "coeff": (c_num / c_den) * Rational(s_val, t_val),
                "index": index, "core": core,
            }]
            expr_terms = [sampled["numerator"], sampled["denominator"]]
        elif lens == "rationalize":
            index = pick_index()
            core = _power_free_core(rng, index)
            if core == 1:
                continue
            s_val = rng.choice([1, 1, 2])
            b_coeff = _radical_coeff(rng, difficulty)
            a_coeff = Rational(rng.choice(["-4", "-3", "-2", "-1", "1", "2", "3", "4"]
                                          + (["1/2", "-1/2"] if difficulty >= 2 else [])))
            sampled["numerator_coeff"] = a_coeff
            sampled["denominator"] = {"coeff": b_coeff, "index": index,
                                      "radicand": core * s_val ** index}
            sampled["result_terms"] = [{
                "coeff": a_coeff / (b_coeff * s_val * core),
                "index": index, "core": core ** (index - 1),
            }]
            sampled["rat_core"] = core
            sampled["rat_s"] = s_val
            expr_terms = [sampled["denominator"]]
        else:  # pragma: no cover - dispatch validates lens
            continue

        # constraint predicates over the sampled expression + result
        def _has_perfect_power(term) -> bool:
            return any(e >= term["index"] for e in _factorint(term["radicand"]).values())

        if constraint == "cube_roots" and not any(t["index"] == 3 for t in expr_terms):
            continue
        if constraint == "perfect_power_inside" and not any(
                _has_perfect_power(t) for t in expr_terms):
            continue
        if constraint == "single_radical_result" and len(sampled["result_terms"]) != 1:
            continue
        if constraint == "fractional_coefficient" and not any(
                Rational(t["coeff"]).q != 1 for t in expr_terms):
            continue
        if constraint == "fractional_coefficient" and lens == "rationalize" \
                and Rational(sampled["denominator"]["coeff"]).q == 1 \
                and Rational(sampled["numerator_coeff"]).q == 1:
            continue
        return sampled
    raise GenerationError(f"could not sample radicals for constraint {constraint!r}")


def _radicals_parameters(s: dict[str, Any]) -> dict[str, Any]:
    def term_params(t):
        return None if t is None else {"coeff": rat_str(t["coeff"]),
                                       "index": int(t["index"]),
                                       "radicand": int(t["radicand"])}
    return {
        "op": s["op"],
        "terms": [term_params(t) for t in s["terms"]],
        "numerator": term_params(s["numerator"]),
        "denominator": term_params(s["denominator"]),
        "numerator_coeff": (None if s["numerator_coeff"] is None
                            else rat_str(s["numerator_coeff"])),
        "result_terms": [
            {"coeff": rat_str(t["coeff"]), "index": int(t["index"]), "core": int(t["core"])}
            for t in s["result_terms"]
        ],
    }


def _build_rad_simplify(s, meta):
    expr_txt = _join_radical_terms(s["terms"])
    steps = []
    for term in s["terms"]:
        coeff_out, s_val, core = _extract_radical(term["coeff"], term["index"], term["radicand"])
        root_txt = _radical_abs_latex(1, term["index"], term["radicand"])
        core_txt = _radical_abs_latex(1, term["index"], core)
        if s_val > 1:
            steps.append(f"${_radical_abs_latex(term['coeff'], term['index'], term['radicand'])}$: "
                         f"factor out the perfect ${term['index']}$th power ${s_val}^{term['index']}$: "
                         f"${root_txt} = {s_val}{core_txt}$, giving {_radical_abs_latex(coeff_out, term['index'], core)} (with sign).")
        else:
            steps.append(f"${_radical_abs_latex(term['coeff'], term['index'], term['radicand'])}$ is already in lowest terms (no perfect ${term['index']}$th power inside).")
    if len(s["result_terms"]) < len(s["terms"]):
        steps.append("Combine like radicals (same index and core) by adding coefficients: "
                     f"${_join_radical_terms(s['result_terms'], value_key='core')}$.")
    statement = (
        f"Simplify ${expr_txt}$ completely (extract perfect $n$th powers; combine like radicals)."
        f"{_constraint_note(meta['constraint'])}"
    )
    hints = (
        "Factor the radicand and pull out perfect powers: for a square root, pairs of equal primes; for cube roots, triples.",
        "Like radicals (same root index and same core radicand) combine by adding coefficients — unlike ones stay separate.",
    )
    answer = f"${_join_radical_terms(s['result_terms'], value_key='core')}$"
    return statement, hints, tuple(steps), answer


def _build_rad_product(s, meta):
    t1, t2 = s["terms"]
    result = s["result_terms"][0]
    _coeff_out, s_val, _core = _extract_radical(Rational(1), t1["index"],
                                                t1["radicand"] * t2["radicand"])
    expr_txt = " \\cdot ".join(_join_radical_terms([t]) for t in s["terms"])
    statement = (
        f"Simplify the product ${expr_txt}$ (product rule for radicals, then extract)."
        f"{_constraint_note(meta['constraint'])}"
    )
    hints = (
        f"Same index ({t1['index']}): $\\sqrt[{t1['index']}]{{a}} \\cdot \\sqrt[{t1['index']}]{{b}} = \\sqrt[{t1['index']}]{{ab}}$ — multiply radicands, multiply coefficients.",
        "Then extract any perfect power from the combined radicand.",
    )
    steps = (
        f"Coefficients: ${fmt(t1['coeff'])} \\cdot {fmt(t2['coeff'])} = {fmt(t1['coeff'] * t2['coeff'])}$. Radicands: ${t1['radicand']} \\cdot {t2['radicand']} = {t1['radicand'] * t2['radicand']}$.",
        (f"The combined radicand hides the perfect power ${s_val}^{t1['index']}$: $\\sqrt[{t1['index']}]{{{t1['radicand'] * t2['radicand']}}} = {s_val}\\sqrt[{t1['index']}]{{{result['core']}}}$."
         if s_val > 1 else "The combined radicand has no perfect-power factor to extract."),
        f"Result: ${_join_radical_terms(s['result_terms'], value_key='core')}$.",
    )
    answer = f"${_join_radical_terms(s['result_terms'], value_key='core')}$"
    return statement, hints, steps, answer


def _build_rad_quotient(s, meta):
    num, den = s["numerator"], s["denominator"]
    result = s["result_terms"][0]
    from fractions import Fraction as _Frac
    frac_txt_num = _radical_abs_latex(num["coeff"], num["index"], num["radicand"])
    frac_txt_den = _radical_abs_latex(den["coeff"], den["index"], den["radicand"])
    statement = (
        f"Simplify $\\frac{{{frac_txt_num}}}{{{frac_txt_den}}}$ (quotient rule, then extract)."
        f"{_constraint_note(meta['constraint'])}"
    )
    hints = (
        f"Same index ({num['index']}): the quotient is the root of the quotient of radicands; reduce that fraction first.",
        "Extract perfect powers from what remains (denominator here is a perfect power, so it comes out whole).",
    )
    steps = (
        f"Radicand quotient: $\\frac{{{num['radicand']}}}{{{den['radicand']}}} = {fmt(Rational(num['radicand'], den['radicand']))}$ (reduced).",
        f"Coefficient quotient: ${fmt(num['coeff'])} / {fmt(den['coeff'])} = {fmt(Rational(num['coeff']) / Rational(den['coeff']))}$.",
        f"Extracting perfect powers from the reduced radicand leaves ${_join_radical_terms(s['result_terms'], value_key='core')}$.",
    )
    answer = f"${_join_radical_terms(s['result_terms'], value_key='core')}$"
    return statement, hints, steps, answer


def _build_rad_rationalize(s, meta):
    den = s["denominator"]
    a = s["numerator_coeff"]
    index, core, s_val = den["index"], s["rat_core"], s["rat_s"]
    multiplier = _radical_abs_latex(1, index, core ** (index - 1))
    statement = (
        f"Rationalize the denominator of "
        f"$\\frac{{{fmt(a)}}}{{{_radical_abs_latex(den['coeff'], index, den['radicand'])}}}$ "
        f"(give the equivalent expression with a rational denominator)."
        f"{_constraint_note(meta['constraint'])}"
    )
    hints = (
        f"Multiply numerator and denominator by ${multiplier}$ — the radicand that completes the denominator radicand to a perfect ${index}$th power.",
        "The denominator becomes the integer $b \\cdot s \\cdot \\text{core}$; the numerator collects the multiplier radical.",
    )
    steps = (
        f"Denominator radicand ${den['radicand']}$ has core ${core}$ with extracted factor ${s_val}$: the denominator is ${fmt(den['coeff'])} \\cdot {s_val}\\sqrt[{index}]{{{core}}}$ in extracted form.",
        f"Multiply top and bottom by ${multiplier}$: denominator radicands multiply to $({s_val} \\cdot {core})^{index}$ — a perfect ${index}$th power, i.e. the integer ${s_val * core}$ times the coefficient ${fmt(den['coeff'])}$.",
        f"Result: ${_join_radical_terms(s['result_terms'], value_key='core')}$.",
    )
    answer = f"${_join_radical_terms(s['result_terms'], value_key='core')}$"
    return statement, hints, steps, answer


# --------------------------------------------------------------------------
# Algebra rules: logarithms.  Terms are coeff·log_B(arg); condensing is
# arg ↦ Π arg^(coeff/C) with C the (signed) gcd of coefficients.
# --------------------------------------------------------------------------

def _log_arg_latex(arg: Any) -> str:
    text = str(arg)
    try:
        value = Rational(text)
    except Exception:
        return text  # variable name such as "x"
    return fmt(value)


def _log_term_abs_latex(coeff: Any, base: int, arg: Any) -> str:
    """|coeff|·log_base(arg) without sign (coeff assumed nonzero)."""
    coeff = abs(Rational(coeff))
    core = f"\\log_{{{fmt(Rational(base))}}}({_log_arg_latex(arg)})"
    return core if coeff == 1 else f"{fmt(coeff)}{core}"


def _join_log_terms(terms: list[dict[str, Any]], base: int) -> str:
    pieces: list[str] = []
    for term in terms:
        coeff = Rational(term["coeff"])
        if coeff == 0:
            continue
        body = _log_term_abs_latex(abs(coeff), base, term["arg"])
        if not pieces:
            pieces.append(body if coeff > 0 else f"-{body}")
        else:
            pieces.append(f"+ {body}" if coeff > 0 else f"- {body}")
    return " ".join(pieces) if pieces else "0"


def _single_log_latex(coeff: Any, base: int, arg: Any) -> str:
    coeff = Rational(coeff)
    body = _log_term_abs_latex(abs(coeff), base, arg)
    return body if coeff >= 0 else f"-{body}"


def _log_satisfies(s: dict[str, Any], constraint: str) -> bool:
    lens = s["op"]
    if constraint == "none":
        return True
    if constraint == "base_not_ten":
        return int(s["base"]) != 10
    if constraint == "quotient_present":
        if lens == "condense":
            return any(Rational(t["coeff"]) < 0 for t in s["terms"])
        if lens == "expand":
            return any(int(f["exp"]) < 0 for f in s["factors"])
        if lens == "evaluate":
            coeffs = [Rational(t["coeff"]) for t in s["terms"]]
            return any(c > 0 for c in coeffs) and any(c < 0 for c in coeffs)
        if lens == "equation":
            return int(s["m_den"]) != 1
    if constraint == "power_coefficients":
        if lens == "condense":
            return any(abs(Rational(t["coeff"])) > 1 for t in s["terms"])
        if lens == "expand":
            return any(abs(Rational(t["coeff"])) > 1 for t in s["expanded_terms"])
        if lens == "evaluate":
            return any(abs(Rational(t["coeff"])) > 1 for t in s["terms"])
        if lens == "equation":
            return int(s["p"]) > 1
    if constraint == "fractional_result_argument":
        if lens == "condense":
            return Rational(s["result_arg"]).q != 1
        if lens == "expand":
            return s["form"] == "numeric" and Rational(s["inside_arg"]).q != 1
        if lens == "evaluate":
            return any(Rational(t["arg"]).q != 1 for t in s["terms"])
        if lens == "equation":
            return Rational(s["m_num"], s["m_den"]).q != 1
    return False


def _sample_logarithms(rng: random.Random, difficulty: int, constraint: str,
                       lens: str | None = None) -> dict[str, Any]:
    import math as _math

    base_pool = [2, 3, 5] if constraint == "base_not_ten" else [2, 3, 5, 10, 10]
    for _ in range(1200):
        base = rng.choice(base_pool)
        sampled: dict[str, Any] = {
            "op": lens, "base": base, "terms": None, "factors": None,
            "expanded_terms": None, "form": None, "outer": None,
            "inside_arg": None, "result_coeff": None, "result_arg": None,
            "value": None, "p": None, "m_num": None, "m_den": None,
            "target_v": None, "solution_exp": None, "solution_value": None,
        }
        if lens == "condense":
            n_terms = rng.choice([2, 2, 3])
            arg_pool = [Rational(v) for v in
                        ["2", "3", "4", "5", "6", "8", "9", "10", "12", "1/2", "1/3", "3/2", "4/3"]]
            terms = [{"coeff": Rational(rng.choice(
                        ["-3", "-2", "-1", "1", "2", "3"] if difficulty > 1
                        else ["-2", "-1", "1", "2"])),
                      "arg": rng.choice(arg_pool)} for _i in range(n_terms)]
            coeffs = [int(t["coeff"]) for t in terms]
            g = 0
            for cv in coeffs:
                g = _math.gcd(g, abs(cv))
            if g == 0:
                continue
            result_coeff = g if coeffs[0] > 0 else -g
            result_arg = Rational(1)
            for t in terms:
                result_arg *= Rational(t["arg"]) ** (int(t["coeff"]) // result_coeff)
            if result_arg == 1 or result_arg.p > 10 ** 7 or result_arg.q > 10 ** 7:
                continue
            sampled.update({"terms": terms, "result_coeff": result_coeff,
                            "result_arg": result_arg})
        elif lens == "expand":
            form = "numeric" if constraint == "fractional_result_argument" \
                else rng.choice(["numeric", "variable"])
            outer = rng.choice([-2, -1, 1, 1, 2, 3])
            if form == "numeric":
                primes = rng.sample([2, 3, 5, 7], rng.choice([2, 3]))
                factors = [{"base": str(pr), "exp": rng.choice([-2, -1, 1, 2, 3])}
                           for pr in primes]
                inside = Rational(1)
                for f in factors:
                    inside *= Rational(int(f["base"])) ** int(f["exp"])
            else:
                variables = rng.sample(["x", "y", "z"], rng.choice([2, 3]))
                factors = [{"base": v, "exp": rng.choice([-2, -1, 1, 2, 3])}
                           for v in variables]
                inside = None
            expanded = [{"coeff": Rational(outer * int(f["exp"])), "arg": f["base"]}
                        for f in factors]
            sampled.update({"form": form, "outer": outer, "factors": factors,
                            "inside_arg": inside, "expanded_terms": expanded})
        elif lens == "evaluate":
            c_coeff = rng.choice([1, 1, 2])
            pattern = "+-" if constraint == "quotient_present" else rng.choice(["++", "+-"])
            e1 = rng.randint(-2, 3)
            e2 = rng.randint(-2, 3)
            m_val = rng.choice([2, 3, 4, 5, 6])
            arg1 = Rational(m_val) * Rational(base) ** e1
            if pattern == "++":
                arg2 = Rational(base) ** e2 / m_val
                value = c_coeff * (e1 + e2)
                coeffs = [c_coeff, c_coeff]
            else:
                arg2 = Rational(m_val) * Rational(base) ** e2
                value = c_coeff * (e1 - e2)
                coeffs = [c_coeff, -c_coeff]
            if arg1 == 1 or arg2 == 1 or value == 0:
                continue
            sampled.update({
                "terms": [{"coeff": Rational(coeffs[0]), "arg": arg1},
                          {"coeff": Rational(coeffs[1]), "arg": arg2}],
                "value": value,
                "result_arg": Rational(base) ** (e1 + e2 if pattern == "++" else e1 - e2),
                "result_coeff": c_coeff,
            })
        elif lens == "equation":
            p_exp = rng.choice([1, 3] if constraint == "power_coefficients" else [1, 1, 3])
            s_sol = rng.choice([-1, 0, 1, 2])
            e_m = rng.randint(-3, 3)
            if constraint == "fractional_result_argument" and e_m >= 0:
                e_m = -rng.randint(1, 3)
            # split net m = B^e_m as (B^a)/(B^b) with a - b = e_m
            b_split = rng.choice([0, 1, 2]) if constraint == "quotient_present" or e_m < 0 else 0
            if e_m < 0:
                b_split = max(b_split, -e_m)
            a_split = e_m + b_split
            target_v = p_exp * s_sol + e_m
            sampled.update({
                "p": p_exp,
                "m_num": int(Rational(base) ** a_split) if a_split >= 0 else 1,
                "m_den": int(Rational(base) ** b_split) if b_split >= 0 else 1,
                "target_v": target_v, "solution_exp": s_sol,
                "solution_value": Rational(base) ** s_sol,
            })
            if a_split < 0:  # keep numerator integral by scaling: m = 1/B^|e| form
                sampled["m_num"] = 1
                sampled["m_den"] = int(Rational(base) ** (-e_m))
                sampled["target_v"] = p_exp * s_sol + e_m
        if not _log_satisfies(sampled, constraint):
            continue
        return sampled
    raise GenerationError(f"could not sample logarithms for constraint {constraint!r}")


def _logarithms_parameters(s: dict[str, Any]) -> dict[str, Any]:
    def term_out(t):
        return None if t is None else {"coeff": rat_str(t["coeff"]),
                                       "arg": str(t["arg"]) if not isinstance(t["arg"], Rational)
                                       else rat_str(t["arg"])}
    return {
        "op": s["op"], "base": int(s["base"]),
        "terms": None if s["terms"] is None else [term_out(t) for t in s["terms"]],
        "factors": s["factors"], "expanded_terms":
            None if s["expanded_terms"] is None else [term_out(t) for t in s["expanded_terms"]],
        "form": s["form"],
        "outer": s["outer"],
        "inside_arg": None if s["inside_arg"] is None else rat_str(s["inside_arg"]),
        "result_coeff": (None if s["result_coeff"] is None else rat_str(s["result_coeff"])),
        "result_arg": (None if s["result_arg"] is None else rat_str(s["result_arg"])),
        "value": (None if s["value"] is None else rat_str(s["value"])),
        "p": s["p"], "m_num": s["m_num"], "m_den": s["m_den"],
        "target_v": s["target_v"], "solution_exp": s["solution_exp"],
        "solution_value": (None if s["solution_value"] is None
                           else rat_str(s["solution_value"])),
    }


def _build_log_expand(s, meta):
    base, outer = int(s["base"]), int(s["outer"])
    # inside-of-the-log rendering from the factors
    num_parts, den_parts = [], []
    for f in s["factors"]:
        exp_i = int(f["exp"])
        term = f["base"] if abs(exp_i) == 1 else f"{f['base']}^{{{abs(exp_i)}}}"
        (num_parts if exp_i > 0 else den_parts).append(term)
    num_s = " \\cdot ".join(num_parts) if num_parts else "1"
    inside_s = num_s if not den_parts else f"\\frac{{{num_s}}}{{{' \\cdot '.join(den_parts)}}}"
    inner = f"\\log_{{{fmt(Rational(base))}}}({inside_s})"
    statement = (
        f"Expand ${fmt(Rational(outer)) if outer != 1 else ''}{inner if outer != 1 else inner}$ "
        f"using the logarithm rules (product, quotient, power) — write it as a sum/difference "
        f"of terms $c\\cdot\\log_{{{fmt(Rational(base))}}}(\\cdot)$."
        f"{_constraint_note(meta['constraint'])}"
    )
    if outer == 1:
        statement = (f"Expand ${inner}$ using the logarithm rules (product, quotient, power) "
                     f"as a sum/difference of logarithm terms.{_constraint_note(meta['constraint'])}")
    steps = []
    for f in s["factors"]:
        exp_i = int(f["exp"])
        coeff = outer * exp_i
        steps.append(
            f"The factor ${f['base']}^{{{exp_i}}}$ inside contributes ${fmt(Rational(coeff))}\\,\\log_{{{fmt(Rational(base))}}}({f['base']})$"
            + (" (power rule, then the outer coefficient; negative exponent = quotient rule)."
               if exp_i < 0 else " (power rule: the exponent becomes the coefficient).")
        )
    steps.append(f"Assemble: ${_join_log_terms(s['expanded_terms'], base)}$.")
    hints = (
        "Work outside-in: outer coefficient multiplies every term (power rule), products inside become sums, quotients become differences.",
        "A factor to a power inside becomes coefficient × log of the base factor.",
    )
    answer = f"${_join_log_terms(s['expanded_terms'], base)}$"
    return statement, hints, tuple(steps), answer


def _condense_steps(s, base: int) -> list[str]:
    terms = s["terms"]
    result_coeff = Rational(s["result_coeff"])
    steps = []
    if result_coeff != 1:
        steps.append(f"Every coefficient shares the common factor ${fmt(result_coeff)}$: factor it out front, leaving coefficients ${', '.join(fmt(Rational(t['coeff']) / result_coeff) for t in terms)}$ inside.")
    prods = []
    for t in terms:
        scaled = Rational(t["coeff"]) / result_coeff
        arg = Rational(t["arg"]) if not isinstance(t["arg"], str) or t["arg"].replace("/", "").isdigit() else t["arg"]
        prods.append(f"$({ _log_arg_latex(t['arg'])})^{{{fmt(scaled)}}}$")
    steps.append(f"Power rule in reverse (coefficients become exponents), then product/quotient rule: the inside becomes {' \\cdot '.join(prods)} $= {fmt(Rational(s['result_arg']))}$.")
    return steps


def _build_log_condense(s, meta):
    base = int(s["base"])
    statement = (
        f"Condense ${_join_log_terms(s['terms'], base)}$ into a single logarithm "
        f"(with at most one coefficient in front)."
        f"{_constraint_note(meta['constraint'])}"
    )
    hints = (
        "Reverse the expansion: coefficients become exponents inside, sums of logs become products, differences become quotients.",
        "Factor out any common coefficient first, then combine the insides.",
    )
    steps = tuple(_condense_steps(s, base) + [
        f"Single logarithm: ${_single_log_latex(s['result_coeff'], base, s['result_arg'])}$."
    ])
    answer = f"${_single_log_latex(s['result_coeff'], base, s['result_arg'])}$"
    return statement, hints, steps, answer


def _build_log_evaluate(s, meta):
    base = int(s["base"])
    value = int(s["value"])
    statement = (
        f"Evaluate ${_join_log_terms(s['terms'], base)}$ exactly (condense first, then use "
        f"the definition of $\\log_{{{fmt(Rational(base))}}}$)."
        f"{_constraint_note(meta['constraint'])}"
    )
    hints = (
        "Condense to one logarithm of a power of the base, then $\\log_b(b^k) = k$.",
        "Keep signs straight: subtraction of logs is division inside.",
    )
    steps = tuple(_condense_steps(s, base) + [
        f"The combined argument is ${fmt(Rational(s['result_arg']))} = {base}^{{{value}}}$, so by the definition of $\\log_{{{fmt(Rational(base))}}}$ the expression equals ${value}$." if int(s["result_coeff"]) == 1 else
        f"So the expression equals ${fmt(Rational(s['result_coeff']))} \\cdot \\log_{{{fmt(Rational(base))}}}({base}^{{{value // int(s['result_coeff'])}}}) = {fmt(Rational(s['result_coeff']))} \\cdot {value // int(s['result_coeff'])} = {value}$ by the definition of the logarithm."
    ])
    answer = f"${_join_log_terms(s['terms'], base)} = {value}$"
    return statement, hints, steps, answer


def _build_log_equation(s, meta):
    base = int(s["base"])
    p_exp, target_v = int(s["p"]), int(s["target_v"])
    m_num, m_den = int(s["m_num"]), int(s["m_den"])
    inside = f"{m_num} \\cdot x^{{{p_exp}}}" if m_num != 1 else f"x^{{{p_exp}}}"
    if m_den != 1:
        inside = f"\\frac{{{inside}}}{{{m_den}}}"
    statement = (
        f"Solve for $x > 0$: $\\log_{{{fmt(Rational(base))}}}({inside}) = {target_v}$. "
        f"Use the definition of the logarithm (exponentiate both sides)."
        f"{_constraint_note(meta['constraint'])}"
    )
    hints = (
        f"$\\log_{{{fmt(Rational(base))}}}(A) = {target_v}$ means $A = {base}^{{{target_v}}}$ — rewrite the equation that way first.",
        "Then isolate $x^{p}$ and take the (positive) $p$-th root.",
    )
    steps = (
        f"By definition: $\\frac{{{m_num} \\cdot x^{{{p_exp}}}}}{{{m_den}}} = {base}^{{{target_v}}}$.".replace("\\frac{1 \\cdot", "\\frac{") if m_den != 1 else f"By definition: ${m_num} \\cdot x^{{{p_exp}}} = {base}^{{{target_v}}}$.".replace("1 \\cdot ", ""),
        f"Isolate the power: $x^{{{p_exp}}} = {fmt(Rational(base) ** target_v * Rational(m_den, m_num))}$.",
        f"The right side is $({base}^{{{s['solution_exp']}}})^{{{p_exp}}}$, and $x > 0$, so $x = {fmt(Rational(s['solution_value']))}$.",
    )
    answer = f"$x = {fmt(Rational(s['solution_value']))}$ (positive solution)"
    return statement, hints, steps, answer


# --------------------------------------------------------------------------
# FUVEST gaps: financial math (percent, simple/compound interest).
# Principals are built backward (multiples of the growth-factor denominator)
# so amounts stay exact integers.
# --------------------------------------------------------------------------

def _fin_factor(form: str, r: Rational, t: int) -> Rational:
    return (1 + r * t) if form == "simple" else (1 + r) ** t


def _fin_satisfies(s: dict[str, Any], constraint: str) -> bool:
    form = s["form"]
    if constraint == "none":
        return True
    if constraint == "compound_interest":
        return form in ("compound", "compare")
    if constraint == "simple_interest":
        return form in ("simple", "compare")
    if constraint == "fractional_rate":
        return (s["rate"] * 100).q != 1
    if constraint == "amount_decreased":
        fv = s["fv_compound"] if form == "compare" else s["fv"]
        return fv < s["principal"]
    return False


def _sample_financial(rng: random.Random, difficulty: int, constraint: str,
                      lens: str | None = None) -> dict[str, Any]:
    import math as _math

    simple_rates = [Rational(v) for v in
                    ["1/100", "2/100", "5/100", "10/100", "20/100", "25/100",
                     "1/200", "5/200", "15/200"]]
    compound_rates = [Rational(v) for v in ["10/100", "20/100", "25/100", "50/100", "100/100"]]
    for _ in range(1200):
        if lens == "compare":
            form = "compare"
        elif constraint == "compound_interest":
            form = "compound"
        elif constraint == "simple_interest":
            form = "simple"
        else:
            form = rng.choice(["simple", "compound"])
        if form == "compare":
            pool = compound_rates + [Rational(v) for v in ["1/200", "5/200", "15/200"]]
        elif form == "compound":
            pool = compound_rates
        else:
            pool = simple_rates
        rate = rng.choice(pool)
        if constraint == "amount_decreased":
            rate = -rate
        if form == "compare":
            t = rng.randint(2, 6)
        elif form == "compound":
            t = rng.randint(1, 4 if difficulty == 1 else 6)
        else:
            t = rng.randint(1, 6 if difficulty == 1 else 12)
        factor_s = _fin_factor("simple", rate, t)
        factor_c = _fin_factor("compound", rate, t)
        denom = _math.lcm(factor_s.q, factor_c.q) if form == "compare" else \
            (factor_c.q if form == "compound" else factor_s.q)
        if denom > 200_000:
            continue
        principal = Rational(rng.choice([1, 2, 5, 10, 20, 50]) * denom)
        if principal > 10_000_000:
            continue
        sampled = {
            "form": form, "principal": principal, "rate": rate, "time": t,
            "fv": principal * (factor_c if form == "compound" else factor_s),
            "fv_simple": principal * factor_s,
            "fv_compound": principal * factor_c,
        }
        if not _fin_satisfies(sampled, constraint):
            continue
        return sampled
    raise GenerationError(f"could not sample financial item for constraint {constraint!r}")


def _financial_parameters(s: dict[str, Any]) -> dict[str, Any]:
    return {
        "form": s["form"], "principal": rat_str(s["principal"]),
        "rate": rat_str(s["rate"]), "time": int(s["time"]),
        "fv": rat_str(s["fv"]), "fv_simple": rat_str(s["fv_simple"]),
        "fv_compound": rat_str(s["fv_compound"]),
    }


def _pct(r: Rational) -> str:
    return f"{fmt(r * 100)}\\%"


def _build_fin_amount(s, meta):
    form = s["form"]
    label = "compound interest" if form == "compound" else "simple interest"
    factor = _fin_factor(form, s["rate"], s["time"])
    formula = (f"M = P(1 + it) = {fmt(s['principal'])}(1 + ({fmt(s['rate'])})({s['time']}))"
               if form == "simple" else
               f"M = P(1 + i)^{{{s['time']}}} = {fmt(s['principal'])}(1 + ({fmt(s['rate'])}))^{{{s['time']}}}")
    statement = (
        f"A capital of ${fmt(s['principal'])}$ is invested at {_pct(s['rate'])} per period "
        f"under {label} for {s['time']} period(s). Find the final amount $M$."
        f"{_constraint_note(meta['constraint'])}"
    )
    hints = (
        ("Simple interest: interest is always on the principal $P$ — interest per period is $P\\cdot i$, times $t$." if form == "simple"
         else "Compound interest: each period multiplies the amount by $(1+i)$ — $t$ periods means the factor $(1+i)^t$."),
        "Compute the growth factor first, then multiply by the principal.",
    )
    steps = (
        f"Growth factor: {formula.split('=')[0]} is ${fmt(factor)}$ here.",
        f"Substitute: ${formula} = {fmt(s['fv'])}$.",
    )
    answer = f"$M = {fmt(s['fv'])}$"
    return statement, hints, steps, answer


def _build_fin_rate(s, meta):
    form = s["form"]
    label = "compound interest" if form == "compound" else "simple interest"
    pct_text = _pct(s["rate"])
    if form == "simple":
        steps = (
            f"Ratio: $\\frac{{M}}{{P}} = \\frac{{{fmt(s['fv'])}}}{{{fmt(s['principal'])}}} = {fmt(s['fv'] / s['principal'])}$.",
            f"Simple interest: $1 + it = {fmt(s['fv'] / s['principal'])}$, so $i = \\frac{{{fmt(s['fv'] / s['principal'] - 1)}}}{{{s['time']}}} = {fmt(s['rate'])}$.",
            f"As a percentage: $i = {pct_text}$ per period.",
        )
    else:
        base = 1 + s["rate"]
        steps = (
            f"Ratio: $\\frac{{M}}{{P}} = \\frac{{{fmt(s['fv'])}}}{{{fmt(s['principal'])}}} = {fmt(s['fv'] / s['principal'])}$.",
            f"Compound interest: $(1+i)^{{{s['time']}}} = {fmt(s['fv'] / s['principal'])} = ({fmt(base)})^{{{s['time']}}}$ (recognise the perfect power).",
            f"Take the {s['time']}-th root: $1 + i = {fmt(base)}$, so $i = {fmt(s['rate'])} = {pct_text}$ per period.",
        )
    statement = (
        f"Under {label}, ${fmt(s['principal'])}$ grows to ${fmt(s['fv'])}$ in "
        f"{s['time']} period(s). Find the interest rate per period (as a percentage)."
        f"{_constraint_note(meta['constraint'])}"
    )
    hints = (
        ("Divide final by initial to get the growth factor, then undo the formula for that regime." if form == "simple"
         else "Divide final by initial: you get $(1+i)^t$ — recognise the perfect power, then take the $t$-th root."),
    )
    answer = f"$i = {pct_text}$ per period"
    return statement, hints, steps, answer


def _build_fin_time(s, meta):
    form = s["form"]
    label = "compound interest" if form == "compound" else "simple interest"
    if form == "simple":
        steps = (
            f"Ratio: $\\frac{{M}}{{P}} = {fmt(s['fv'] / s['principal'])}$.",
            f"Simple interest: $1 + it = {fmt(s['fv'] / s['principal'])}$ gives $t = \\frac{{{fmt(s['fv'] / s['principal'] - 1)}}}{{{fmt(s['rate'])}}} = {s['time']}$ period(s).",
        )
    else:
        steps = (
            f"Ratio: $\\frac{{M}}{{P}} = {fmt(s['fv'] / s['principal'])}$.",
            f"Compound interest: $(1+i)^t = ({fmt(1 + s['rate'])})^t = {fmt(s['fv'] / s['principal'])}$ (recognise the power).",
            f"Matching exponents: $t = {s['time']}$ period(s).",
        )
    statement = (
        f"Under {label}, ${fmt(s['principal'])}$ at {_pct(s['rate'])} per period grows to "
        f"${fmt(s['fv'])}$. How many periods does it take?"
        f"{_constraint_note(meta['constraint'])}"
    )
    hints = (
        "Turn amount/principal into the growth factor, then invert the simple or compound formula for $t$.",
    )
    answer = f"$t = {s['time']}$ period(s)"
    return statement, hints, steps, answer


def _build_fin_compare(s, meta):
    diff = abs(s["fv_compound"] - s["fv_simple"])
    winner = "compound" if s["fv_compound"] > s["fv_simple"] else "simple"
    statement = (
        f"${fmt(s['principal'])}$ is invested at {_pct(s['rate'])} per period for "
        f"{s['time']} periods. Compare the final amounts under simple vs compound "
        f"interest: which is larger, and by how much?"
        f"{_constraint_note(meta['constraint'])}"
    )
    hints = (
        "Compute both amounts with the same principal, rate and time — only the growth formula changes.",
        "Compound-with-itself (Bernoulli): $(1+i)^t \\ge 1 + it$ for $t \\ge 1$, with equality only at $t = 1$ — so watch who wins.",
    )
    steps = (
        f"Simple: $M_s = {fmt(s['principal'])}(1 + ({fmt(s['rate'])})({s['time']})) = {fmt(s['fv_simple'])}$.",
        f"Compound: $M_c = {fmt(s['principal'])}(1 + ({fmt(s['rate'])}))^{{{s['time']}}} = {fmt(s['fv_compound'])}$.",
        f"Difference: $|{fmt(s['fv_compound'])} - {fmt(s['fv_simple'])}| = {fmt(diff)}$ — the {winner} amount is larger.",
    )
    answer = f"{winner} interest is larger by ${fmt(diff)}$ (${fmt(s['fv_compound'] if winner == 'compound' else s['fv_simple'])}$ vs ${fmt(s['fv_simple'] if winner == 'compound' else s['fv_compound'])}$)"
    return statement, hints, steps, answer


# --------------------------------------------------------------------------
# FUVEST gaps: quantities (scientific notation, units, rounding/error, bases)
# --------------------------------------------------------------------------

def _decimal_string_rational(value: Rational) -> str:
    """Exact decimal string for a terminating rational."""
    if value.q == 1:
        return str(int(value))
    num, den = int(value.p), int(value.q)
    twos = fives = 0
    d = den
    while d % 2 == 0:
        d //= 2; twos += 1
    while d % 5 == 0:
        d //= 5; fives += 1
    if d != 1:
        return fmt(value)
    scale = max(twos, fives)
    scaled = abs(num) * (2 ** (scale - twos)) * (5 ** (scale - fives))
    digits = str(scaled).rjust(scale + 1, "0")
    sign = "-" if num < 0 else ""
    return f"{sign}{digits[:-scale]}.{digits[-scale:]}"


def _digits_decimal_string(digits: str, shift: int) -> str:
    if shift >= 0:
        return digits + "0" * shift
    pos = len(digits) + shift
    if pos > 0:
        return f"{digits[:pos]}.{digits[pos:]}"
    return "0." + "0" * (-pos) + digits


_UNIT_PAIRS: list[tuple[str, str, Rational]] = [
    ("km", "m", Rational(1000)), ("m", "cm", Rational(100)),
    ("cm", "mm", Rational(10)), ("m", "mm", Rational(1000)),
    ("km", "cm", Rational(100000)),
    ("kg", "g", Rational(1000)), ("g", "mg", Rational(1000)),
    ("t", "kg", Rational(1000)),
    ("h", "min", Rational(60)), ("min", "s", Rational(60)),
    ("h", "s", Rational(3600)),
    ("L", "mL", Rational(1000)),
    ("km/h", "m/s", Rational(5, 18)), ("m/s", "km/h", Rational(18, 5)),
]


def _quantity_main_value(s: dict[str, Any]) -> Rational:
    return {"scientific_notation": s["decimal_value"],
            "unit_conversion": s["source_value"],
            "rounding_error": s["value"],
            "number_bases": s["decimal_value"]}[s["op"]]


def _quantity_satisfies(s: dict[str, Any], constraint: str) -> bool:
    if constraint == "none":
        return True
    main = _quantity_main_value(s)
    if constraint == "very_large":
        if s["op"] == "scientific_notation":
            return int(s["exp10"]) >= 6
        if s["op"] == "number_bases":
            return main >= 128
        return abs(main) >= 1000 if s["op"] == "unit_conversion" else abs(main) >= 100000
    if constraint == "very_small":
        if s["op"] == "scientific_notation":
            return int(s["exp10"]) <= -4
        if s["op"] == "number_bases":
            return main < 16
        return abs(main) < 1
    if constraint == "fractional_value":
        return main.q != 1
    return False


def _sample_quantities(rng: random.Random, difficulty: int, constraint: str,
                       lens: str | None = None) -> dict[str, Any]:
    for _ in range(1500):
        sampled: dict[str, Any] = {
            "op": lens, "direction": None, "digits": None, "exp10": None,
            "mantissa": None, "mantissa_string": None, "decimal_value": None,
            "decimal_string": None, "from_unit": None, "to_unit": None,
            "factor": None, "source_value": None, "target_value": None,
            "mode": None, "sig_figs": None, "places": None, "value": None,
            "rounded_value": None, "true_value": None, "measured_value": None,
            "abs_error": None, "rel_error_percent": None, "binary_string": None,
        }
        if lens == "scientific_notation":
            n_digits = rng.choice([2, 3, 4, 5])
            digits = str(rng.randint(1, 9)) + "".join(
                str(rng.randint(0, 9)) for _ in range(n_digits - 1))
            if constraint == "very_large":
                exp10 = rng.randint(6, 9)
            elif constraint == "very_small":
                exp10 = rng.randint(-8, -4)
            else:
                exp10 = rng.randint(-6, 9)
            mantissa = Rational(int(digits), 10 ** (n_digits - 1))
            value = mantissa * Rational(10) ** exp10
            sampled.update({
                "direction": rng.choice(["dec_to_sci", "sci_to_dec"]),
                "digits": digits, "exp10": exp10, "mantissa": mantissa,
                "mantissa_string": f"{digits[0]}.{digits[1:]}" if n_digits > 1 else digits,
                "decimal_value": value,
                "decimal_string": _digits_decimal_string(digits, exp10 - (n_digits - 1)),
            })
        elif lens == "unit_conversion":
            pairs = [pr for pr in _UNIT_PAIRS
                     if not (constraint == "very_large" and "/" in pr[0])]
            from_u, to_u, factor = rng.choice(pairs)
            if constraint == "very_large":
                source = Rational(rng.choice([1000, 1500, 2000, 2500, 3600, 5000, 10000]))
            elif constraint == "very_small":
                source = rng.choice([Rational(1, 2), Rational(1, 4), Rational(1, 5),
                                     Rational(2, 5), Rational(3, 10)])
            elif constraint == "fractional_value":
                source = rng.choice([Rational(3, 2), Rational(5, 2), Rational(7, 4),
                                     Rational(9, 4), Rational(1, 2)])
            else:
                source = rng.choice([Rational(v) for v in
                                     [1, 2, 5, 12, 30, 45, 90]] + [Rational(1, 2), Rational(3, 2)])
            sampled.update({"from_unit": from_u, "to_unit": to_u, "factor": factor,
                            "source_value": source, "target_value": source * factor,
                            "value": source})
        elif lens == "rounding_error":
            subtype = rng.choice(["sigfigs", "places", "error"])
            sampled["mode"] = subtype
            if subtype in ("sigfigs", "places"):
                # build a decimal value digit by digit
                if subtype == "sigfigs":
                    n_digits = rng.choice([4, 5, 6])
                    digits = str(rng.randint(1, 9)) + "".join(
                        str(rng.randint(0, 9)) for _ in range(n_digits - 1))
                    if constraint == "very_large":
                        shift = rng.randint(1, 3)
                    elif constraint == "very_small":
                        shift = -rng.randint(n_digits + 1, n_digits + 4)
                    elif constraint == "fractional_value":
                        shift = rng.randint(-3, -1)
                    else:
                        shift = rng.randint(-2, 2)
                    value = Rational(int(digits)) * Rational(10) ** shift
                    k_sig = rng.randint(2, n_digits - 1)
                    unit = Rational(10) ** (shift + n_digits - k_sig)
                    sampled.update({"sig_figs": k_sig, "decimal_string": _decimal_string_rational(value)})
                else:
                    places = rng.randint(0, 3)
                    int_part = rng.randint(2, 999)
                    if constraint == "very_large":
                        int_part = rng.randint(100000, 999999)
                    elif constraint == "very_small":
                        int_part = 0
                    frac_digits = "".join(str(rng.randint(0, 9))
                                          for _ in range(places + rng.randint(2, 3)))
                    dec_str = f"{int_part}.{frac_digits}" if int_part or True else frac_digits
                    if constraint == "very_small":
                        dec_str = "0." + "0" * rng.randint(1, 3) + frac_digits
                    value = Rational(dec_str)
                    unit = Rational(1, 10 ** places)
                    sampled.update({"places": places, "decimal_string": dec_str})
                # reject exact ties (half-unit remainder): convention-safe items only
                quotient = value / unit
                frac_part = quotient - int(quotient)
                if frac_part == Rational(1, 2):
                    continue
                import math as _m
                rounded = Rational(_m.floor(quotient + Rational(1, 2))) * unit
                sampled.update({"value": value, "rounded_value": rounded})
            else:  # measurement error subtype
                if constraint == "very_large":
                    true_val = Rational(rng.randint(100000, 999999))
                elif constraint == "very_small":
                    true_val = Rational(rng.randint(2, 9), 10)
                elif constraint == "fractional_value":
                    true_val = Rational(rng.randint(2, 99), rng.choice([2, 4, 5, 10]))
                else:
                    true_val = Rational(rng.randint(2, 500))
                pct = rng.choice([Rational(1, 100), Rational(2, 100), Rational(5, 100)])
                sign = rng.choice([1, -1])
                measured = true_val * (1 + sign * pct)
                if measured <= 0:
                    continue
                sampled.update({
                    "value": true_val, "true_value": true_val,
                    "measured_value": measured,
                    "abs_error": abs(measured - true_val),
                    "rel_error_percent": pct * 100,
                })
        elif lens == "number_bases":
            direction = rng.choice(["dec_to_bin", "bin_to_dec"])
            if constraint == "fractional_value":
                int_part = rng.randint(0, 7)
                n_bits = rng.randint(2, 4)
                bits = [rng.randint(0, 1) for _ in range(n_bits - 1)] + [1]
                frac_value = sum(b * Rational(1, 2 ** (i + 1)) for i, b in enumerate(bits))
                value = Rational(int_part) + frac_value
                binary = format(int_part, "b") + "." + "".join(str(b) for b in bits)
            else:
                if constraint == "very_large":
                    value_int = rng.randint(128, 255)
                elif constraint == "very_small":
                    value_int = rng.randint(2, 15)
                else:
                    value_int = rng.randint(2, 63)
                value = Rational(value_int)
                binary = format(value_int, "b")
            sampled.update({"direction": direction, "decimal_value": value,
                            "binary_string": binary, "value": value})
        if not _quantity_satisfies(sampled, constraint):
            continue
        return sampled
    raise GenerationError(f"could not sample quantities item for constraint {constraint!r}")


def _quantities_parameters(s: dict[str, Any]) -> dict[str, Any]:
    def rat_or_none(v):
        return None if v is None else rat_str(v)
    return {
        "op": s["op"], "direction": s["direction"], "digits": s["digits"],
        "exp10": s["exp10"], "mantissa": rat_or_none(s["mantissa"]),
        "mantissa_string": s["mantissa_string"],
        "decimal_value": rat_or_none(s["decimal_value"]),
        "decimal_string": s["decimal_string"],
        "from_unit": s["from_unit"], "to_unit": s["to_unit"],
        "factor": rat_or_none(s["factor"]),
        "source_value": rat_or_none(s["source_value"]),
        "target_value": rat_or_none(s["target_value"]),
        "mode": s["mode"], "sig_figs": s["sig_figs"], "places": s["places"],
        "value": rat_or_none(s["value"]), "rounded_value": rat_or_none(s["rounded_value"]),
        "true_value": rat_or_none(s["true_value"]),
        "measured_value": rat_or_none(s["measured_value"]),
        "abs_error": rat_or_none(s["abs_error"]),
        "rel_error_percent": rat_or_none(s["rel_error_percent"]),
        "binary_string": s["binary_string"],
    }


def _build_q_scientific(s, meta):
    exp10 = int(s["exp10"])
    if s["direction"] == "dec_to_sci":
        statement = (
            f"Write ${s['decimal_string']}$ in scientific notation "
            f"($m \\times 10^{{e}}$ with $1 \\le m < 10$)."
            f"{_constraint_note(meta['constraint'])}"
        )
        steps = (
            f"Move the decimal point until exactly one nonzero digit sits before it: coefficient ${s['mantissa_string']}$.",
            f"The point moved {abs(exp10)} place(s) {'left' if exp10 > 0 else 'right'} (the exponent counts the move, sign included): exponent ${exp10}$.",
        )
        answer = f"${s['mantissa_string']} \\times 10^{{{exp10}}}$"
    else:
        steps = (
            f"The coefficient ${s['mantissa_string']}$ already lies in $[1, 10)$.",
            f"Expand $10^{{{exp10}}}$: shift the decimal point {'right' if exp10 > 0 else 'left'} by {abs(exp10)} place(s), padding with zeros: ${s['decimal_string']}$.",
        )
        statement = (
            f"Write ${s['mantissa_string']} \\times 10^{{{exp10}}}$ as an ordinary decimal number."
            f"{_constraint_note(meta['constraint'])}"
        )
        answer = f"${s['decimal_string']}$"
    hints = (
        "Scientific notation: coefficient in $[1,10)$, exponent = number of places the decimal point moves.",
        "Positive exponent: move right (big number). Negative: move left (small number) — leading zeros after the point count.",
    )
    return statement, hints, steps, answer


def _build_q_units(s, meta):
    factor = Rational(s["factor"])
    statement = (
        f"Convert ${fmt(s['source_value'])} \\ \\text{{{s['from_unit']}}}$ to ${s['to_unit']}$ "
        f"(give the exact value in ${s['to_unit']}$)."
        f"{_constraint_note(meta['constraint'])}"
    )
    hints = (
        f"Multiply by the conversion factor: $1 \\ \\text{{{s['from_unit']}}} = {fmt(factor)} \\ \\text{{{s['to_unit']}}}$.",
        "Chain factors if needed — here it is a single step.",
    )
    steps = (
        f"Conversion: $1 \\ \\text{{{s['from_unit']}}} = {fmt(factor)} \\ \\text{{{s['to_unit']}}}$.",
        f"Multiply: ${fmt(s['source_value'])} \\times {fmt(factor)} = {fmt(s['target_value'])} \\ \\text{{{s['to_unit']}}}$.",
    )
    answer = f"${fmt(s['target_value'])}$ {s['to_unit']}"
    return statement, hints, steps, answer


def _build_q_rounding_error(s, meta):
    if s["mode"] == "sigfigs":
        statement = (
            f"Round ${s['decimal_string']}$ to {s['sig_figs']} significant figure(s)."
            f"{_constraint_note(meta['constraint'])}"
        )
        steps = (
            f"Keep {s['sig_figs']} significant digits; look at the next digit to decide rounding (this item has no exact tie).",
            f"Rounded value: ${fmt(s['rounded_value'] if Rational(s['rounded_value']).q == 1 else _decimal_string_rational(Rational(s['rounded_value'])))}$ — trailing zeros shown there are significant keepers.",
        )
        answer = f"${_decimal_string_rational(Rational(s['rounded_value']))}$ ({s['sig_figs']} sig. figs.)"
    elif s["mode"] == "places":
        statement = (
            f"Round ${s['decimal_string']}$ to {s['places']} decimal place(s)."
            f"{_constraint_note(meta['constraint'])}"
        )
        steps = (
            f"Keep {s['places']} digit(s) after the decimal point; decide by the next digit (no exact tie here).",
            f"Rounded value: ${_decimal_string_rational(Rational(s['rounded_value']))}$.",
        )
        answer = f"${_decimal_string_rational(Rational(s['rounded_value']))}$"
    else:
        statement = (
            f"A quantity has true value ${fmt(s['true_value'])}$ and is measured as "
            f"${fmt(s['measured_value'])}$. Find the absolute error and the relative error (as a percentage)."
            f"{_constraint_note(meta['constraint'])}"
        )
        steps = (
            f"Absolute error: $|{fmt(s['measured_value'])} - {fmt(s['true_value'])}| = {fmt(s['abs_error'])}$.",
            f"Relative error: $\\frac{{{fmt(s['abs_error'])}}}{{{fmt(s['true_value'])}}} = {fmt(s['rel_error_percent'])}\\%$.",
        )
        answer = f"absolute error ${fmt(s['abs_error'])}$; relative error {fmt(s['rel_error_percent'])}\\%"
    hints = (
        "Rounding: keep the required digits, then let the first discarded digit decide (5+ rounds up — ties were excluded here).",
        "Relative error is always absolute error divided by the true value (not the measured one).",
    )
    return statement, hints, steps, answer


def _build_q_bases(s, meta):
    if s["direction"] == "dec_to_bin":
        statement = (
            f"Convert ${_decimal_string_rational(Rational(s['decimal_value']))}$ from decimal to binary."
            f"{_constraint_note(meta['constraint'])}"
        )
        steps = (
            "Repeatedly divide the integer part by 2 and collect remainders (read them last-to-first); for a fractional part, repeatedly multiply by 2 and collect integer parts.",
            f"Result in binary: ${s['binary_string']}_{2}$.",
        )
        answer = f"${s['binary_string']}_{{2}}$"
    else:
        statement = (
            f"Convert ${s['binary_string']}_{{2}}$ from binary to ordinary decimal form."
            f"{_constraint_note(meta['constraint'])}"
        )
        steps = (
            "Expand in powers of two: each binary digit multiplies its place value $2^k$ (negative powers right of the point).",
            f"Summing the place values gives ${_decimal_string_rational(Rational(s['decimal_value']))}$.",
        )
        answer = f"${_decimal_string_rational(Rational(s['decimal_value']))}$"
    hints = (
        "Binary digits are place values $1, 2, 4, 8, \\dots$ — converting to decimal is just adding the active places.",
        "Converting to binary is the inverse process: divide by 2 (or multiply fractions by 2) and track remainders/bits.",
    )
    return statement, hints, steps, answer


# --------------------------------------------------------------------------
# FUVEST gaps: modular (absolute-value) functions  f(x) = a|x−h| + k
# --------------------------------------------------------------------------

def _mod_value(s: dict[str, Any], xval: Rational) -> Rational:
    return s["a"] * abs(xval - s["h"]) + s["k"]


def _mod_satisfies(s: dict[str, Any], constraint: str) -> bool:
    if constraint == "none":
        return True
    if constraint == "upward_opening":
        return s["a"] > 0
    if constraint == "downward_opening":
        return s["a"] < 0
    if constraint == "two_zeros":
        return -s["k"] / s["a"] > 0
    if constraint == "fractional_slope":
        return s["a"].q != 1
    return False


def _mod_inequality_kind(a: Rational, relation: str, d: Rational) -> tuple[str, Any, Any]:
    """Solution kind for a|x−h|+k {relation} y, where d = (y−k)/a."""
    if relation == "<":
        if d > 0:
            return "bounded", -d, d
        return "empty", None, None
    # relation ">"
    if d > 0:
        return "rays", d, None
    return "all", None, None


def _sample_modular(rng: random.Random, difficulty: int, constraint: str,
                    lens: str | None = None) -> dict[str, Any]:
    if constraint == "upward_opening":
        a_pool = [Rational(v) for v in ["1", "2", "3", "1/2", "3/2"]]
    elif constraint == "downward_opening":
        a_pool = [Rational(v) for v in ["-1", "-2", "-3", "-1/2", "-3/2"]]
    elif constraint == "fractional_slope":
        a_pool = [Rational(v) for v in ["1/2", "-1/2", "3/2", "-3/2", "5/2"]]
    else:
        a_pool = [Rational(v) for v in ["1", "-1", "2", "-2", "3", "-3", "1/2", "-1/2"]]
    hk_pool = [Rational(v) for v in ["-3", "-2", "-1", "-1/2", "0", "1/2", "1", "2", "3"]]
    for _ in range(800):
        a = rng.choice(a_pool)
        h = rng.choice(hk_pool)
        k = rng.choice(hk_pool)
        sampled: dict[str, Any] = {
            "a": a, "h": h, "k": k, "target_y": None, "relation": None,
            "eval_points": [h - 1, h, h + 1], "solutions": [],
            "interval_kind": None, "interval_lo": None, "interval_hi": None,
            "bound_d": None,
        }
        if lens == "equation":
            scenario = rng.choice(["two", "one", "none"])
            if scenario == "two":
                x0 = h + rng.choice([Rational(v) for v in ["-2", "-1", "1", "2", "3"]])
                sampled["target_y"] = _mod_value(sampled, x0)
                sampled["solutions"] = sorted([x0, 2 * h - x0])
            elif scenario == "one":
                sampled["target_y"] = k
                sampled["solutions"] = [h]
            else:
                delta = rng.choice([Rational(1), Rational(2)])
                sampled["target_y"] = k - (delta if a > 0 else -delta)
                sampled["solutions"] = []
        elif lens == "inequality":
            relation = rng.choice(["<", ">"])
            d = rng.choice([Rational(v) for v in ["-2", "-1", "1", "2", "3"]])
            target_y = k + a * d
            kind, lo_off, hi_off = _mod_inequality_kind(a, relation, d)
            sampled.update({
                "relation": relation, "target_y": target_y, "bound_d": d,
                "interval_kind": kind,
                "interval_lo": (h + lo_off) if lo_off is not None else None,
                "interval_hi": (h + hi_off) if hi_off is not None else None,
            })
        elif lens == "values":
            sampled["eval_points"] = [h - 2, h, h + 1, h + 3]
        if not _mod_satisfies(sampled, constraint):
            continue
        return sampled
    raise GenerationError(f"could not sample modular function for constraint {constraint!r}")


def _modular_parameters(s: dict[str, Any]) -> dict[str, Any]:
    def opt(v):
        return None if v is None else rat_str(v)
    return {
        "a": rat_str(s["a"]), "h": rat_str(s["h"]), "k": rat_str(s["k"]),
        "target_y": opt(s["target_y"]), "relation": s["relation"],
        "eval_points": [rat_str(v) for v in s["eval_points"]],
        "solutions": [rat_str(v) for v in s["solutions"]],
        "interval_kind": s["interval_kind"],
        "interval_lo": opt(s["interval_lo"]), "interval_hi": opt(s["interval_hi"]),
        "bound_d": opt(s["bound_d"]),
    }


def _mod_expr_latex(s: dict[str, Any]) -> str:
    inner = f"|x - ({fmt(s['h'])})|" if s["h"] >= 0 else f"|x + {fmt(-s['h'])}|"
    if s["h"] == 0:
        inner = "|x|"
    return f"{fmt(s['a'])}{inner} + ({fmt(s['k'])})" if s["a"] != 1 else f"{inner} + ({fmt(s['k'])})"


def _build_mod_graph_features(s, meta):
    from sympy import sqrt as _sqrt

    a, h, k = s["a"], s["h"], s["k"]
    opening = "upward" if a > 0 else "downward"
    range_txt = f"$[{fmt(k)}, \\infty)$" if a > 0 else f"$(-\\infty, {fmt(k)}]$"
    disc = -k / a
    if disc > 0:
        root_expr = _sqrt(disc).simplify()
        zeros_txt = f"$x = {fmt(h)} \\pm {latex(root_expr)}$"
        zeros_answer = f"zeros at $x = {latex((h - root_expr).simplify())}$ and $x = {latex((h + root_expr).simplify())}$"
    elif disc == 0:
        zeros_txt = f"$x = {fmt(h)}$ (the vertex itself, a double zero)"
        zeros_answer = f"(double) zero at $x = {fmt(h)}$"
    else:
        zeros_txt = "none (the graph never reaches $y = 0$)"
        zeros_answer = "no real zeros"
    statement = (
        f"Let $f(x) = {_mod_expr_latex(s)}$. State the vertex, opening direction, range, "
        f"axis of symmetry, $x$-intercepts (zeros), $y$-intercept, and the intervals where "
        f"$f$ is increasing/decreasing.{_constraint_note(meta['constraint'])}"
    )
    hints = (
        "Vertex form: the vertex is $(h, k)$; the sign of $a$ decides opening and which side grows.",
        "Zeros come from $a|x-h| + k = 0$, i.e. $|x-h| = -k/a$ — possible only when the right side is positive.",
    )
    steps = (
        f"Vertex $(h, k) = ({fmt(h)}, {fmt(k)})$; $a = {fmt(a)}$ is {'positive' if a > 0 else 'negative'}, so the graph opens {opening} with range {range_txt}; axis of symmetry $x = {fmt(h)}$.",
        f"Zeros: solve ${fmt(a)}|x - ({fmt(h)})| + ({fmt(k)}) = 0$: {zeros_txt}.",
        f"$y$-intercept: $f(0) = {fmt(_mod_value(s, Rational(0)))}$.",
        (f"Decreasing on $(-\\infty, {fmt(h)})$ and increasing on $({fmt(h)}, \\infty)$." if a > 0
         else f"Increasing on $(-\\infty, {fmt(h)})$ and decreasing on $({fmt(h)}, \\infty)$."),
    )
    answer = (f"vertex $({fmt(h)}, {fmt(k)})$; opens {opening}; range {range_txt}; "
              f"symmetry $x={fmt(h)}$; {zeros_answer}; $f(0)={fmt(_mod_value(s, Rational(0)))}$")
    return statement, hints, steps, answer


def _build_mod_equation(s, meta):
    a, h, k, y = s["a"], s["h"], s["k"], s["target_y"]
    d = (y - k) / a
    statement = (
        f"Solve ${_mod_expr_latex(s)} = {fmt(y)}$ exactly (all real solutions)."
        f"{_constraint_note(meta['constraint'])}"
    )
    hints = (
        "Isolate the absolute value first: $|x-h| = (y-k)/a$, then case on the sign of the right side.",
        "A positive right side gives two symmetric solutions around $h$; zero gives the vertex; negative gives none.",
    )
    if d > 0:
        case_txt = f"$|x - ({fmt(h)})| = {fmt(d)}$ splits into $x - ({fmt(h)}) = {fmt(d)}$ or $x - ({fmt(h)}) = -{fmt(d)}$."
        steps = (
            f"Isolate: ${fmt(a)}|x - ({fmt(h)})| = {fmt(y - k)}$, so $|x - ({fmt(h)})| = {fmt(d)}$.",
            case_txt,
            f"Solutions: $x = {', '.join(fmt(v) for v in s['solutions'])}$ (symmetric about $x = {fmt(h)}$).",
        )
        answer = f"$x \\in \\{{{', '.join(fmt(v) for v in s['solutions'])}\\}}$"
    elif d == 0:
        steps = (
            f"Isolate: $|x - ({fmt(h)})| = 0$.",
            f"Only the vertex itself works: $x = {fmt(h)}$.",
        )
        answer = f"$x = {fmt(h)}$ (unique solution)"
    else:
        steps = (
            f"Isolate: $|x - ({fmt(h)})| = {fmt(d)}$, impossible — an absolute value cannot be negative.",
            "No real solutions.",
        )
        answer = "no real solutions"
    return statement, hints, steps, answer


def _build_mod_inequality(s, meta):
    a, h, k, y = s["a"], s["h"], s["k"], s["target_y"]
    rel = s["relation"]
    d = s["bound_d"]
    statement = (
        f"Solve ${_mod_expr_latex(s)} {rel} {fmt(y)}$ exactly (solution set in interval notation)."
        f"{_constraint_note(meta['constraint'])}"
    )
    hints = (
        f"Isolate the absolute value: $|x - ({fmt(h)})| {rel} {fmt(d)}$ (watch the sign of $a = {fmt(a)}$ when dividing).",
        "A '<' with positive right side gives one bounded interval; '>' gives two rays; impossible/all cases come from the sign of the right side.",
    )
    steps = [f"Isolate: ${fmt(a)}|x - ({fmt(h)})| {rel} {fmt(y - k)}$, i.e. $|x - ({fmt(h)})| {rel} {fmt(d)}$."]
    kind = s["interval_kind"]
    if kind == "bounded":
        steps.append(f"Positive bound: $-{fmt(d)} < x - ({fmt(h)}) < {fmt(d)}$, i.e. ${fmt(s['interval_lo'])} < x < {fmt(s['interval_hi'])}$.")
        answer = f"$({fmt(s['interval_lo'])}, {fmt(s['interval_hi'])})$"
    elif kind == "rays":
        steps.append(f"Positive bound with '{rel}': $x - ({fmt(h)}) < -{fmt(d)}$ or $x - ({fmt(h)}) > {fmt(d)}$.")
        answer = f"$(-\\infty, {fmt(h - d)}) \\cup ({fmt(h + d)}, \\infty)$"
    elif kind == "empty":
        steps.append("The isolated inequality demands an absolute value be negative — impossible.")
        answer = "empty set $\\emptyset$"
    else:
        steps.append("The isolated inequality holds for every real $x$ (absolute value compared against a negative bound in the always-true direction).")
        answer = "$\\mathbb{R}$ (all real numbers)"
    return statement, hints, tuple(steps), answer


def _build_mod_values(s, meta):
    steps = []
    results = []
    for pt in s["eval_points"]:
        inside = pt - s["h"]
        case = f"$x - ({fmt(s['h'])}) = {fmt(inside)}$, so $|x - ({fmt(s['h'])})| = {fmt(abs(inside))}$"
        steps.append(f"At $x = {fmt(pt)}$: {case}; $f({fmt(pt)}) = {fmt(s['a'])} \\cdot {fmt(abs(inside))} + ({fmt(s['k'])}) = {fmt(_mod_value(s, pt))}$.")
        results.append(f"$f({fmt(pt)}) = {fmt(_mod_value(s, pt))}$")
    statement = (
        f"For $f(x) = {_mod_expr_latex(s)}$, evaluate $f$ at "
        f"$x = {', '.join(fmt(p) for p in s['eval_points'])}$ by considering cases for the absolute value."
        f"{_constraint_note(meta['constraint'])}"
    )
    hints = (
        "The absolute value resolves by the sign of $(x - h)$ at each point: left of the vertex, at it, and right of it behave differently.",
    )
    answer = "; ".join(results)
    return statement, hints, tuple(steps), answer


# --------------------------------------------------------------------------
# FUVEST gaps: quadratic functions in vertex form  f(x) = a(x−h)² + k
# --------------------------------------------------------------------------

def _quad_value(s: dict[str, Any], xval: Rational) -> Rational:
    return s["a"] * (xval - s["h"]) ** 2 + s["k"]


def _sample_quadratic(rng: random.Random, difficulty: int, constraint: str,
                      lens: str | None = None) -> dict[str, Any]:
    a_pool = [Rational(v) for v in ["1", "-1", "2", "-2", "3", "-3", "1/2", "-1/2"]]
    if constraint == "downward_parabola":
        a_pool = [v for v in a_pool if v < 0]
    hk_pool = [Rational(v) for v in ["-3", "-2", "-1", "-1/2", "0", "1/2", "1", "2", "3"]]
    for _ in range(800):
        a = rng.choice(a_pool)
        h = rng.choice(hk_pool)
        if constraint == "two_distinct_roots":
            s_disc = rng.choice([Rational(v) for v in ["1", "2", "3", "1/2", "3/2"]])
            k = -a * s_disc ** 2
        elif constraint == "double_root":
            k = Rational(0)
        elif constraint == "no_real_roots":
            s_disc = rng.choice([Rational(v) for v in ["1", "2", "1/2"]])
            k = a * s_disc ** 2
        else:
            k = rng.choice(hk_pool)
        sampled = {"a": a, "h": h, "k": k}
        sampled["expr"] = (a * (X - h) ** 2 + k).expand()
        sampled["interval"] = (h - rng.choice([Rational(2), Rational(3)]),
                               h + rng.choice([Rational(2), Rational(3)]))
        x0 = h + rng.choice([Rational(v) for v in ["-2", "-1", "1", "2"]])
        sampled["eval_x0"] = x0
        sampled["target_y"] = _quad_value(sampled, x0)
        # solution expressions for f(x)=0 and f(x)=target_y, via sympy
        from sympy import solve as _solve

        sampled["root_exprs"] = [str(e) for e in _solve(sampled["expr"], X)
                                 if getattr(e, "is_real", False)]
        sampled["eq_exprs"] = [str(e) for e in _solve(sampled["expr"] - sampled["target_y"], X)
                               if getattr(e, "is_real", False)]
        return sampled
    raise GenerationError(f"could not sample quadratic for constraint {constraint!r}")


def _quadratic_parameters(s: dict[str, Any]) -> dict[str, Any]:
    return {
        "a": rat_str(s["a"]), "h": rat_str(s["h"]), "k": rat_str(s["k"]),
        "interval": [rat_str(s["interval"][0]), rat_str(s["interval"][1])],
        "eval_x0": rat_str(s["eval_x0"]), "target_y": rat_str(s["target_y"]),
        "root_exprs": list(s["root_exprs"]), "eq_exprs": list(s["eq_exprs"]),
    }


def _quad_expr_latex(s: dict[str, Any]) -> str:
    a, h, k = s["a"], s["h"], s["k"]
    inner = f"(x - ({fmt(h)}))" if h >= 0 else f"(x + {fmt(-h)})"
    if h == 0:
        inner = "x"
    lead = "" if a == 1 else f"{fmt(a)}"
    const = f" + ({fmt(k)})" if k != 0 else ""
    if a == -1:
        lead = "-"
    return f"{lead}{inner}^2{const}" if lead else f"{inner}^2{const}"


def _build_quad_vertex_graph(s, meta):
    from sympy import sqrt as _sqrt

    lang = meta.get("lang", "en")
    a, h, k = s["a"], s["h"], s["k"]
    disc = -k / a
    if disc > 0:
        root_expr = _sqrt(disc).simplify()
        zeros_txt = _tr(lang,
                        f"$x = {latex((h - root_expr).simplify())}$ and $x = {latex((h + root_expr).simplify())}$",
                        f"$x = {latex((h - root_expr).simplify())}$ e $x = {latex((h + root_expr).simplify())}$",
                        f"$x = {latex((h - root_expr).simplify())}$ y $x = {latex((h + root_expr).simplify())}$")
    elif disc == 0:
        zeros_txt = _tr(lang,
                        f"$x = {fmt(h)}$ (double root)",
                        f"$x = {fmt(h)}$ (raiz dupla)",
                        f"$x = {fmt(h)}$ (raíz doble)")
    else:
        zeros_txt = _tr(lang, "no real zeros", "sem raízes reais", "sin raíces reales")
    opening = _tr(lang, "upward" if a > 0 else "downward",
                  "para cima" if a > 0 else "para baixo",
                  "hacia arriba" if a > 0 else "hacia abajo")
    extremum = _tr(lang, "minimum" if a > 0 else "maximum",
                   "mínimo" if a > 0 else "máximo",
                   "mínimo" if a > 0 else "máximo")
    range_txt = f"$[{fmt(k)}, \\infty)$" if a > 0 else f"$(-\\infty, {fmt(k)}]$"
    statement = (
        _tr(lang,
            f"Let $f(x) = {_quad_expr_latex(s)}$ (vertex form). State the vertex, axis of symmetry, "
            f"opening, range, $x$-intercepts (zeros), and $y$-intercept. Is the vertex a maximum or minimum?",
            f"Seja $f(x) = {_quad_expr_latex(s)}$ (forma de vértice). Indique o vértice, o eixo de simetria, "
            f"a abertura, o intervalo de imagem, as interseções com o eixo x (zeros) e o intercepto em y. O vértice é um máximo ou um mínimo?",
            f"Sea $f(x) = {_quad_expr_latex(s)}$ (forma de vértice). Indique el vértice, el eje de simetría, "
            f"la abertura, el rango, las intersecciones con el eje x (ceros) y la intersección con el eje y. ¿El vértice es un máximo o un mínimo?")
        + _constraint_note(meta['constraint'], lang)
    )
    hints = (
        _tr(lang,
            "Vertex form reads everything off: vertex $(h, k)$, axis $x = h$, opening from the sign of $a$.",
            "A forma de vértice lê tudo diretamente: vértice $(h, k)$, eixo $x = h$, abertura pelo sinal de $a$.",
            "La forma de vértice lee todo directamente: vértice $(h, k)$, eje $x = h$, abertura por el signo de $a$."),
        _tr(lang,
            "Zeros: $(x-h)^2 = -k/a$ — the sign of the right side decides two / one / no real zeros.",
            "Zeros: $(x-h)^2 = -k/a$ — o sinal do lado direito decide duas / uma / nenhuma raiz real.",
            "Ceros: $(x-h)^2 = -k/a$ — el signo del lado derecho decide dos / una / ninguna raíz real."),
    )
    pos_word = _tr(lang, "positive" if a > 0 else "negative",
                   "positivo" if a > 0 else "negativo",
                   "positivo" if a > 0 else "negativo")
    steps = (
        _tr(lang,
            f"Vertex $({fmt(h)}, {fmt(k)})$; axis of symmetry $x = {fmt(h)}$; $a = {fmt(a)}$ {'positive' if a > 0 else 'negative'} so the parabola opens {opening} and the vertex is a {extremum} (value {fmt(k)}). Range: {range_txt}.",
            f"Vértice $({fmt(h)}, {fmt(k)})$; eixo de simetria $x = {fmt(h)}$; $a = {fmt(a)}$ é {pos_word}, logo a parábola abre {opening} e o vértice é um {extremum} (valor {fmt(k)}). Intervalo de imagem: {range_txt}.",
            f"Vértice $({fmt(h)}, {fmt(k)})$; eje de simetría $x = {fmt(h)}$; $a = {fmt(a)}$ es {pos_word}, luego la parábola abre {opening} y el vértice es un {extremum} (valor {fmt(k)}). Rango: {range_txt}."),
        _tr(lang,
            f"Zeros from $(x - ({fmt(h)}))^2 = {fmt(disc)}$: {zeros_txt}.",
            f"Zeros a partir de $(x - ({fmt(h)}))^2 = {fmt(disc)}$: {zeros_txt}.",
            f"Ceros a partir de $(x - ({fmt(h)}))^2 = {fmt(disc)}$: {zeros_txt}."),
        _tr(lang,
            f"$y$-intercept: $f(0) = {fmt(_quad_value(s, Rational(0)))}$.",
            f"Intercepto em y: $f(0) = {fmt(_quad_value(s, Rational(0)))}$.",
            f"Intersección con el eje y: $f(0) = {fmt(_quad_value(s, Rational(0)))}$."),
    )
    answer = _tr(lang,
                 (f"vertex $({fmt(h)}, {fmt(k)})$ ({extremum}); axis $x={fmt(h)}$; opens {opening}; "
                  f"range {range_txt}; zeros: {zeros_txt}; $f(0)={fmt(_quad_value(s, Rational(0)))}$"),
                 (f"vértice $({fmt(h)}, {fmt(k)})$ ({extremum}); eixo $x={fmt(h)}$; abre {opening}; "
                  f"intervalo de imagem {range_txt}; zeros: {zeros_txt}; $f(0)={fmt(_quad_value(s, Rational(0)))}$"),
                 (f"vértice $({fmt(h)}, {fmt(k)})$ ({extremum}); eje $x={fmt(h)}$; abre {opening}; "
                  f"rango {range_txt}; ceros: {zeros_txt}; $f(0)={fmt(_quad_value(s, Rational(0)))}$"))
    return statement, hints, steps, answer


def _build_quad_roots(s, meta):
    from sympy import sqrt as _sqrt

    lang = meta.get("lang", "en")
    a, h, k = s["a"], s["h"], s["k"]
    disc = -k / a
    statement = (
        _tr(lang,
            f"Solve ${_quad_expr_latex(s)} = 0$ exactly (real solutions; simplify radicals).",
            f"Resolva ${_quad_expr_latex(s)} = 0$ exatamente (soluções reais; simplifique os radicais).",
            f"Resuelva ${_quad_expr_latex(s)} = 0$ exactamente (soluciones reales; simplifique los radicales).")
        + _constraint_note(meta['constraint'], lang)
    )
    hints = (
        _tr(lang,
            "Isolate the square first: $(x-h)^2 = -k/a$, then case on the sign of the right side before taking roots.",
            "Isole primeiro o quadrado: $(x-h)^2 = -k/a$ e analise o sinal do lado direito antes de extrair raízes.",
            "Aísle primero el cuadrado: $(x-h)^2 = -k/a$ y analice el signo del lado derecho antes de extraer raíces."),
    )
    if disc > 0:
        root_expr = _sqrt(disc).simplify()
        steps = (
            _tr(lang,
                f"Isolate: $({fmt(a)})(x - ({fmt(h)}))^2 = {fmt(-k)}$, so $(x - ({fmt(h)}))^2 = {fmt(disc)}$.",
                f"Isole: $({fmt(a)})(x - ({fmt(h)}))^2 = {fmt(-k)}$, logo $(x - ({fmt(h)}))^2 = {fmt(disc)}$.",
                f"Aísle: $({fmt(a)})(x - ({fmt(h)}))^2 = {fmt(-k)}$, luego $(x - ({fmt(h)}))^2 = {fmt(disc)}$."),
            _tr(lang,
                f"Take square roots: $x - ({fmt(h)}) = \\pm {latex(root_expr)}$.",
                f"Extraia as raízes quadradas: $x - ({fmt(h)}) = \\pm {latex(root_expr)}$.",
                f"Extraiga las raíces cuadradas: $x - ({fmt(h)}) = \\pm {latex(root_expr)}$."),
            _tr(lang,
                f"Solutions: $x = {latex((h - root_expr).simplify())}$ and $x = {latex((h + root_expr).simplify())}$ (two distinct real roots).",
                f"Soluções: $x = {latex((h - root_expr).simplify())}$ e $x = {latex((h + root_expr).simplify())}$ (duas raízes reais distintas).",
                f"Soluciones: $x = {latex((h - root_expr).simplify())}$ y $x = {latex((h + root_expr).simplify())}$ (dos raíces reales distintas)."),
        )
        answer = f"$x = {latex((h - root_expr).simplify())}$, $x = {latex((h + root_expr).simplify())}$"
    elif disc == 0:
        steps = (
            _tr(lang,
                f"Isolate: $(x - ({fmt(h)}))^2 = 0$.",
                f"Isole: $(x - ({fmt(h)}))^2 = 0$.",
                f"Aísle: $(x - ({fmt(h)}))^2 = 0$."),
            _tr(lang,
                f"Double root at the vertex: $x = {fmt(h)}$.",
                f"Raiz dupla no vértice: $x = {fmt(h)}$.",
                f"Raíz doble en el vértice: $x = {fmt(h)}$."),
        )
        answer = _tr(lang,
                     f"$x = {fmt(h)}$ (double root)",
                     f"$x = {fmt(h)}$ (raiz dupla)",
                     f"$x = {fmt(h)}$ (raíz doble)")
    else:
        steps = (
            _tr(lang,
                f"Isolate: $(x - ({fmt(h)}))^2 = {fmt(disc)} < 0$ — impossible over the reals.",
                f"Isole: $(x - ({fmt(h)}))^2 = {fmt(disc)} < 0$ — impossível sobre os reais.",
                f"Aísle: $(x - ({fmt(h)}))^2 = {fmt(disc)} < 0$ — imposible sobre los reales."),
            _tr(lang,
                "No real roots (discriminant-type quantity $-k/a$ is negative).",
                "Sem raízes reais (a quantidade $-k/a$ é negativa).",
                "Sin raíces reales (la cantidad $-k/a$ es negativa)."),
        )
        answer = _tr(lang, "no real solutions", "sem soluções reais", "sin soluciones reales")
    return statement, hints, steps, answer


def _build_quad_optimization_interval(s, meta):
    lang = meta.get("lang", "en")
    lo, hi = s["interval"]
    a, h = s["a"], s["h"]
    candidates = [lo, hi] + ([h] if lo < h < hi else [])
    values = [(cand, _quad_value(s, cand)) for cand in candidates]
    max_val = max(v for _c, v in values)
    min_val = min(v for _c, v in values)
    max_at = [c for c, v in values if v == max_val]
    min_at = [c for c, v in values if v == min_val]
    steps = [_tr(lang,
                 f"Candidates on $[{fmt(lo)}, {fmt(hi)}]$: endpoints and (if inside) the vertex $x = {fmt(h)}$: {', '.join(fmt(c) for c in candidates)}.",
                 f"Candidatos em $[{fmt(lo)}, {fmt(hi)}]$: extremos e (se dentro do intervalo) o vértice $x = {fmt(h)}$: {', '.join(fmt(c) for c in candidates)}.",
                 f"Candidatos en $[{fmt(lo)}, {fmt(hi)}]$: extremos y (si está dentro) el vértice $x = {fmt(h)}$: {', '.join(fmt(c) for c in candidates)}.")]
    for cand, val in values:
        kind_word = _tr(lang,
                        "vertex" if cand == h and lo < h < hi else "endpoint",
                        "vértice" if cand == h and lo < h < hi else "extremo do intervalo",
                        "vértice" if cand == h and lo < h < hi else "extremo del intervalo")
        steps.append(f"$f({fmt(cand)}) = {fmt(val)}$ ({kind_word}).")
    steps.append(_tr(lang,
                     f"Largest/smallest candidate values give the absolute extrema: max ${fmt(max_val)}$, min ${fmt(min_val)}$.",
                     f"Os maiores/menores valores candidatos dão os extremos absolutos: máx ${fmt(max_val)}$, mín ${fmt(min_val)}$.",
                     f"Los valores candidatos mayor/menor dan los extremos absolutos: máx ${fmt(max_val)}$, mín ${fmt(min_val)}$."))
    statement = (
        _tr(lang,
            f"Let $f(x) = {_quad_expr_latex(s)}$. Find the absolute maximum and minimum of $f$ "
            f"on $[{fmt(lo)}, {fmt(hi)}]$ and where they occur.",
            f"Seja $f(x) = {_quad_expr_latex(s)}$. Determine o máximo e o mínimo absolutos de $f$ "
            f"em $[{fmt(lo)}, {fmt(hi)}]$ e onde ocorrem.",
            f"Sea $f(x) = {_quad_expr_latex(s)}$. Halle el máximo y el mínimo absolutos de $f$ "
            f"en $[{fmt(lo)}, {fmt(hi)}]$ y dónde ocurren.")
        + _constraint_note(meta['constraint'], lang)
    )
    hints = (
        _tr(lang,
            "A parabola's extrema on a closed interval are at the vertex (if inside) or at an endpoint — evaluate all candidates.",
            "Os extremos de uma parábola em um intervalo fechado estão no vértice (se dentro) ou em um extremo do intervalo — avalie todos os candidatos.",
            "Los extremos de una parábola en un intervalo cerrado están en el vértice (si está dentro) o en un extremo del intervalo — evalúe todos los candidatos."),
        _tr(lang,
            "The vertex is a max or min depending on the opening; endpoints can still win on the other side.",
            "O vértice é máximo ou mínimo conforme a abertura; um extremo do intervalo ainda pode vencer do outro lado.",
            "El vértice es un máximo o un mínimo según la abertura; un extremo del intervalo aún puede ganar del otro lado."),
    )
    answer = _tr(lang,
                 (f"absolute maximum ${fmt(max_val)}$ at $x = {', '.join(fmt(c) for c in max_at)}$; "
                  f"absolute minimum ${fmt(min_val)}$ at $x = {', '.join(fmt(c) for c in min_at)}$"),
                 (f"máximo absoluto ${fmt(max_val)}$ em $x = {', '.join(fmt(c) for c in max_at)}$; "
                  f"mínimo absoluto ${fmt(min_val)}$ em $x = {', '.join(fmt(c) for c in min_at)}$"),
                 (f"máximo absoluto ${fmt(max_val)}$ en $x = {', '.join(fmt(c) for c in max_at)}$; "
                  f"mínimo absoluto ${fmt(min_val)}$ en $x = {', '.join(fmt(c) for c in min_at)}$"))
    return statement, hints, tuple(steps), answer


def _build_quad_equation_value(s, meta):
    from sympy import sqrt as _sqrt

    lang = meta.get("lang", "en")
    a, h, k, y = s["a"], s["h"], s["k"], s["target_y"]
    disc = (y - k) / a
    statement = (
        _tr(lang,
            f"Solve ${_quad_expr_latex(s)} = {fmt(y)}$ exactly (all real solutions).",
            f"Resolva ${_quad_expr_latex(s)} = {fmt(y)}$ exatamente (todas as soluções reais).",
            f"Resuelva ${_quad_expr_latex(s)} = {fmt(y)}$ exactamente (todas las soluciones reales).")
        + _constraint_note(meta['constraint'], lang)
    )
    hints = (
        _tr(lang,
            "Isolate $(x-h)^2 = (y-k)/a$ first; the sign of the right side decides two / one / no solutions.",
            "Isole $(x-h)^2 = (y-k)/a$ primeiro; o sinal do lado direito decide duas / uma / nenhuma solução.",
            "Aísle $(x-h)^2 = (y-k)/a$ primero; el signo del lado derecho decide dos / una / ninguna solución."),
    )
    if disc > 0:
        root_expr = _sqrt(disc).simplify()
        steps = (
            _tr(lang,
                f"Isolate: $(x - ({fmt(h)}))^2 = {fmt(disc)}$.",
                f"Isole: $(x - ({fmt(h)}))^2 = {fmt(disc)}$.",
                f"Aísle: $(x - ({fmt(h)}))^2 = {fmt(disc)}$."),
            _tr(lang,
                f"Square roots: $x - ({fmt(h)}) = \\pm {latex(root_expr)}$, giving $x = {latex((h - root_expr).simplify())}$ and $x = {latex((h + root_expr).simplify())}$.",
                f"Raízes quadradas: $x - ({fmt(h)}) = \\pm {latex(root_expr)}$, dando $x = {latex((h - root_expr).simplify())}$ e $x = {latex((h + root_expr).simplify())}$.",
                f"Raíces cuadradas: $x - ({fmt(h)}) = \\pm {latex(root_expr)}$, dando $x = {latex((h - root_expr).simplify())}$ y $x = {latex((h + root_expr).simplify())}$."),
        )
        answer = f"$x = {latex((h - root_expr).simplify())}$, $x = {latex((h + root_expr).simplify())}$"
    elif disc == 0:
        steps = (_tr(lang,
                     f"Isolate: $(x - ({fmt(h)}))^2 = 0$.",
                     f"Isole: $(x - ({fmt(h)}))^2 = 0$.",
                     f"Aísle: $(x - ({fmt(h)}))^2 = 0$."),
                 _tr(lang,
                     f"Unique solution $x = {fmt(h)}$ (the vertex value).",
                     f"Solução única $x = {fmt(h)}$ (o valor do vértice).",
                     f"Solución única $x = {fmt(h)}$ (el valor del vértice)."))
        answer = _tr(lang,
                     f"$x = {fmt(h)}$ (unique)",
                     f"$x = {fmt(h)}$ (única)",
                     f"$x = {fmt(h)}$ (única)")
    else:
        steps = (_tr(lang,
                     f"Isolate: $(x - ({fmt(h)}))^2 = {fmt(disc)} < 0$ — impossible over the reals.",
                     f"Isole: $(x - ({fmt(h)}))^2 = {fmt(disc)} < 0$ — impossível sobre os reais.",
                     f"Aísle: $(x - ({fmt(h)}))^2 = {fmt(disc)} < 0$ — imposible sobre los reales."),
                 _tr(lang, "No real solutions.", "Sem soluções reais.", "Sin soluciones reales."))
        answer = _tr(lang, "no real solutions", "sem soluções reais", "sin soluciones reales")
    return statement, hints, steps, answer


# --------------------------------------------------------------------------
# FUVEST gaps: affine functions  f(x) = ax + b
# --------------------------------------------------------------------------

def _sample_affine(rng: random.Random, difficulty: int, constraint: str,
                   lens: str | None = None) -> dict[str, Any]:
    if constraint == "increasing":
        a_pool = [Rational(v) for v in ["1", "2", "3", "1/2", "3/2"]]
    elif constraint == "decreasing":
        a_pool = [Rational(v) for v in ["-1", "-2", "-3", "-1/2", "-3/2"]]
    elif constraint == "fractional_slope":
        a_pool = [Rational(v) for v in ["1/2", "-1/2", "3/2", "-3/2", "5/2", "-5/2"]]
    else:
        a_pool = [Rational(v) for v in ["1", "-1", "2", "-2", "3", "-3", "1/2", "-1/2"]]
    for _ in range(500):
        a = rng.choice(a_pool)
        b = Rational(0) if constraint == "through_origin" else \
            rng.choice([Rational(v) for v in ["-3", "-2", "-1", "0", "1", "2", "3"]])
        sampled: dict[str, Any] = {"a": a, "b": b, "points": [], "point": None,
                                   "table_xs": [], "query_x": None, "x1": None, "x2": None}
        if lens == "slope_intercept":
            x1, x2 = rng.sample(range(-4, 6), 2)
            sampled.update({"x1": Rational(x1), "x2": Rational(x2),
                            "points": [[Rational(x1), a * x1 + b], [Rational(x2), a * x2 + b]]})
        elif lens == "parallel_perpendicular":
            px = Rational(rng.randint(-4, 5))
            py = a * px + b + rng.choice([Rational(v) for v in ["-3", "-2", "-1", "1", "2", "3"]])
            sampled["point"] = [px, py]
        elif lens == "table_values":
            xs = sorted(rng.sample(range(-3, 6), 3))
            sampled["table_xs"] = [Rational(v) for v in xs]
            sampled["points"] = [[Rational(v), a * v + b] for v in xs]
            rest = [v for v in range(-3, 7) if v not in xs]
            sampled["query_x"] = Rational(rng.choice(rest))
        return sampled
    raise GenerationError(f"could not sample affine function for constraint {constraint!r}")


def _affine_parameters(s: dict[str, Any]) -> dict[str, Any]:
    def pt(p):
        return None if p is None else [rat_str(p[0]), rat_str(p[1])]
    return {
        "a": rat_str(s["a"]), "b": rat_str(s["b"]),
        "points": [pt(p) for p in s["points"]], "point": pt(s["point"]),
        "table_xs": [rat_str(v) for v in s["table_xs"]],
        "query_x": None if s["query_x"] is None else rat_str(s["query_x"]),
        "x1": None if s["x1"] is None else rat_str(s["x1"]),
        "x2": None if s["x2"] is None else rat_str(s["x2"]),
    }


def _affine_latex(s: dict[str, Any]) -> str:
    a, b = s["a"], s["b"]
    term = f"{fmt(a)}x" if a != 1 else "x"
    if a == -1:
        term = "-x"
    return f"{term} + ({fmt(b)})" if b != 0 else term


def _build_aff_slope_intercept(s, meta):
    (x1, y1), (x2, y2) = s["points"]
    statement = (
        f"A line passes through $({fmt(x1)}, {fmt(y1)})$ and $({fmt(x2)}, {fmt(y2)})$. "
        f"Find its equation in slope-intercept form $y = ax + b$."
        f"{_constraint_note(meta['constraint'])}"
    )
    hints = (
        "Slope first: $a = \\frac{y_2 - y_1}{x_2 - x_1}$; then $b$ from either point: $b = y_1 - a x_1$.",
    )
    steps = (
        f"Slope: $a = \\frac{{{fmt(y2)} - ({fmt(y1)})}}{{{fmt(x2)} - ({fmt(x1)})}} = {fmt(s['a'])}$.",
        f"Intercept from $({fmt(x1)}, {fmt(y1)})$: $b = {fmt(y1)} - ({fmt(s['a'])})({fmt(x1)}) = {fmt(s['b'])}$.",
        f"Equation: $y = {_affine_latex(s)}$.",
    )
    answer = f"$y = {_affine_latex(s)}$ ($a = {fmt(s['a'])}$, $b = {fmt(s['b'])}$)"
    return statement, hints, steps, answer


def _build_aff_parallel_perp(s, meta):
    px, py = s["point"]
    a = s["a"]
    par_b = py - a * px
    perp_slope = -1 / a
    perp_b = py - perp_slope * px
    par_expr = f"{fmt(a)}x + ({fmt(par_b)})" if a != 1 else f"x + ({fmt(par_b)})"
    if a == -1:
        par_expr = f"-x + ({fmt(par_b)})"
    perp_expr = f"{fmt(perp_slope)}x + ({fmt(perp_b)})"
    statement = (
        f"Given the line $y = {_affine_latex(s)}$ and the point $({fmt(px)}, {fmt(py)})$, "
        f"find the equations of the line through the point (a) parallel to it and "
        f"(b) perpendicular to it.{_constraint_note(meta['constraint'])}"
    )
    hints = (
        "Parallel keeps the slope; perpendicular flips to the negative reciprocal slope. Then use point-slope form through the given point.",
    )
    steps = (
        f"Parallel: same slope $a = {fmt(a)}$ through $({fmt(px)}, {fmt(py)})$: $b = {fmt(py)} - ({fmt(a)})({fmt(px)}) = {fmt(par_b)}$, so $y = {par_expr}$.",
        f"Perpendicular: slope $-1/a = {fmt(perp_slope)}$ through the point: $b = {fmt(perp_b)}$, so $y = {perp_expr}$.",
    )
    answer = f"(a) $y = {par_expr}$; (b) $y = {perp_expr}$"
    return statement, hints, steps, answer


def _build_aff_zero_monotonic(s, meta):
    a, b = s["a"], s["b"]
    zero = -b / a
    mono = "increasing" if a > 0 else "decreasing"
    statement = (
        f"For $f(x) = {_affine_latex(s)}$, find the zero of $f$, state whether $f$ is "
        f"increasing or decreasing, and give its domain and range."
        f"{_constraint_note(meta['constraint'])}"
    )
    hints = (
        "Zero means $f(x) = 0$: solve $ax + b = 0$. The sign of $a$ alone decides monotonicity; a non-constant affine function hits every real value.",
    )
    steps = (
        f"Zero: ${fmt(a)}x + ({fmt(b)}) = 0$ gives $x = {fmt(zero)}$.",
        f"Slope $a = {fmt(a)}$ is {'positive' if a > 0 else 'negative'}: $f$ is {mono} on all of $\\mathbb{{R}}$.",
        "Domain $\\mathbb{R}$, range $\\mathbb{R}$ (a non-constant affine function is a bijection onto the reals).",
    )
    answer = f"zero at $x = {fmt(zero)}$; {mono}; domain/range $\\mathbb{{R}}$"
    return statement, hints, steps, answer


def _build_aff_table_values(s, meta):
    qx = s["query_x"]
    table_txt = "; ".join(f"$x = {fmt(x)} \\Rightarrow y = {fmt(y)}$" for x, y in s["points"])
    statement = (
        f"The affine function $f$ satisfies: {table_txt}. Find $f({fmt(qx)})$ "
        f"(determine $f$ first).{_constraint_note(meta['constraint'])}"
    )
    hints = (
        "Two table rows determine slope and intercept; then evaluate at the queried $x$.",
    )
    steps = (
        f"From two rows, slope $a = {fmt(s['a'])}$ and intercept $b = {fmt(s['b'])}$, so $f(x) = {_affine_latex(s)}$.",
        f"Evaluate: $f({fmt(qx)}) = {fmt(s['a'])}({fmt(qx)}) + ({fmt(s['b'])}) = {fmt(s['a'] * qx + s['b'])}$.",
    )
    answer = f"$f({fmt(qx)}) = {fmt(s['a'] * qx + s['b'])}$"
    return statement, hints, steps, answer


# --------------------------------------------------------------------------
# FUVEST gaps: function composition  (f ∘ g)(x) with simple outer/inner forms
# --------------------------------------------------------------------------

def _comp_fn_latex(spec: dict[str, Any], arg_latex: str) -> str:
    kind = spec["kind"]
    if kind == "linear":
        m, c = Rational(spec["m"]), Rational(spec["c"])
        lead = "" if m == 1 else ("-" if m == -1 else f"{fmt(m)}")
        expr = f"{lead}{arg_latex}" if lead else arg_latex
        return f"{expr} + ({fmt(c)})" if c != 0 else expr
    if kind == "quadratic":
        return f"({arg_latex})^2 + ({fmt(Rational(spec['c']))})"
    return f"2^{{{arg_latex}}}"


def _comp_fn_expr(spec: dict[str, Any], expr):
    kind = spec["kind"]
    if kind == "linear":
        return Rational(spec["m"]) * expr + Rational(spec["c"])
    if kind == "quadratic":
        return expr ** 2 + Rational(spec["c"])
    from sympy import exp as _exp, log as _log
    return _exp(expr * _log(2))


def _comp_fn_value(spec: dict[str, Any], val: Rational) -> Rational:
    kind = spec["kind"]
    if kind == "linear":
        return Rational(spec["m"]) * val + Rational(spec["c"])
    if kind == "quadratic":
        return val ** 2 + Rational(spec["c"])
    return Rational(2) ** val


def _lin_spec(m: Rational, c: Rational) -> dict[str, Any]:
    return {"kind": "linear", "m": rat_str(m), "c": rat_str(c)}


def _quad_spec(c: Rational) -> dict[str, Any]:
    return {"kind": "quadratic", "m": "1", "c": rat_str(c)}


def _exp_spec() -> dict[str, Any]:
    return {"kind": "exp", "m": "1", "c": "0"}


def _sample_composition(rng: random.Random, difficulty: int, constraint: str,
                        lens: str | None = None) -> dict[str, Any]:
    int_pool = [Rational(v) for v in ["-3", "-2", "-1", "1", "2", "3"]]
    half_pool = int_pool + [Rational(v) for v in ["-1/2", "1/2", "3/2"]]
    c_pool = [Rational(v) for v in ["-2", "-1", "0", "1", "2", "3"]]
    for _ in range(900):
        # outer form
        if constraint == "outer_quadratic":
            outer_kind = "quadratic"
        elif constraint == "outer_exponential":
            outer_kind = "exp"
        elif lens == "composition_equation" and rng.random() < 0.5:
            outer_kind = rng.choice(["quadratic", "exp"])
        else:
            outer_kind = rng.choice(["linear", "quadratic", "exp"])
        # inner form
        if constraint == "inner_linear":
            inner_kind = "linear"
        elif lens == "composition_equation" and outer_kind in ("quadratic", "exp"):
            inner_kind = "linear"
        else:
            inner_kind = rng.choice(["linear", "quadratic", "exp"])
        if outer_kind == "linear":
            outer = _lin_spec(rng.choice(half_pool), rng.choice(c_pool))
        elif outer_kind == "quadratic":
            outer = _quad_spec(rng.choice(c_pool))
        else:
            outer = _exp_spec()
        if inner_kind == "linear":
            # integer coefficients when the outer function is exponential
            # (keeps evaluations at integer points rational)
            m_pool = int_pool if outer_kind == "exp" else half_pool
            inner = _lin_spec(rng.choice(m_pool), rng.choice(c_pool))
        elif inner_kind == "quadratic":
            inner = _quad_spec(rng.choice(c_pool))
        else:
            inner = _exp_spec()
        sampled: dict[str, Any] = {
            "outer": outer, "inner": inner, "eval_point": None,
            "eval_fg": None, "eval_gf": None, "target_y": None,
            "solution_x0": None, "solutions": [],
        }
        if lens == "composition_evaluate":
            a_point = Rational(rng.randint(-2, 3))
            try:
                fg = _comp_fn_value(outer, _comp_fn_value(inner, a_point))
                gf = _comp_fn_value(inner, _comp_fn_value(outer, a_point))
            except Exception:
                continue
            if fg.is_Rational is not True and not isinstance(fg, Rational):
                # exp outer with fractional inner value -> irrational; skip
                from sympy import Rational as _R
                if not _R(fg).is_Rational if hasattr(_R(fg), "is_Rational") else True:
                    pass
            sampled.update({"eval_point": a_point, "eval_fg": fg, "eval_gf": gf})
            # require exact rational evaluations
            from sympy import Rational as _R2
            if not (_R2(fg).is_Rational and _R2(gf).is_Rational):
                continue
            sampled["eval_fg"] = _R2(fg)
            sampled["eval_gf"] = _R2(gf)
        if lens == "composition_equation":
            x0 = Rational(rng.randint(-3, 4))
            try:
                y_val = _comp_fn_value(outer, _comp_fn_value(inner, x0))
            except Exception:
                continue
            from sympy import Rational as _R3
            if not _R3(y_val).is_Rational:
                continue
            from sympy import solve as _solve
            comp_expr = _comp_fn_expr(outer, _comp_fn_expr(inner, X))
            sols = _solve(comp_expr - _R3(y_val), X)
            rational_sols = sorted({Rational(s) for s in sols if getattr(s, "is_Rational", False)})
            if x0 not in rational_sols or len(rational_sols) > 2:
                continue
            sampled.update({"target_y": _R3(y_val), "solution_x0": x0,
                            "solutions": rational_sols})
        if constraint == "noncommutative":
            try:
                fg1 = _comp_fn_value(outer, _comp_fn_value(inner, Rational(1)))
                gf1 = _comp_fn_value(inner, _comp_fn_value(outer, Rational(1)))
                if abs(float(fg1) - float(gf1)) < 1e-9:
                    continue
            except Exception:
                continue
        return sampled
    raise GenerationError(f"could not sample composition for constraint {constraint!r}")


def _composition_parameters(s: dict[str, Any]) -> dict[str, Any]:
    def opt(v, conv=rat_str):
        return None if v is None else conv(v)
    return {
        "outer": dict(s["outer"]), "inner": dict(s["inner"]),
        "eval_point": opt(s["eval_point"]), "eval_fg": opt(s["eval_fg"]),
        "eval_gf": opt(s["eval_gf"]), "target_y": opt(s["target_y"]),
        "solution_x0": opt(s["solution_x0"]),
        "solutions": [rat_str(v) for v in s["solutions"]],
    }


def _comp_latex(s: dict[str, Any], order: str) -> str:
    if order == "fg":
        return _comp_fn_latex(s["outer"], _comp_fn_latex(s["inner"], "x"))
    return _comp_fn_latex(s["inner"], _comp_fn_latex(s["outer"], "x"))


def _build_comp_formula(s, meta):
    comp = _comp_fn_expr(s["outer"], _comp_fn_expr(s["inner"], X))
    inner_txt = _comp_fn_latex(s["inner"], "x")
    outer_txt = _comp_fn_latex(s["outer"], inner_txt)
    statement = (
        f"Let $f$ be given by the outer rule and $g$ by the inner rule in "
        f"$f(g(x))$ where $g(x) = {_comp_fn_latex(s['inner'], 'x')}$ and applying $f$ gives "
        f"${outer_txt}$ after substitution. Find a simplified formula for $(f \\circ g)(x)$."
        f"{_constraint_note(meta['constraint'])}"
    )
    hints = (
        "Composition is substitution: first compute $g(x)$, then feed that whole expression into $f$.",
        "Simplify powers/products after substituting — parentheses matter.",
    )
    steps = (
        f"Inner function: $g(x) = {_comp_fn_latex(s['inner'], 'x')}$.",
        f"Substitute into $f$: $(f \\circ g)(x) = {outer_txt}$.",
        f"Simplified: $(f \\circ g)(x) = {latex(comp.expand() if hasattr(comp, 'expand') else comp)}$.",
    )
    answer = f"$(f \\circ g)(x) = {latex(comp.expand() if hasattr(comp, 'expand') else comp)}$"
    return statement, hints, steps, answer


def _build_comp_evaluate(s, meta):
    a_point = s["eval_point"]
    inner_val = _comp_fn_value(s["inner"], a_point)
    outer_val = s["eval_fg"]
    statement = (
        f"Let $g(x) = {_comp_fn_latex(s['inner'], 'x')}$ and $f$ be the outer function with "
        f"$f(t) = {_comp_fn_latex(s['outer'], 't')}$. Compute $(f \\circ g)({fmt(a_point)})$ and "
        f"$(g \\circ f)({fmt(a_point)})$."
        f"{_constraint_note(meta['constraint'])}"
    )
    hints = (
        "Work inside-out: evaluate the inner function at the point first, then feed that number to the outer function. Reverse the order for $g \\circ f$.",
    )
    steps = (
        f"Inner first: $g({fmt(a_point)}) = {fmt(inner_val)}$, then $f({fmt(inner_val)}) = {fmt(outer_val)}$. So $(f \\circ g)({fmt(a_point)}) = {fmt(outer_val)}$.",
        f"Reverse order: $f({fmt(a_point)}) = {fmt(_comp_fn_value(s['outer'], a_point))}$, then $g$ of that is ${fmt(s['eval_gf'])}$. So $(g \\circ f)({fmt(a_point)}) = {fmt(s['eval_gf'])}$.",
    )
    answer = f"$(f \\circ g)({fmt(a_point)}) = {fmt(outer_val)}$; $(g \\circ f)({fmt(a_point)}) = {fmt(s['eval_gf'])}$"
    return statement, hints, steps, answer


def _build_comp_equation(s, meta):
    outer, inner = s["outer"], s["inner"]
    y = s["target_y"]
    sols = s["solutions"]
    statement = (
        f"Solve $(f \\circ g)(x) = {fmt(y)}$ for real $x$, where "
        f"$g(x) = {_comp_fn_latex(inner, 'x')}$ and $f(t) = {_comp_fn_latex(outer, 't')}$."
        f"{_constraint_note(meta['constraint'])}"
    )
    hints = (
        "Undo the outer function first (inverse operation), then solve the inner equation for $x$.",
    )
    # intermediate inner value(s): apply inverse outer to y, per outer kind
    steps = []
    if outer["kind"] == "linear":
        m_o, c_o = Rational(outer["m"]), Rational(outer["c"])
        inner_val = (y - c_o) / m_o
        steps.append(f"Undo the outer linear function: $g(x) = \\frac{{{fmt(y)} - ({fmt(c_o)})}}{{{fmt(m_o)}}} = {fmt(inner_val)}$.")
        inner_vals = [inner_val]
    elif outer["kind"] == "quadratic":
        from sympy import sqrt as _sqrt
        c_o = Rational(outer["c"])
        disc = y - c_o
        root_expr = _sqrt(disc).simplify()
        steps.append(f"Undo the outer square: $g(x) = \\pm\\sqrt{{{fmt(y)} - ({fmt(c_o)})}} = \\pm {latex(root_expr)}$ (two cases).")
        inner_vals = [root_expr, -root_expr]
    else:  # exp outer 2^t = y
        from sympy import log as _log
        steps.append(f"Undo the outer exponential: $g(x) = \\log_2({fmt(y)})$ — by construction this is ${fmt(_comp_fn_value(inner, s['solution_x0']))}$.")
        inner_vals = [_comp_fn_value(inner, s["solution_x0"])]
    for val in inner_vals:
        if inner["kind"] == "linear":
            m_i, c_i = Rational(inner["m"]), Rational(inner["c"])
            steps.append(f"Solve the inner linear equation {fmt(m_i)}x + ({fmt(c_i)}) = {latex(val) if not getattr(val, 'is_Rational', False) else fmt(val)}: $x = {fmt((Rational(val) - c_i) / m_i) if getattr(val, 'is_Rational', False) else '...'}$ (this branch).")
        elif inner["kind"] == "quadratic":
            steps.append(f"Solve the inner quadratic $x^2 + ({fmt(Rational(inner['c']))}) = {latex(val) if not getattr(val, 'is_Rational', False) else fmt(val)}$ by isolating $x^2$ and taking square roots (branch).")
        else:
            steps.append(f"Solve the inner exponential $2^x = {latex(val) if not getattr(val, 'is_Rational', False) else fmt(val)}$ by taking $\\log_2$ (branch).")
    steps.append(f"Collecting branches, the solutions are $x \\in \\{{{', '.join(fmt(v) for v in sols)}\\}}$ — each checks by substitution into $(f \\circ g)(x)$.")
    answer = f"$x \\in \\{{{', '.join(fmt(v) for v in sols)}\\}}$"
    return statement, hints, tuple(steps), answer


# --------------------------------------------------------------------------
# FUVEST gaps: tangent function + trig identities; polynomial division;
# binomial expansion (notable products).
# --------------------------------------------------------------------------

def _theta_latex(s: dict[str, Any]) -> str:
    b, phi = s["b_freq"], s["phi"]
    term = "x" if b == 1 else f"{fmt(b)}x"
    if phi > 0:
        term += f" + {fmt(phi)}\\pi"
    elif phi < 0:
        term += f" - {fmt(-phi)}\\pi"
    return term


def _build_trig_tangent_graph(s, meta):
    a, b, phi, d = s["a"], s["b_freq"], s["phi"], s["d"]
    period_coeff = Rational(1) / b
    asymptotes = sorted({
        (Rational(1, 2) + k - phi) / b
        for k in range(-4, 5)
        if 0 <= (Rational(1, 2) + k - phi) / b < period_coeff
    })
    from sympy import tan as _tan
    y_int_val = (a * _tan(phi * pi) + d).simplify()
    y_int_txt = f"{latex(y_int_val)}" if getattr(y_int_val, "is_finite", True) else "undefined ($x=0$ is an asymptote)"
    statement = (
        f"Let $f(x) = {fmt(a)}\\tan({fmt(b)}x + ({fmt(phi)})\\pi) + ({fmt(d)}) = {latex(s['expr'])}$. "
        f"State the period, the vertical asymptotes (in $[0, {fmt(period_coeff)}\\pi)$), the domain exclusions, "
        f"the range, and the $y$-intercept.{_constraint_note(meta['constraint'])}"
    )
    hints = (
        "Tangent has period $\\pi/B$ (not $2\\pi/B$) and blows up where its argument is an odd multiple of $\\pi/2$.",
        "Solve $Bx + \\phi\\pi = \\pi/2 + k\\pi$ for the asymptote locations; the range of $A\\tan + D$ ($A\\ne0$) is all reals.",
    )
    steps = (
        f"Period: $\\pi/B = {fmt(period_coeff)}\\pi$.",
        f"Asymptotes: $Bx + ({fmt(phi)})\\pi = \\pi/2 + k\\pi$ gives $x = \\left(\\frac{{1/2 + k - ({fmt(phi)})}}{{{fmt(b)}}}\\right)\\pi$; in $[0, {fmt(period_coeff)}\\pi)$: {', '.join('$' + fmt(c) + '\\pi$' for c in asymptotes) if asymptotes else 'none at the left edge (all lie at the listed offsets)'} — and periodically thereafter (domain excludes all of these).",
        f"Range: all real numbers ($A = {fmt(a)} \\ne 0$ stretches the tangent's full range). $y$-intercept: $f(0) = {y_int_txt}$.",
    )
    answer = (f"period ${fmt(period_coeff)}\\pi$; asymptotes at $x = {', '.join(fmt(c) + '\\pi' for c in asymptotes)}$ (mod period); "
              f"range $\\mathbb{{R}}$; $f(0) = {y_int_txt}$")
    return statement, hints, steps, answer


def _build_trig_identity(s, meta):
    theta = _theta_latex(s)
    a = s["a"]
    tid = s["identity_template"]
    if tid == "pythagorean":
        expr = f"{fmt(a)}\\sin^2({theta}) + {fmt(a)}\\cos^2({theta})"
        steps = (
            f"Factor the common coefficient: ${fmt(a)}(\\sin^2({theta}) + \\cos^2({theta}))$.",
            "Pythagorean identity: $\\sin^2\\theta + \\cos^2\\theta = 1$ for every $\\theta$.",
            f"So the expression equals ${fmt(a)}$.",
        )
        answer = f"${fmt(a)}$"
        id_name = "Pythagorean identity"
    elif tid == "quotient_tan":
        expr = f"\\frac{{\\sin({theta})}}{{\\cos({theta})}}"
        steps = (
            "By definition, $\\tan\\theta = \\dfrac{\\sin\\theta}{\\cos\\theta}$.",
            f"With $\\theta = {theta}$ the expression is $\\tan({theta})$ (valid where $\\cos({theta}) \\ne 0$).",
        )
        answer = f"$\\tan({theta})$"
        id_name = "definition of tangent"
    elif tid == "double_sin":
        expr = f"2\\sin({theta})\\cos({theta})"
        steps = (
            "Double-angle identity: $\\sin(2\\theta) = 2\\sin\\theta\\cos\\theta$.",
            f"So the expression is $\\sin(2({theta}))$.",
        )
        answer = f"$\\sin(2({theta}))$"
        id_name = "double-angle sine identity"
    elif tid == "cos_double":
        expr = f"\\cos^2({theta}) - \\sin^2({theta})"
        steps = (
            "Double-angle identity: $\\cos(2\\theta) = \\cos^2\\theta - \\sin^2\\theta$.",
            f"So the expression is $\\cos(2({theta}))$.",
        )
        answer = f"$\\cos(2({theta}))$"
        id_name = "double-angle cosine identity"
    else:  # quotient_sin
        expr = f"\\frac{{1 - \\cos^2({theta})}}{{\\sin({theta})}}"
        steps = (
            "Pythagorean identity rearranged: $1 - \\cos^2\\theta = \\sin^2\\theta$.",
            f"Divide by $\\sin({theta})$ (nonzero where defined): $\\sin^2({theta})/\\sin({theta}) = \\sin({theta})$.",
        )
        answer = f"$\\sin({theta})$"
        id_name = "Pythagorean identity"
    statement = (
        f"Simplify ${expr}$ using a trigonometric identity (state any domain restriction)."
        f"{_constraint_note(meta['constraint'])}"
    )
    hints = (
        f"Look for the pattern: squares summing to 1, a sine-over-cosine quotient, or a doubled angle ({id_name}).",
    )
    return statement, hints, steps, answer


def _build_poly_division(s, meta):
    from sympy import Poly

    a_pt = s["point"]
    coeffs = [Rational(c) for c in Poly(s["f"], X).all_coeffs()]
    # synthetic division by (x - a)
    quotient_coeffs = [coeffs[0]]
    cur = coeffs[0]
    rows = [[coeffs[0]]]
    for c in coeffs[1:-1]:
        cur = c + a_pt * cur
        quotient_coeffs.append(cur)
        rows.append([cur])
    remainder = coeffs[-1] + a_pt * cur
    deg = len(coeffs) - 1
    quotient_expr = sum(quotient_coeffs[i] * X ** (deg - 1 - i) for i in range(len(quotient_coeffs)))
    coeff_txt = ", ".join(fmt(c) for c in coeffs)
    tableau = "; ".join(
        ", ".join(fmt(v) for v in row) for row in rows)
    statement = (
        f"Divide $f(x) = {latex(s['f'])}$ by $(x - ({fmt(a_pt)}))$. Give the quotient "
        f"polynomial and the remainder (synthetic division is encouraged)."
        f"{_constraint_note(meta['constraint'])}"
    )
    hints = (
        "Synthetic division: bring down the leading coefficient, multiply by the root, add to the next coefficient, repeat; the last number is the remainder.",
        "Remainder theorem check: the remainder must equal $f$ evaluated at the divisor's root.",
    )
    steps = (
        f"Coefficients of $f$ (descending): {coeff_txt}. Synthetic division by $(x - ({fmt(a_pt)}))$ works through them (running sums: {tableau}).",
        f"Quotient coefficients: {', '.join(fmt(c) for c in quotient_coeffs)} — i.e. $Q(x) = {latex(quotient_expr.expand())}$.",
        f"Remainder: ${fmt(remainder)}$, which equals $f({fmt(a_pt)})$ as the Remainder Theorem requires.",
    )
    answer = f"$Q(x) = {latex(quotient_expr.expand())}$, remainder ${fmt(remainder)}$"
    return statement, hints, steps, answer


def _build_exp_expansion(s, meta):
    from math import comb as _comb

    b = s["binomial"]
    u, v = Rational(b["u"]), Rational(b["v"])
    var1, var2, n = b["var1"], b["var2"], int(b["n"])
    base_txt = f"({fmt(u)}{var1} + ({fmt(v)}){var2})" if v >= 0 else f"({fmt(u)}{var1} - ({fmt(-v)}){var2})"
    steps = []
    for k in range(n + 1):
        coeff = _comb(n, k) * u ** (n - k) * v ** k
        steps.append(
            f"Term $k = {k}$: $\\binom{{{n}}}{{{k}}} = {_comb(n, k)}$, times "
            f"$({fmt(u)}{var1})^{{{n - k}}}$ and $({fmt(v)}{var2})^{{{k}}}$ gives ${fmt(coeff)}{var1}^{{{n - k}}}{var2}^{{{k}}}$."
        )
    statement = (
        f"Expand ${base_txt}^{{{n}}}$ completely (binomial theorem / notable product)."
        f"{_constraint_note(meta['constraint'])}"
    )
    hints = (
        "Binomial theorem: $(a+b)^n = \\sum_k \\binom{n}{k} a^{n-k} b^k$ — walk $k$ from $0$ to $n$.",
        "Watch signs when the second term is negative: odd powers of $b$ flip sign.",
    )
    answer = f"${s['expanded_latex']}$"
    return statement, hints, tuple(steps), answer


# --------------------------------------------------------------------------
# FUVEST gaps: analytic geometry (lines, circles, distances, intersections,
# linear systems up to 3x3).  Scenes are built from the answer backwards.
# --------------------------------------------------------------------------

def _coord_pool(constraint: str) -> list[Rational]:
    if constraint == "small_coordinates":
        return [Rational(i) for i in range(-3, 4)]
    if constraint == "large_coordinates":
        return [Rational(i) for i in range(-20, 21)]
    if constraint == "integer_coordinates":
        return [Rational(i) for i in range(-6, 7)]
    return [Rational(i, 2) for i in range(-12, 13)]


def _rand_point(rng: random.Random, pool: list[Rational]) -> list[Rational]:
    return [rng.choice(pool), rng.choice(pool)]


def _analytic_coords_satisfy(values: list[Rational], constraint: str) -> bool:
    if constraint == "none":
        return True
    if constraint == "integer_coordinates":
        return all(v.q == 1 for v in values)
    if constraint == "large_coordinates":
        return max((abs(v) for v in values), default=Rational(0)) >= 10
    if constraint == "small_coordinates":
        return all(abs(v) <= 3 for v in values)
    return False


def _line_coeffs_through(p1, p2):
    """(A, B, C) with Ax + By + C = 0 through two points."""
    a_c = p2[1] - p1[1]
    b_c = p1[0] - p2[0]
    c_c = -(a_c * p1[0] + b_c * p1[1])
    return [a_c, b_c, c_c]


def _sample_analytic(rng: random.Random, difficulty: int, constraint: str,
                     lens: str | None = None) -> dict[str, Any]:
    pool = _coord_pool(constraint)
    for _ in range(1500):
        sampled: dict[str, Any] = {
            "subtype": None, "p1": None, "p2": None, "point": None,
            "center": None, "radius": None, "point_on": None,
            "lines": None, "matrix": None, "rhs": None,
            "classification": None, "solution": None,
            "expected_points": None, "dist_sq": None,
            "dist_coeff": None, "dist_core": None, "slope": None,
            "intercept": None,
        }
        coords: list[Rational] = []
        if lens == "line_equation":
            p1 = _rand_point(rng, pool)
            p2 = _rand_point(rng, pool)
            if p1 == p2:
                continue
            sampled.update({"p1": p1, "p2": p2})
            if p2[0] != p1[0]:
                slope = (p2[1] - p1[1]) / (p2[0] - p1[0])
                sampled["slope"] = slope
                sampled["intercept"] = p1[1] - slope * p1[0]
            coords = [*p1, *p2]
        elif lens == "circle_equation":
            center = _rand_point(rng, pool)
            if constraint == "small_coordinates":
                radius = rng.choice([Rational(v) for v in ["1", "2", "3"]])
            elif constraint == "large_coordinates":
                radius = rng.choice([Rational(v) for v in ["10", "12", "15", "20"]])
            elif constraint == "integer_coordinates":
                radius = Rational(rng.randint(2, 8))
            else:
                radius = rng.choice([Rational(v) for v in ["2", "5/2", "3", "4", "5", "6"]])
            offsets = [(radius, Rational(0)), (-radius, Rational(0)),
                       (Rational(0), radius), (Rational(0), -radius)]
            if radius == 5:
                offsets += [(Rational(3), Rational(4)), (Rational(4), Rational(3)),
                            (Rational(-3), Rational(4)), (Rational(4), Rational(-3))]
            off = rng.choice(offsets)
            point_on = [center[0] + off[0], center[1] + off[1]]
            sampled.update({"center": center, "radius": radius, "point_on": point_on})
            coords = [*center, *point_on, radius]
        elif lens == "distance":
            subtype = rng.choice(["point_point", "point_line"])
            sampled["subtype"] = subtype
            if subtype == "point_point":
                diffs = [(3, 4), (6, 8), (5, 12), (8, 15), (1, 1), (2, 3), (1, 0), (2, 1)]
                dx, dy = rng.choice(diffs)
                scale = rng.choice([1, 1, 2]) if constraint != "small_coordinates" else 1
                p1 = _rand_point(rng, pool)
                p2 = [p1[0] + dx * scale, p1[1] + dy * scale]
                dist_sq = Rational((dx * scale) ** 2 + (dy * scale) ** 2)
                coeff_out, _s, core = _extract_radical(Rational(1), 2, int(dist_sq))
                sampled.update({"p1": p1, "p2": p2, "dist_sq": dist_sq,
                                "dist_coeff": coeff_out, "dist_core": core})
                coords = [*p1, *p2]
            else:
                a_c = rng.choice([Rational(v) for v in ["-3", "-2", "-1", "1", "2", "3"]])
                b_c = rng.choice([Rational(v) for v in ["-3", "-2", "-1", "1", "2", "3"]])
                c_c = rng.choice([Rational(v) for v in ["-5", "-2", "0", "1", "3", "5"]])
                point = _rand_point(rng, pool)
                if a_c * point[0] + b_c * point[1] + c_c == 0:
                    continue
                sampled.update({"point": point, "lines": [[a_c, b_c, c_c]]})
                dist_sq = (a_c * point[0] + b_c * point[1] + c_c) ** 2 / (a_c ** 2 + b_c ** 2)
                # simplified radical form of sqrt(dist_sq): N/sqrt(D) -> coeff*sqrt(core)
                numerator = abs(a_c * point[0] + b_c * point[1] + c_c)
                denom_sq = a_c ** 2 + b_c ** 2
                coeff_out, s_val, core = _extract_radical(Rational(1), 2, int(denom_sq))
                # distance = numerator / (s_val*sqrt(core)) = (numerator/(s_val*core))*sqrt(core)... 
                # use: N/sqrt(D) with D = s^2*core  =>  (N/(s*core)) * sqrt(core) * (core/core) -> (N*s/(s^2*core))? 
                # direct: N/sqrt(D) = N*sqrt(D)/D = (N*s/D)*sqrt(core)
                sampled.update({"dist_sq": dist_sq,
                                "dist_coeff": numerator * s_val / denom_sq,
                                "dist_core": core})
                coords = [*point, a_c, b_c, c_c]
        elif lens == "intersection":
            subtype = rng.choice(["line_line", "line_line", "line_circle"])
            sampled["subtype"] = subtype
            if subtype == "line_line":
                scenario = rng.choice(["unique", "unique", "unique", "parallel", "coincident"])
                pt = _rand_point(rng, pool)
                m1 = rng.choice([Rational(v) for v in ["-2", "-1", "-1/2", "0", "1/2", "1", "2", "3"]])
                b1 = pt[1] - m1 * pt[0]
                line1 = [m1, Rational(-1), b1]
                if scenario == "unique":
                    m2 = m1 + rng.choice([Rational(1), Rational(-1), Rational(2)])
                    b2 = pt[1] - m2 * pt[0]
                    line2 = [m2, Rational(-1), b2]
                    sampled.update({"classification": "unique", "expected_points": [pt]})
                elif scenario == "parallel":
                    line2 = [m1, Rational(-1), b1 + rng.choice([Rational(1), Rational(-1), Rational(2)])]
                    sampled.update({"classification": "parallel", "expected_points": []})
                else:
                    fac = rng.choice([Rational(2), Rational(-1)])
                    line2 = [fac * line1[0], fac * line1[1], fac * line1[2]]
                    sampled.update({"classification": "coincident", "expected_points": []})
                sampled["lines"] = [line1, line2]
                sampled["point"] = pt
                coords = [*pt, m1, b1]
            else:
                center = _rand_point(rng, pool)
                radius = rng.choice([Rational(5), Rational(5), Rational(4), Rational(3)])
                offsets = [(radius, Rational(0)), (-radius, Rational(0)),
                           (Rational(0), radius), (Rational(0), -radius)]
                if radius == 5:
                    offsets += [(Rational(3), Rational(4)), (Rational(-3), Rational(4)),
                                (Rational(4), Rational(3))]
                chosen = rng.sample(offsets, 2)
                pts = [[center[0] + o[0], center[1] + o[1]] for o in chosen]
                sampled.update({"center": center, "radius": radius,
                                "lines": [_line_coeffs_through(pts[0], pts[1])],
                                "expected_points": pts, "classification": "two_points"})
                coords = [*center, radius, *[v for p in pts for v in p]]
        elif lens == "linear_system":
            dim = 2 if difficulty == 1 else rng.choice([2, 3])
            scenario = "unique"
            if dim == 2 and difficulty >= 2:
                scenario = rng.choice(["unique", "unique", "unique", "no_solution", "infinite"])
            sol_pool = [Rational(v) for v in ["-3", "-2", "-1", "0", "1", "2", "3", "1/2"]]
            solution = [rng.choice(sol_pool) for _ in range(dim)]
            if scenario == "unique":
                if dim == 2:
                    while True:
                        matrix = [[Rational(rng.randint(-3, 4)) for _ in range(2)]
                                  for _r in range(2)]
                        if matrix[0][0] * matrix[1][1] - matrix[0][1] * matrix[1][0] != 0:
                            break
                else:
                    matrix = [[Rational(0)] * 3 for _ in range(3)]
                    for i in range(3):
                        matrix[i][i] = Rational(rng.choice([-3, -2, -1, 1, 2, 3]))
                        for j in range(i + 1, 3):
                            matrix[i][j] = Rational(rng.randint(-2, 3))
                    rng.shuffle(matrix)
                rhs = [sum(matrix[i][j] * solution[j] for j in range(dim)) for i in range(dim)]
                sampled.update({"classification": "unique", "solution": solution})
            else:
                # dim == 2 singular, built from one true solution
                row1 = [Rational(rng.randint(-3, 4)), Rational(rng.randint(-3, 4))]
                while row1 == [Rational(0), Rational(0)]:
                    row1 = [Rational(rng.randint(-3, 4)), Rational(rng.randint(-3, 4))]
                mult = rng.choice([Rational(2), Rational(-1), Rational(3)])
                rhs1 = sum(row1[j] * solution[j] for j in range(2))
                delta = Rational(0) if scenario == "infinite" else \
                    rng.choice([Rational(1), Rational(-2), Rational(3)])
                matrix = [row1, [mult * v for v in row1]]
                rhs = [rhs1, mult * rhs1 + delta]
                order = [0, 1]
                rng.shuffle(order)
                matrix = [matrix[i] for i in order]
                rhs = [rhs[i] for i in order]
                sampled.update({"classification": scenario, "solution": solution})
            sampled.update({"matrix": matrix, "rhs": rhs, "subtype": f"{dim}x{dim}"})
            coords = [*solution, *[v for row in matrix for v in row], *rhs]
        if not _analytic_coords_satisfy(coords, constraint):
            continue
        return sampled
    raise GenerationError(f"could not sample analytic scene for constraint {constraint!r}")


def _analytic_parameters(s: dict[str, Any]) -> dict[str, Any]:
    def pt(p):
        return None if p is None else [rat_str(p[0]), rat_str(p[1])]
    def opt(v):
        return None if v is None else rat_str(v)
    return {
        "subtype": s["subtype"], "p1": pt(s["p1"]), "p2": pt(s["p2"]),
        "point": pt(s["point"]), "center": pt(s["center"]),
        "radius": opt(s["radius"]), "point_on": pt(s["point_on"]),
        "lines": (None if s["lines"] is None else [[rat_str(v) for v in ln] for ln in s["lines"]]),
        "matrix": (None if s["matrix"] is None else [[rat_str(v) for v in row] for row in s["matrix"]]),
        "rhs": (None if s["rhs"] is None else [rat_str(v) for v in s["rhs"]]),
        "classification": s["classification"],
        "solution": (None if s["solution"] is None else [rat_str(v) for v in s["solution"]]),
        "expected_points": (None if s["expected_points"] is None
                            else [[rat_str(p[0]), rat_str(p[1])] for p in s["expected_points"]]),
        "dist_sq": opt(s["dist_sq"]), "dist_coeff": opt(s["dist_coeff"]),
        "dist_core": (None if s["dist_core"] is None else int(s["dist_core"])),
        "slope": opt(s["slope"]), "intercept": opt(s["intercept"]),
    }


def _pt_latex(p) -> str:
    return f"({fmt(p[0])},\\ {fmt(p[1])})"


def _line_eq_latex(coeffs) -> str:
    a_c, b_c, c_c = coeffs
    terms = []
    if a_c != 0:
        terms.append(f"{fmt(a_c)}x" if a_c != 1 else "x")
    if b_c != 0:
        btxt = "y" if b_c == 1 else ("-y" if b_c == -1 else f"{fmt(b_c)}y")
        terms.append(btxt)
    lhs = " + ".join(terms).replace("+ -", "- ")
    return f"{lhs} + ({fmt(c_c)}) = 0" if c_c != 0 else f"{lhs} = 0"


def _build_an_line_equation(s, meta):
    p1, p2 = s["p1"], s["p2"]
    if s["slope"] is None:
        statement = (
            f"Find the equation of the line through $A = {_pt_latex(p1)}$ and $B = {_pt_latex(p2)}$ "
            f"(general form $Ax + By + C = 0$ and stating its type)."
            f"{_constraint_note(meta['constraint'])}"
        )
        steps = (
            f"The points share the same $x$-coordinate ${fmt(p1[0])}$: the line is vertical.",
            f"Equation: $x = {fmt(p1[0])}$, i.e. $x - ({fmt(p1[0])}) = 0$ in general form.",
        )
        answer = f"$x = {fmt(p1[0])}$ (vertical line)"
    else:
        slope = s["slope"]
        statement = (
            f"Find the equation of the line through $A = {_pt_latex(p1)}$ and $B = {_pt_latex(p2)}$ "
            f"in slope-intercept form $y = mx + b$ (and general form)."
            f"{_constraint_note(meta['constraint'])}"
        )
        gen = _line_coeffs_through(p1, p2)
        steps = (
            f"Slope: $m = \\frac{{{fmt(p2[1])} - ({fmt(p1[1])})}}{{{fmt(p2[0])} - ({fmt(p1[0])})}} = {fmt(slope)}$.",
            f"Intercept from $A$: $b = {fmt(p1[1])} - ({fmt(slope)})({fmt(p1[0])}) = {fmt(s['intercept'])}$.",
            f"Slope-intercept: $y = {fmt(slope)}x + ({fmt(s['intercept'])})$; general form: ${_line_eq_latex(gen)}$.",
        )
        answer = f"$y = {fmt(slope)}x + ({fmt(s['intercept'])})$"
    hints = (
        "Slope is rise over run between the two points; vertical lines (same $x$) have no finite slope.",
    )
    return statement, hints, steps, answer


def _build_an_circle_equation(s, meta):
    center, radius, point_on = s["center"], s["radius"], s["point_on"]
    dx, dy = point_on[0] - center[0], point_on[1] - center[1]
    statement = (
        f"A circle has center $C = {_pt_latex(center)}$ and passes through the point "
        f"$P = {_pt_latex(point_on)}$. Find its radius and its equation in standard form "
        f"$(x-h)^2 + (y-k)^2 = r^2$ and in general form."
        f"{_constraint_note(meta['constraint'])}"
    )
    hints = (
        "The radius is the distance from center to the point on the circle — Pythagoras on the coordinate differences.",
    )
    from sympy import expand as _expnd
    y_sym = symbols("y")
    general_expr = _expnd((X - center[0]) ** 2 + (y_sym - center[1]) ** 2 - radius ** 2)
    steps = (
        f"Differences from center to $P$: $({fmt(dx)}, {fmt(dy)})$; radius $r = \\sqrt{{{fmt(dx)}^2 + {fmt(dy)}^2}} = {fmt(radius)}$.",
        f"Standard form: $(x - ({fmt(center[0])}))^2 + (y - ({fmt(center[1])}))^2 = {fmt(radius)}^2$.",
        f"General form (expanded): ${latex(general_expr)} = 0$.",
    )
    answer = f"$r = {fmt(radius)}$; $(x - ({fmt(center[0])}))^2 + (y - ({fmt(center[1])}))^2 = {fmt(radius ** 2)}$"
    return statement, hints, steps, answer


def _build_an_distance(s, meta):
    if s["subtype"] == "point_point":
        p1, p2 = s["p1"], s["p2"]
        dx, dy = p2[0] - p1[0], p2[1] - p1[1]
        statement = (
            f"Find the distance between $A = {_pt_latex(p1)}$ and $B = {_pt_latex(p2)}$ "
            f"(exact simplified radical form)."
            f"{_constraint_note(meta['constraint'])}"
        )
        steps = (
            f"Coordinate differences: $\\Delta x = {fmt(dx)}$, $\\Delta y = {fmt(dy)}$.",
            f"By Pythagoras: $d = \\sqrt{{{fmt(dx)}^2 + {fmt(dy)}^2}} = \\sqrt{{{fmt(s['dist_sq'])}}}$"
            + (f", and ${fmt(s['dist_sq'])}$ hides the perfect square factor — extracting gives $d = {_radical_abs_latex(s['dist_coeff'], 2, s['dist_core'])}$." if s["dist_core"] != s["dist_sq"] else " — already in lowest terms."),
        )
        answer = f"$d = {_radical_abs_latex(s['dist_coeff'], 2, s['dist_core'])}$"
    else:
        a_c, b_c, c_c = s["lines"][0]
        point = s["point"]
        statement = (
            f"Find the distance from $P = {_pt_latex(point)}$ to the line "
            f"${_line_eq_latex([a_c, b_c, c_c])}$ (exact simplified radical form)."
            f"{_constraint_note(meta['constraint'])}"
        )
        numerator = abs(a_c * point[0] + b_c * point[1] + c_c)
        steps = (
            f"Point-line formula: $d = \\frac{{|{fmt(a_c)}({fmt(point[0])}) + {fmt(b_c)}({fmt(point[1])}) + ({fmt(c_c)})|}}{{\\sqrt{{{fmt(a_c)}^2 + {fmt(b_c)}^2}}}} = \\frac{{{fmt(numerator)}}}{{\\sqrt{{{fmt(a_c ** 2 + b_c ** 2)}}}}}$.",
            f"Rationalizing the denominator gives $d = {_radical_abs_latex(s['dist_coeff'], 2, s['dist_core'])}$.",
        )
        answer = f"$d = {_radical_abs_latex(s['dist_coeff'], 2, s['dist_core'])}$"
    hints = (
        "Point-to-point: horizontal/vertical legs then Pythagoras. Point-to-line: $|Ax_0+By_0+C|/\\sqrt{A^2+B^2}$.",
    )
    return statement, hints, steps, answer


def _build_an_intersection(s, meta):
    if s["subtype"] == "line_line":
        line1, line2 = s["lines"]
        cls = s["classification"]
        statement = (
            f"Find the intersection of the lines ${_line_eq_latex(line1)}$ and "
            f"${_line_eq_latex(line2)}$ (give the point, or classify: parallel distinct / coincident)."
            f"{_constraint_note(meta['constraint'])}"
        )
        det = line1[0] * line2[1] - line2[0] * line1[1]
        if cls == "unique":
            pt = s["expected_points"][0]
            steps = (
                f"Determinant of the coefficient matrix: $D = ({fmt(line1[0])})({fmt(line2[1])}) - ({fmt(line2[0])})({fmt(line1[1])}) = {fmt(det)} \\ne 0$ — exactly one intersection.",
                f"Solving the 2×2 system (e.g. by elimination): $x = {fmt(pt[0])}$, $y = {fmt(pt[1])}$ (verify by substitution into both lines).",
            )
            answer = f"point {_pt_latex(pt)}"
        elif cls == "parallel":
            steps = (
                f"Determinant $D = {fmt(det)} = 0$: the lines are parallel (same direction).",
                "Their constant terms are not in the same ratio, so they never meet: parallel distinct, no intersection.",
            )
            answer = "no intersection (parallel distinct lines)"
        else:
            steps = (
                f"Determinant $D = {fmt(det)} = 0$ and the coefficients are proportional (second line is a scalar multiple of the first).",
                "Every point of one line lies on the other: coincident lines, infinitely many common points.",
            )
            answer = "coincident lines (infinitely many common points)"
        hints = ("Solve the two equations together; a zero determinant forces the parallel/coincident case analysis.",)
        return statement, hints, steps, answer
    # line_circle
    center, radius = s["center"], s["radius"]
    line = s["lines"][0]
    pts_txt = "; ".join(_pt_latex(p) for p in s["expected_points"])
    statement = (
        f"Find the intersection points of the line ${_line_eq_latex(line)}$ with the circle "
        f"$(x - ({fmt(center[0])}))^2 + (y - ({fmt(center[1])}))^2 = {fmt(radius ** 2)}$."
        f"{_constraint_note(meta['constraint'])}"
    )
    hints = (
        "A line meets a circle in at most two points. Substitute the line into the circle (or verify candidate points against both equations).",
    )
    steps = tuple(
        [f"Check the two candidate points against the circle (distance {fmt(radius)} from $C = {_pt_latex(center)}$) and against the line:"]
        + [f"$P = {_pt_latex(p)}$: on the line (substitution gives $0$) and on the circle (distance squared from $C$ is ${fmt(radius**2)}$)." for p in s["expected_points"]]
        + ["A line and a circle have at most two common points, so these are all of them."]
    )
    answer = f"{pts_txt}"
    return statement, hints, steps, answer


def _build_an_linear_system(s, meta):
    from sympy import Matrix as _Matrix

    matrix, rhs = s["matrix"], s["rhs"]
    dim = len(rhs)
    aug = _Matrix([[*row, rhs[i]] for i, row in enumerate(matrix)])
    rref, pivots = aug.rref()
    eqs_txt = "; ".join(
        " + ".join(f"({fmt(matrix[i][j])}){'xyz'[j]}" for j in range(dim)) + f" = {fmt(rhs[i])}"
        for i in range(dim))
    statement = (
        f"Solve (and discuss) the linear system: {eqs_txt}."
        f"{_constraint_note(meta['constraint'])}"
    )
    hints = (
        "Gaussian elimination to row-reduced echelon form settles solution and classification in one pass: compare ranks of the coefficient and augmented matrices.",
    )
    steps = [
        f"Augmented matrix: ${latex(aug)}$.",
        f"Row-reduced echelon form: ${latex(rref)}$ (pivots in columns {list(pivots)}).",
    ]
    cls = s["classification"]
    if cls == "unique":
        sol = s["solution"]
        steps.append(f"Full pivot in every variable column: unique solution $({', '.join(fmt(v) for v in sol)})$ — check by substitution.")
        answer = f"$({', '.join(fmt(v) for v in sol)})$ (unique solution)"
    elif cls == "no_solution":
        steps.append("A row $[0 \\ \\cdots \\ 0 \\ | \\ \\text{nonzero}]$ appears: rank of augmented matrix exceeds rank of coefficients — inconsistent, no solution.")
        answer = "no solution (inconsistent system)"
    else:
        steps.append("A zero row appears in the RREF with no contradiction: dependent equations — infinitely many solutions (one free parameter); e.g. the stored particular solution plus the nullspace direction spans them all.")
        answer = "infinitely many solutions (dependent system)"
    return statement, hints, tuple(steps), answer


# --------------------------------------------------------------------------
# FUVEST gaps: plane geometry (triangle metrics, similarity, circle metrics,
# transformations, tiling angle sums).
# --------------------------------------------------------------------------

def _plane_satisfies(s: dict[str, Any], constraint: str) -> bool:
    if constraint == "none":
        return True
    if constraint == "right_triangle":
        if s["op"] == "triangle_metrics":
            return s["subtype"] == "right" or (
                s["subtype"] == "law_sines" and 90 in (s["angle_a"], s["angle_b"]))
        if s["op"] == "similarity":
            sides = sorted(Rational(v) for v in s["sides"])
            return sides[0] ** 2 + sides[1] ** 2 == sides[2] ** 2
        if s["op"] == "circle_metrics":
            return int(s["central_angle"]) == 90
        if s["op"] == "transformation":
            return s["base_is_right"]
        if s["op"] == "tiling":
            return 4 in s["polygons"]
    if constraint == "integer_dimensions":
        if s["op"] == "tiling":
            return all(Rational((n - 2) * 180, n).q == 1 for n in s["polygons"])
        dims = list(s.get("sides") or [])
        if s["op"] == "circle_metrics":
            dims = [s["radius"]]
        if s["op"] == "transformation":
            dims = [v for p in s["points"] for v in p]
            if s["transform_kind"] == "dilation":
                dims.append(s["dilation_k"])
        if s["op"] == "similarity":
            dims = list(s["sides"]) + [s["scale_k"]]
        return all(Rational(v).q == 1 for v in dims)
    if constraint == "fractional_dimensions":
        if s["op"] == "tiling":
            return any(Rational((n - 2) * 180, n).q != 1 for n in s["polygons"])
        dims = list(s.get("sides") or [])
        if s["op"] == "circle_metrics":
            dims = [s["radius"]]
        if s["op"] == "transformation":
            dims = [v for p in s["points"] for v in p]
            if s["transform_kind"] == "dilation":
                dims.append(s["dilation_k"])
        if s["op"] == "similarity":
            dims = list(s["sides"]) + [s["scale_k"]]
        return any(Rational(v).q != 1 for v in dims)
    return False


def _sample_plane(rng: random.Random, difficulty: int, constraint: str,
                  lens: str | None = None) -> dict[str, Any]:
    int_pool = [Rational(v) for v in ["2", "3", "4", "5", "6", "8", "9", "10", "12"]]
    half_pool = int_pool + [Rational(v) for v in ["3/2", "5/2", "7/2", "9/2"]]
    for _ in range(1500):
        sampled: dict[str, Any] = {
            "op": lens, "subtype": None, "ask": None, "sides": [],
            "included_angle": None, "angle_a": None, "angle_b": None,
            "scale_k": None, "given_index": None, "given_value": None,
            "radius": None, "central_angle": None, "inscribed_angle": None,
            "points": [], "transformed_points": [], "transform_kind": None,
            "dx": None, "dy": None, "dilation_k": None, "base_is_right": False,
            "polygons": [], "interior_sum": None, "tiles": None,
            "hyp_coeff": None, "hyp_core": None, "result_value": None,
            "result_expr": None, "coeff_pi": None,
        }
        if lens == "triangle_metrics":
            subtype = rng.choice(["right", "law_cosines", "law_sines", "equilateral"])
            sampled["subtype"] = subtype
            if subtype == "right":
                legs = rng.choice([(3, 4), (6, 8), (5, 12), (8, 15), (5, 5), (2, 3), (4, 7)])
                scale_f = rng.choice([Rational(1), Rational(1), Rational(2), Rational(1, 2)])
                a_leg, b_leg = Rational(legs[0]) * scale_f, Rational(legs[1]) * scale_f
                sampled["sides"] = [a_leg, b_leg]
                sampled["ask"] = rng.choice(["hypotenuse", "area", "perimeter"])
                hyp_sq = a_leg ** 2 + b_leg ** 2
                from sympy import Integer as _Int
                coeff_out, _s, core = _extract_radical(Rational(1), 2, int(hyp_sq.p) * 1000 // int(hyp_sq.q)
                                                       if hyp_sq.q != 1 else int(hyp_sq)) \
                    if hyp_sq.q == 1 else (None, None, None)
                if hyp_sq.q == 1:
                    sampled["hyp_coeff"], sampled["hyp_core"] = coeff_out, core
                    sampled["result_value"] = a_leg * b_leg / 2
                else:
                    # fractional legs: keep hyp via sqrt expression string
                    from sympy import sqrt as _sqrt
                    sampled["hyp_coeff"], sampled["hyp_core"] = Rational(1), int(hyp_sq * 100) // 100 if False else None
                    sampled["result_expr"] = str(_sqrt(hyp_sq).simplify())
                    sampled["result_value"] = a_leg * b_leg / 2
                sampled["hyp_sq"] = hyp_sq
            elif subtype == "law_cosines":
                a_side = rng.choice(int_pool)
                b_side = rng.choice(int_pool)
                included = rng.choice([60, 120])
                sampled.update({"sides": [a_side, b_side], "included_angle": included,
                                "ask": "side_c"})
                c_sq = a_side ** 2 + b_side ** 2 - a_side * b_side * (
                    Rational(1) if included == 60 else Rational(-1))
                # cos60=1/2 -> c^2 = a^2+b^2-ab ; cos120=-1/2 -> a^2+b^2+ab
                c_sq = a_side ** 2 + b_side ** 2 - a_side * b_side if included == 60 \
                    else a_side ** 2 + b_side ** 2 + a_side * b_side
                coeff_out, _s, core = _extract_radical(Rational(1), 2, int(c_sq))
                sampled.update({"hyp_coeff": coeff_out, "hyp_core": core, "hyp_sq": c_sq})
            elif subtype == "law_sines":
                ang_a, ang_b = rng.sample([30, 45, 60, 90], 2)
                a_side = rng.choice(half_pool)
                sampled.update({"sides": [a_side], "angle_a": ang_a, "angle_b": ang_b,
                                "ask": "side_b"})
                from sympy import sin as _sin, pi as _pi
                sampled["result_expr"] = str(
                    (a_side * _sin(Rational(ang_b, 180) * _pi) / _sin(Rational(ang_a, 180) * _pi)).simplify())
            else:  # equilateral
                side = rng.choice(half_pool)
                sampled.update({"sides": [side], "ask": rng.choice(["height", "area"])})
        elif lens == "similarity":
            if constraint == "right_triangle":
                base_sides = [Rational(3), Rational(4), Rational(5)]
                base_sides = [v * rng.choice([Rational(1), Rational(2)]) for v in base_sides]
            else:
                base_sides = [Rational(v) for v in rng.choice([(4, 5, 6), (5, 6, 7), (6, 8, 10)])]
                if rng.random() < 0.3:
                    base_sides = [v * Rational(1, 2) for v in base_sides]
            scale_k = rng.choice([Rational(2), Rational(3), Rational(1, 2),
                                  Rational(3, 2), Rational(2, 3)])
            ask = rng.choice(["side_up", "side_down", "area_ratio", "area_value"])
            idx = rng.randrange(3)
            sampled.update({"sides": base_sides, "scale_k": scale_k, "ask": ask,
                            "given_index": idx})
            if ask == "side_up":
                sampled["given_value"] = base_sides[idx]
            elif ask == "side_down":
                sampled["given_value"] = base_sides[idx] * scale_k
            elif ask == "area_value":
                sampled["given_value"] = Rational(rng.choice([6, 8, 12, 18, 20, 24]))
        elif lens == "circle_metrics":
            subtype = rng.choice(["arc", "sector", "chord", "inscribed"])
            radius = rng.choice(half_pool)
            if constraint == "right_triangle":
                central = 90
            else:
                central = rng.choice([30, 45, 60, 90, 120, 180])
            sampled.update({"subtype": subtype, "radius": radius, "central_angle": central})
            if subtype == "inscribed":
                sampled["inscribed_angle"] = central // 2
                sampled["ask"] = rng.choice(["inscribed", "central"])
            if subtype == "arc":
                sampled["coeff_pi"] = radius * central / 180
            elif subtype == "sector":
                sampled["coeff_pi"] = Rational(central, 360) * radius ** 2
            elif subtype == "chord":
                from sympy import sin as _sin2, pi as _pi2
                sampled["result_expr"] = str(
                    (2 * radius * _sin2(Rational(central, 360) * _pi2)).simplify())
        elif lens == "transformation":
            if constraint == "right_triangle":
                a_leg = rng.choice(int_pool)
                b_leg = rng.choice(int_pool)
                points = [[Rational(0), Rational(0)], [a_leg, Rational(0)],
                          [Rational(0), b_leg]]
                sampled["base_is_right"] = True
            else:
                x2 = rng.choice(int_pool)
                x3 = rng.choice([Rational(v) for v in ["1", "2", "3", "4"]])
                y3 = rng.choice(int_pool)
                points = [[Rational(0), Rational(0)], [x2, Rational(0)], [x3, y3]]
                sides_sq = sorted([
                    x2 ** 2,
                    x3 ** 2 + y3 ** 2,
                    (x2 - x3) ** 2 + y3 ** 2,
                ])
                sampled["base_is_right"] = sides_sq[0] + sides_sq[1] == sides_sq[2]
            kind = rng.choice(["translation", "reflection_x", "reflection_y",
                               "rotation90", "rotation180", "dilation"])
            sampled.update({"points": points, "transform_kind": kind})
            if kind == "translation":
                dx = Rational(rng.randint(-3, 3))
                dy = Rational(rng.randint(-3, 3))
                if dx == 0 and dy == 0:
                    dy = Rational(1)
                sampled["dx"], sampled["dy"] = dx, dy
                transformed = [[x + dx, y + dy] for x, y in points]
            elif kind == "reflection_x":
                transformed = [[x, -y] for x, y in points]
            elif kind == "reflection_y":
                transformed = [[-x, y] for x, y in points]
            elif kind == "rotation90":
                transformed = [[-y, x] for x, y in points]
            elif kind == "rotation180":
                transformed = [[-x, -y] for x, y in points]
            else:
                k_dil = rng.choice([Rational(2), Rational(3), Rational(1, 2), Rational(3, 2)])
                sampled["dilation_k"] = k_dil
                transformed = [[k_dil * x, k_dil * y] for x, y in points]
            sampled["transformed_points"] = transformed
        elif lens == "tiling":
            valid_sets = [[3, 3, 3, 3, 6], [4, 4, 4, 4], [3, 12, 12],
                          [4, 8, 8], [6, 6, 6], [3, 3, 3, 4, 4]]
            if rng.random() < 0.5:
                polys = list(rng.choice(valid_sets))
            else:
                polys = [rng.randint(3, 9) for _ in range(rng.randint(3, 5))]
            angle_sum = sum(Rational((n - 2) * 180, n) for n in polys)
            sampled.update({"polygons": polys, "interior_sum": angle_sum,
                            "tiles": angle_sum == 360})
        if lens != "tiling" and not _plane_satisfies(sampled, constraint):
            continue
        if lens == "tiling" and not _plane_satisfies(sampled, constraint):
            continue
        return sampled
    raise GenerationError(f"could not sample plane geometry for constraint {constraint!r}")


def _plane_parameters(s: dict[str, Any]) -> dict[str, Any]:
    def rat_list(vals):
        return [rat_str(v) for v in vals]
    def pt(p):
        return [rat_str(p[0]), rat_str(p[1])]
    return {
        "op": s["op"], "subtype": s["subtype"], "ask": s["ask"],
        "sides": rat_list(s["sides"]),
        "included_angle": s["included_angle"], "angle_a": s["angle_a"],
        "angle_b": s["angle_b"], "scale_k": (None if s["scale_k"] is None else rat_str(s["scale_k"])),
        "given_index": s["given_index"],
        "given_value": (None if s["given_value"] is None else rat_str(s["given_value"])),
        "radius": (None if s["radius"] is None else rat_str(s["radius"])),
        "central_angle": s["central_angle"], "inscribed_angle": s["inscribed_angle"],
        "points": [pt(p) for p in s["points"]],
        "transformed_points": [pt(p) for p in s["transformed_points"]],
        "transform_kind": s["transform_kind"],
        "dx": (None if s["dx"] is None else rat_str(s["dx"])),
        "dy": (None if s["dy"] is None else rat_str(s["dy"])),
        "dilation_k": (None if s["dilation_k"] is None else rat_str(s["dilation_k"])),
        "base_is_right": bool(s["base_is_right"]),
        "polygons": list(s["polygons"]),
        "interior_sum": (None if s["interior_sum"] is None else rat_str(s["interior_sum"])),
        "tiles": s["tiles"],
        "hyp_coeff": (None if s["hyp_coeff"] is None else rat_str(s["hyp_coeff"])),
        "hyp_core": s["hyp_core"],
        "result_value": (None if s["result_value"] is None else rat_str(s["result_value"])),
        "result_expr": s["result_expr"],
        "coeff_pi": (None if s["coeff_pi"] is None else rat_str(s["coeff_pi"])),
    }


def _build_plane_triangle(s, meta):
    subtype = s["subtype"]
    if subtype == "right":
        a_leg, b_leg = s["sides"]
        hyp_txt = _radical_abs_latex(s["hyp_coeff"], 2, s["hyp_core"]) \
            if s.get("hyp_core") is not None else latex(sympify(s["result_expr"])) if s.get("result_expr") else "?"
        from sympy import sqrt as _sqrt
        if s.get("hyp_core") is None:
            hyp_txt = latex(_sqrt(a_leg ** 2 + b_leg ** 2).simplify())
        asks = {
            "hypotenuse": (f"Find the hypotenuse (exact simplified form).",
                           f"$c = \\sqrt{{{fmt(a_leg)}^2 + {fmt(b_leg)}^2}} = {hyp_txt}$.",
                           f"$c = {hyp_txt}$"),
            "area": ("Find the area.",
                     f"$A = \\frac{{1}}{{2}} \\cdot {fmt(a_leg)} \\cdot {fmt(b_leg)} = {fmt(a_leg * b_leg / 2)}$.",
                     f"$A = {fmt(a_leg * b_leg / 2)}$"),
            "perimeter": ("Find the perimeter (exact form).",
                          f"$P = {fmt(a_leg)} + {fmt(b_leg)} + {hyp_txt}$.",
                          f"$P = {fmt(a_leg + b_leg)} + {hyp_txt}$"),
        }
        ask_line, step_line, answer = asks[s["ask"]]
        statement = (f"A right triangle has legs ${fmt(a_leg)}$ and ${fmt(b_leg)}$. {ask_line}"
                     f"{_constraint_note(meta['constraint'])}")
        hints = ("Pythagoras: $c^2 = a^2 + b^2$; area is half the product of the legs.",)
        return statement, hints, (step_line,), answer
    if subtype == "law_cosines":
        a_side, b_side = s["sides"]
        included = int(s["included_angle"])
        cos_sign = "-" if included == 60 else "+"
        statement = (
            f"A triangle has sides ${fmt(a_side)}$ and ${fmt(b_side)}$ with included angle "
            f"${included}^\\circ$. Find the third side (exact simplified form)."
            f"{_constraint_note(meta['constraint'])}"
        )
        steps = (
            f"Law of cosines: $c^2 = a^2 + b^2 - 2ab\\cos({included}^\\circ)$ with $\\cos(60^\\circ) = 1/2$, $\\cos(120^\\circ) = -1/2$.",
            f"$c^2 = {fmt(a_side)}^2 + {fmt(b_side)}^2 {'-' if included == 60 else '+'} {fmt(a_side * b_side)} = {fmt(a_side**2 + b_side**2 - a_side*b_side if included == 60 else a_side**2 + b_side**2 + a_side*b_side)}$, so $c = {_radical_abs_latex(s['hyp_coeff'], 2, s['hyp_core'])}$.",
        )
        hints = ("Use the law of cosines for a side opposite a known included angle.",)
        return statement, hints, steps, f"$c = {_radical_abs_latex(s['hyp_coeff'], 2, s['hyp_core'])}$"
    if subtype == "law_sines":
        a_side = s["sides"][0]
        statement = (
            f"In a triangle, side $a = {fmt(a_side)}$ is opposite angle $A = {s['angle_a']}^\\circ$ "
            f"and angle $B = {s['angle_b']}^\\circ$. Find side $b$ (exact form)."
            f"{_constraint_note(meta['constraint'])}"
        )
        steps = (
            f"Law of sines: $\\frac{{b}}{{\\sin({s['angle_b']}^\\circ)}} = \\frac{{{fmt(a_side)}}}{{\\sin({s['angle_a']}^\\circ)}}$.",
            f"So $b = {fmt(a_side)} \\cdot \\frac{{\\sin({s['angle_b']}^\\circ)}}{{\\sin({s['angle_a']}^\\circ)}} = {latex(sympify(s['result_expr']))}$.",
        )
        hints = ("Set up the proportion $a/\\sin A = b/\\sin B$ and solve for $b$; special-angle sines simplify the fraction.",)
        return statement, hints, steps, f"$b = {latex(sympify(s['result_expr']))}$"
    # equilateral
    side = s["sides"][0]
    if s["ask"] == "height":
        statement = (f"An equilateral triangle has side ${fmt(side)}$. Find its height (exact form)."
                     f"{_constraint_note(meta['constraint'])}")
        steps = (f"Height $= \\frac{{\\sqrt{{3}}}}{{2}} \\cdot {fmt(side)} = {_radical_abs_latex(side / 2, 2, 3)}$.",)
        answer = f"$h = {_radical_abs_latex(side / 2, 2, 3)}$"
    else:
        statement = (f"An equilateral triangle has side ${fmt(side)}$. Find its area (exact form)."
                     f"{_constraint_note(meta['constraint'])}")
        steps = (f"Area $= \\frac{{\\sqrt{{3}}}}{{4}} \\cdot {fmt(side)}^2 = {_radical_abs_latex(side ** 2 / 4, 2, 3)}$.",)
        answer = f"$A = {_radical_abs_latex(side ** 2 / 4, 2, 3)}$"
    hints = ("Height of an equilateral triangle is $\\frac{\\sqrt3}{2}s$; area is $\\frac{\\sqrt3}{4}s^2$.",)
    return statement, hints, steps, answer


def _build_plane_similarity(s, meta):
    sides = s["sides"]
    k = Rational(s["scale_k"])
    idx = int(s["given_index"])
    ask = s["ask"]
    sides_txt = ", ".join(fmt(v) for v in sides)
    if ask == "side_up":
        answer_val = sides[idx] * k
        statement = (f"Triangle $T_2$ is similar to $T_1$ with side ratio $k = {fmt(k)}$ (side of $T_2$ / corresponding side of $T_1$). "
                     f"$T_1$ has sides {sides_txt}. The side of $T_1$ corresponding to a side of $T_2$ is ${fmt(sides[idx])}$; find the $T_2$ side."
                     f"{_constraint_note(meta['constraint'])}")
        steps = (f"Corresponding sides scale by $k$: ${fmt(sides[idx])} \\cdot {fmt(k)} = {fmt(answer_val)}$.",)
        answer = f"${fmt(answer_val)}$"
    elif ask == "side_down":
        answer_val = sides[idx]
        statement = (f"Triangle $T_2$ is similar to $T_1$ with side ratio $k = {fmt(k)}$. "
                     f"$T_1$ has sides {sides_txt}. A side of $T_2$ measures ${fmt(s['given_value'])}$; find the corresponding side of $T_1$."
                     f"{_constraint_note(meta['constraint'])}")
        steps = (f"Divide by the scale: ${fmt(s['given_value'])} / {fmt(k)} = {fmt(answer_val)}$.",)
        answer = f"${fmt(answer_val)}$"
    elif ask == "area_ratio":
        statement = (f"Triangles are similar with side ratio $k = {fmt(k)}$ ($T_2$ over $T_1$). "
                     f"Sides of $T_1$: {sides_txt}. Find the area ratio $A_2/A_1$."
                     f"{_constraint_note(meta['constraint'])}")
        steps = (f"Areas scale with the square of the side ratio: $A_2/A_1 = k^2 = {fmt(k)}^2 = {fmt(k ** 2)}$.",)
        answer = f"$A_2/A_1 = {fmt(k ** 2)}$"
    else:
        answer_val = Rational(s["given_value"]) * k ** 2
        statement = (f"Triangles are similar with side ratio $k = {fmt(k)}$. If $A_1 = {fmt(s['given_value'])}$, find $A_2$."
                     f"{_constraint_note(meta['constraint'])}")
        steps = (f"$A_2 = k^2 A_1 = {fmt(k)}^2 \\cdot {fmt(s['given_value'])} = {fmt(answer_val)}$.",)
        answer = f"$A_2 = {fmt(answer_val)}$"
    hints = ("Similar figures: lengths ×k, areas ×k², volumes ×k³.",)
    return statement, hints, steps, answer


def _build_plane_circle(s, meta):
    r = Rational(s["radius"])
    central = int(s["central_angle"])
    subtype = s["subtype"]
    if subtype == "arc":
        statement = (f"A circle has radius ${fmt(r)}$. Find the arc length subtended by a central angle of ${central}^\\circ$ (exact form in $\\pi$)."
                     f"{_constraint_note(meta['constraint'])}")
        steps = (f"Arc $= 2\\pi r \\cdot \\frac{{{central}}}{{360}} = {fmt(s['coeff_pi'])}\\pi$.",)
        answer = f"${fmt(s['coeff_pi'])}\\pi$"
    elif subtype == "sector":
        statement = (f"A circle has radius ${fmt(r)}$. Find the sector area for a central angle of ${central}^\\circ$ (exact form in $\\pi$)."
                     f"{_constraint_note(meta['constraint'])}")
        steps = (f"Sector $= \\pi r^2 \\cdot \\frac{{{central}}}{{360}} = {fmt(s['coeff_pi'])}\\pi$.",)
        answer = f"${fmt(s['coeff_pi'])}\\pi$"
    elif subtype == "chord":
        statement = (f"A circle has radius ${fmt(r)}$. Find the chord length for a central angle of ${central}^\\circ$ (exact form)."
                     f"{_constraint_note(meta['constraint'])}")
        steps = (f"Chord $= 2r\\sin(\\theta/2) = 2({fmt(r)})\\sin({central/2}^\\circ)$ — special angle: $= {latex(sympify(s['result_expr']))}$.",)
        answer = f"${latex(sympify(s['result_expr']))}$"
    else:  # inscribed
        insc = int(s["inscribed_angle"])
        if s["ask"] == "inscribed":
            statement = (f"An inscribed angle subtends an arc with central angle ${central}^\\circ$. Find the inscribed angle."
                         f"{_constraint_note(meta['constraint'])}")
            steps = (f"Inscribed angle theorem: inscribed = half the central: ${insc}^\\circ$.",)
            answer = f"${insc}^\\circ$"
        else:
            statement = (f"An inscribed angle measures ${insc}^\\circ$. Find its intercepted central angle."
                         f"{_constraint_note(meta['constraint'])}")
            steps = (f"Central = twice the inscribed: ${central}^\\circ$.",)
            answer = f"${central}^\\circ$"
    hints = ("Arc/sector are the fractions $\\theta/360$ of the full circumference/area; chord uses $2r\\sin(\\theta/2)$; inscribed angles are half the central angle.",)
    return statement, hints, steps, answer


def _build_plane_transformation(s, meta):
    kind = s["transform_kind"]
    pts_txt = "; ".join(_pt_latex(p) for p in s["points"])
    new_txt = "; ".join(_pt_latex(p) for p in s["transformed_points"])
    if kind == "translation":
        desc = f"translation by $({fmt(s['dx'])}, {fmt(s['dy'])})$"
        steps = (f"Add $({fmt(s['dx'])}, {fmt(s['dy'])})$ to each coordinate: {new_txt}.", "Translations preserve shape, orientation and area (scale factor 1).")
        area_txt = "1 (congruent)"
    elif kind == "reflection_x":
        desc = "reflection across the $x$-axis"
        steps = (f"Negate each $y$-coordinate: {new_txt}.", "Reflections preserve area (scale factor 1) but flip orientation.")
        area_txt = "1 (congruent)"
    elif kind == "reflection_y":
        desc = "reflection across the $y$-axis"
        steps = (f"Negate each $x$-coordinate: {new_txt}.", "Reflections preserve area (scale factor 1) but flip orientation.")
        area_txt = "1 (congruent)"
    elif kind == "rotation90":
        desc = "rotation by $90^\\circ$ about the origin"
        steps = (f"Rotation $90^\\circ$: $(x, y) \\to (-y, x)$ applied point by point: {new_txt}.", "Rotations preserve area (scale factor 1).")
        area_txt = "1 (congruent)"
    elif kind == "rotation180":
        desc = "rotation by $180^\\circ$ about the origin"
        steps = (f"Rotation $180^\\circ$: $(x, y) \\to (-x, -y)$ applied point by point: {new_txt}.", "Rotations preserve area (scale factor 1).")
        area_txt = "1 (congruent)"
    else:
        k_dil = Rational(s["dilation_k"])
        desc = f"dilation about the origin with factor ${fmt(k_dil)}$"
        steps = (f"Multiply each coordinate by ${fmt(k_dil)}$: {new_txt}.", f"Lengths scale by ${fmt(k_dil)}$, areas by ${fmt(k_dil)}^2 = {fmt(k_dil ** 2)}$.")
        area_txt = f"${fmt(k_dil ** 2)}$"
    statement = (
        f"Triangle vertices are {pts_txt}. Apply the {desc}; give the new vertices and the area scale factor."
        f"{_constraint_note(meta['constraint'])}"
    )
    hints = ("Apply the coordinate rule to each vertex; isometries keep area, dilations square the factor.",)
    answer = f"vertices {new_txt}; area scale {area_txt}"
    return statement, hints, steps, answer


def _build_plane_tiling(s, meta):
    polys = s["polygons"]
    names = ", ".join(str(n) for n in polys)
    angles = [Rational((n - 2) * 180, n) for n in polys]
    angle_txt = " + ".join(fmt(a) + "^\\circ" for a in angles)
    statement = (
        f"Regular polygons with {len(polys)} sides each (side counts: {names}) are placed around one vertex. "
        f"Can they fit together around that vertex without gaps/overlaps? Justify with angle sums."
        f"{_constraint_note(meta['constraint'])}"
    )
    hints = (
        "Around a point angles must sum to $360^\\circ$. Interior angle of a regular $n$-gon is $(n-2)180^\\circ/n$.",
    )
    steps = (
        f"Interior angles: {angle_txt} = {fmt(s['interior_sum'])}^\\circ$.",
        ("The sum is exactly $360^\\circ$ — they fit around the vertex (a valid tiling vertex configuration)."
         if s["tiles"] else "The sum is not $360^\\circ$ — they cannot meet around one vertex without a gap or overlap."),
    )
    answer = ("yes, the angles sum to $360^\\circ$" if s["tiles"]
              else f"no, the angles sum to ${fmt(s['interior_sum'])}^\\circ \\ne 360^\\circ$")
    return statement, hints, steps, answer


# --------------------------------------------------------------------------
# FUVEST gaps: solid geometry (volumes, surface areas, similar solids,
# inscribed solids, orthogonal views of stacks).
# Round-solid results are stored as coeff·π; polyhedral ones as rationals.
# --------------------------------------------------------------------------

_ROUND_KINDS = {"cylinder", "cone", "sphere", "cylinder_frustum", "cone_frustum"}
_POLY_KINDS = {"rectangular_prism", "triangular_prism", "square_pyramid"}


def _solid_volume_coeff(s: dict[str, Any]) -> tuple[str, Rational]:
    """('pi', coeff) for round solids, ('rat', value) for polyhedral."""
    kind, d = s["kind"], s["dims"]
    if kind == "rectangular_prism":
        return "rat", d["a"] * d["b"] * d["c"]
    if kind == "triangular_prism":
        return "rat", d["a"] * d["b"] / 2 * d["length"]
    if kind == "square_pyramid":
        return "rat", d["a"] ** 2 * d["h"] / 3
    if kind == "cylinder":
        return "pi", d["r"] ** 2 * d["h"]
    if kind == "cone":
        return "pi", d["r"] ** 2 * d["h"] / 3
    if kind == "sphere":
        return "pi", Rational(4, 3) * d["r"] ** 3
    if kind in ("cylinder_frustum", "cone_frustum"):
        return "pi", d["h"] * (d["R"] ** 2 + d["R"] * d["r"] + d["r"] ** 2) / 3
    raise ValueError(kind)


def _solid_surface_coeff(s: dict[str, Any]) -> tuple[str, Rational]:
    kind, d = s["kind"], s["dims"]
    if kind == "rectangular_prism":
        return "rat", 2 * (d["a"] * d["b"] + d["a"] * d["c"] + d["b"] * d["c"])
    if kind == "triangular_prism":
        from sympy import sqrt as _sqrt
        hyp = _sqrt(d["a"] ** 2 + d["b"] ** 2)
        return "rat", d["a"] * d["b"] + (d["a"] + d["b"] + hyp) * d["length"]
    if kind == "square_pyramid":
        return "rat", d["a"] ** 2 + 2 * d["a"] * d["l"]
    if kind == "cylinder":
        return "pi", 2 * d["r"] ** 2 + 2 * d["r"] * d["h"]
    if kind == "cone":
        return "pi", d["r"] ** 2 + d["r"] * d["l"]
    if kind == "sphere":
        return "pi", 4 * d["r"] ** 2
    if kind == "cylinder_frustum":
        return "pi", d["R"] ** 2 + d["r"] ** 2 + (d["R"] + d["r"]) * d["h"]
    if kind == "cone_frustum":
        return "pi", d["R"] ** 2 + d["r"] ** 2 + (d["R"] + d["r"]) * d["l"]
    raise ValueError(kind)


def _solid_satisfies(s: dict[str, Any], constraint: str) -> bool:
    if constraint == "none":
        return True
    dims_values = list(s["dims"].values())
    if constraint == "fractional_dimensions":
        if s["op"] == "orthogonal_views":
            vals = []
            if s["heights"]:
                vals += [v for row in s["heights"] for v in row]
            if s["layer_widths"]:
                vals += list(s["layer_widths"])
            if s["view_w"] is not None:
                vals += [s["view_w"], s["view_h"]]
            return any(v.q != 1 for v in vals)
        return any(v.q != 1 for v in dims_values)
    # round / polyhedral classification by the solid the question is about
    if s["op"] == "orthogonal_views":
        is_round = s["scene"] in ("cylinder_view", "cone_view")
    elif s["op"] == "inscribed":
        is_round = s["scenario"] in ("cone_in_cylinder", "sphere_in_cube", "cylinder_in_sphere")
    else:
        is_round = s["kind"] in _ROUND_KINDS
    if constraint == "round_solid":
        return is_round
    if constraint == "polyhedral_solid":
        return not is_round
    return False


def _dim_pool(rng: random.Random, constraint: str, lo: int = 2, hi: int = 9) -> Rational:
    if constraint == "fractional_dimensions":
        return Rational(rng.randint(2 * lo, 2 * hi), 2)
    return Rational(rng.randint(lo, hi))


def _sample_solid(rng: random.Random, difficulty: int, constraint: str,
                  lens: str | None = None) -> dict[str, Any]:
    int_pool = [Rational(v) for v in ["2", "3", "4", "5", "6", "8", "9", "10"]]
    for _ in range(1500):
        sampled: dict[str, Any] = {
            "op": lens, "kind": None, "dims": {}, "scenario": None,
            "scale_k": None, "ask": None, "given_volume": None,
            "given_coeff_pi": None, "result_value": None, "result_coeff_pi": None,
            "result_rad_coeff": None, "result_rad_core": None,
            "scene": None, "heights": [], "layer_widths": [],
            "view_w": None, "view_h": None, "ask_direction": None,
            "result_area": None,
        }
        if lens in ("volume", "surface_area"):
            if constraint == "round_solid":
                kinds = ["cylinder", "cone", "sphere", "cylinder_frustum", "cone_frustum"]
            elif constraint == "polyhedral_solid":
                kinds = ["rectangular_prism", "triangular_prism", "square_pyramid"]
            else:
                kinds = list(_ROUND_KINDS | _POLY_KINDS)
            kind = rng.choice(kinds)
            sampled["kind"] = kind
            if kind == "rectangular_prism":
                dims = {"a": _dim_pool(rng, constraint), "b": _dim_pool(rng, constraint),
                        "c": _dim_pool(rng, constraint)}
            elif kind == "triangular_prism":
                legs = rng.choice([(3, 4), (6, 8), (5, 12)])
                sc = rng.choice([Rational(1), Rational(1, 2)])
                dims = {"a": Rational(legs[0]) * sc, "b": Rational(legs[1]) * sc,
                        "length": _dim_pool(rng, constraint)}
            elif kind == "square_pyramid":
                half_h_l = rng.choice([(3, 4, 5), (4, 3, 5), (6, 8, 10)])
                dims = {"a": Rational(2 * half_h_l[0]), "h": Rational(half_h_l[1]),
                        "l": Rational(half_h_l[2])}
                if constraint == "fractional_dimensions":
                    dims = {kk: vv / 2 for kk, vv in dims.items()}
            elif kind == "cylinder":
                dims = {"r": _dim_pool(rng, constraint), "h": _dim_pool(rng, constraint)}
            elif kind == "cone":
                triple = rng.choice([(3, 4, 5), (6, 8, 10), (5, 12, 13)])
                sc = rng.choice([Rational(1), Rational(1, 2)])
                dims = {"r": Rational(triple[0]) * sc, "h": Rational(triple[1]) * sc,
                        "l": Rational(triple[2]) * sc}
            elif kind == "sphere":
                dims = {"r": _dim_pool(rng, constraint)}
            elif kind == "cylinder_frustum":
                big_r = rng.choice([Rational(5), Rational(6), Rational(8)])
                small_r = rng.choice([Rational(2), Rational(3), Rational(4)])
                if small_r >= big_r:
                    continue
                dims = {"R": big_r, "r": small_r, "h": _dim_pool(rng, constraint)}
            else:  # cone_frustum
                triple = rng.choice([(3, 4, 5), (6, 8, 10)])
                diff_r = Rational(triple[0])
                r_small = rng.choice([Rational(2), Rational(3)])
                dims = {"R": r_small + diff_r, "r": r_small,
                        "h": Rational(triple[1]), "l": Rational(triple[2])}
            sampled["dims"] = dims
            if lens == "volume":
                typ, val = _solid_volume_coeff(sampled)
            else:
                typ, val = _solid_surface_coeff(sampled)
            if typ == "pi":
                sampled["result_coeff_pi"] = val
            else:
                sampled["result_value"] = val
        elif lens == "similar_solids":
            if constraint == "round_solid":
                kind = rng.choice(["cylinder", "cone", "sphere"])
            elif constraint == "polyhedral_solid":
                kind = rng.choice(["rectangular_prism", "square_pyramid"])
            else:
                kind = rng.choice(["rectangular_prism", "cylinder", "cone", "sphere", "square_pyramid"])
            sampled["kind"] = kind
            if kind == "rectangular_prism":
                sampled["dims"] = {"a": _dim_pool(rng, constraint), "b": _dim_pool(rng, constraint),
                                   "c": _dim_pool(rng, constraint)}
            elif kind == "square_pyramid":
                triple = rng.choice([(3, 4, 5), (4, 3, 5)])
                sampled["dims"] = {"a": Rational(2 * triple[0]), "h": Rational(triple[1]),
                                   "l": Rational(triple[2])}
            elif kind == "cylinder":
                sampled["dims"] = {"r": _dim_pool(rng, constraint), "h": _dim_pool(rng, constraint)}
            elif kind == "cone":
                triple = rng.choice([(3, 4, 5), (6, 8, 10)])
                sampled["dims"] = {"r": Rational(triple[0]), "h": Rational(triple[1]),
                                   "l": Rational(triple[2])}
            else:
                sampled["dims"] = {"r": _dim_pool(rng, constraint)}
            scale_k = rng.choice([Rational(2), Rational(3), Rational(1, 2), Rational(3, 2)])
            sampled["scale_k"] = scale_k
            ask = rng.choice(["ratio_volume", "ratio_area", "new_volume"])
            sampled["ask"] = ask
            _typ, vol = _solid_volume_coeff(sampled)
            if ask == "new_volume":
                if _typ == "pi":
                    sampled["given_coeff_pi"] = vol
                else:
                    sampled["given_volume"] = vol
        elif lens == "inscribed":
            scenario = rng.choice(["cone_in_cylinder", "sphere_in_cube",
                                   "cylinder_in_sphere", "cube_in_sphere"])
            sampled["scenario"] = scenario
            if scenario == "cone_in_cylinder":
                dims = {"r": _dim_pool(rng, constraint), "h": _dim_pool(rng, constraint)}
                sampled["dims"] = dims
                sampled["result_coeff_pi"] = dims["r"] ** 2 * dims["h"] / 3
            elif scenario == "sphere_in_cube":
                side = _dim_pool(rng, constraint) * 2
                sampled["dims"] = {"a": side, "r": side / 2}
                sampled["result_coeff_pi"] = Rational(4, 3) * (side / 2) ** 3
            elif scenario == "cylinder_in_sphere":
                sc = rng.choice([Rational(1), Rational(2), Rational(1, 2)])
                sampled["dims"] = {"R": 5 * sc, "r": 3 * sc, "h": 8 * sc}
                sampled["result_coeff_pi"] = (3 * sc) ** 2 * (8 * sc)
            else:
                big_r = rng.choice([Rational(3), Rational(6)])
                sampled["dims"] = {"R": big_r}
                sampled["result_rad_coeff"] = 8 * big_r ** 3 / 9
                sampled["result_rad_core"] = 3
        elif lens == "orthogonal_views":
            if constraint == "round_solid":
                scene = rng.choice(["cylinder_view", "cone_view"])
            elif constraint == "polyhedral_solid":
                scene = "cube_stack"
            else:
                scene = rng.choice(["cube_stack", "cylinder_view", "cone_view"])
            sampled["scene"] = scene
            if scene == "cube_stack":
                if constraint == "fractional_dimensions":
                    h_pool = [Rational(0), Rational(1, 2), Rational(1), Rational(3, 2), Rational(2)]
                else:
                    h_pool = [Rational(v) for v in ["0", "1", "1", "2", "3"]]
                while True:
                    heights = [[rng.choice(h_pool) for _c in range(3)] for _r in range(3)]
                    if sum(1 for row in heights for v in row if v > 0) >= 4:
                        break
                sampled["heights"] = heights
                sampled["ask_direction"] = rng.choice(["front", "top", "side"])
                if sampled["ask_direction"] == "front":
                    result = sum(max(heights[r][col] for r in range(3)) for col in range(3))
                elif sampled["ask_direction"] == "top":
                    result = Rational(sum(1 for row in heights for v in row if v > 0))
                else:
                    result = sum(max(row) for row in heights)
                sampled["result_area"] = result
            elif scene == "cylinder_view":
                sampled["view_w"] = _dim_pool(rng, constraint, 2, 6)
                sampled["view_h"] = _dim_pool(rng, constraint, 2, 6)
                sampled["ask_direction"] = "front"
                sampled["result_area"] = sampled["view_w"] * sampled["view_h"]
            else:
                widths = sorted([rng.choice([Rational(v) for v in ["2", "3", "4", "5"]])
                                 for _i in range(rng.randint(3, 4))], reverse=True)
                sampled["layer_widths"] = widths
                sampled["ask_direction"] = "front"
                sampled["result_area"] = sum(widths)
        if not _solid_satisfies(sampled, constraint):
            continue
        return sampled
    raise GenerationError(f"could not sample solid geometry for constraint {constraint!r}")


def _solid_parameters(s: dict[str, Any]) -> dict[str, Any]:
    def opt(v):
        return None if v is None else rat_str(v)
    return {
        "op": s["op"], "kind": s["kind"],
        "dims": {kk: rat_str(vv) for kk, vv in s["dims"].items()},
        "scenario": s["scenario"],
        "scale_k": opt(s["scale_k"]), "ask": s["ask"],
        "given_volume": opt(s["given_volume"]),
        "given_coeff_pi": opt(s["given_coeff_pi"]),
        "result_value": opt(s["result_value"]),
        "result_coeff_pi": opt(s["result_coeff_pi"]),
        "result_rad_coeff": opt(s["result_rad_coeff"]),
        "result_rad_core": s["result_rad_core"],
        "scene": s["scene"],
        "heights": [[rat_str(v) for v in row] for row in s["heights"]],
        "layer_widths": [rat_str(v) for v in s["layer_widths"]],
        "view_w": opt(s["view_w"]), "view_h": opt(s["view_h"]),
        "ask_direction": s["ask_direction"],
        "result_area": opt(s["result_area"]),
    }


def _solid_description(s: dict[str, Any]) -> str:
    kind, d = s["kind"], s["dims"]
    names = {"rectangular_prism": "rectangular prism (box)", "triangular_prism": "triangular prism",
             "square_pyramid": "square pyramid", "cylinder": "cylinder", "cone": "cone",
             "sphere": "sphere", "cylinder_frustum": "cylinder frustum",
             "cone_frustum": "cone frustum"}
    dim_txt = ", ".join(f"${kk} = {fmt(vv)}$" for kk, vv in d.items())
    return f"a {names[kind]} with {dim_txt}"


def _solid_result_latex(coeff_pi, value) -> str:
    if coeff_pi is not None:
        return f"{fmt(coeff_pi)}\\pi"
    return fmt(value)


def _build_solid_volume(s, meta):
    typ, val = _solid_volume_coeff(s)
    kind, d = s["kind"], s["dims"]
    if kind == "rectangular_prism":
        formula = f"V = abc = {fmt(d['a'])} \\cdot {fmt(d['b'])} \\cdot {fmt(d['c'])}"
    elif kind == "triangular_prism":
        formula = f"V = \\frac{{ab}}{{2}} \\cdot L = \\frac{{{fmt(d['a'])} \\cdot {fmt(d['b'])}}}{{2}} \\cdot {fmt(d['length'])}"
    elif kind == "square_pyramid":
        formula = f"V = \\frac{{1}}{{3}}a^2h = \\frac{{1}}{{3}}({fmt(d['a'])})^2({fmt(d['h'])})"
    elif kind == "cylinder":
        formula = f"V = \\pi r^2 h = \\pi({fmt(d['r'])})^2({fmt(d['h'])})"
    elif kind == "cone":
        formula = f"V = \\frac{{1}}{{3}}\\pi r^2 h = \\frac{{1}}{{3}}\\pi({fmt(d['r'])})^2({fmt(d['h'])})"
    elif kind == "sphere":
        formula = f"V = \\frac{{4}}{{3}}\\pi r^3 = \\frac{{4}}{{3}}\\pi({fmt(d['r'])})^3"
    else:
        formula = f"V = \\frac{{\\pi h}}{{3}}(R^2 + Rr + r^2)$ with the given radii/height"
    formulas = {kind: formula}
    statement = (f"Find the volume of {_solid_description(s)} (exact form)."
                 f"{_constraint_note(meta['constraint'])}")
    hints = ("Use the volume formula for this solid type, then substitute the dimensions.",)
    steps = (f"Formula: ${formulas[kind]}$.", f"Evaluate: $V = {_solid_result_latex(s['result_coeff_pi'], s['result_value'])}$.")
    answer = f"$V = {_solid_result_latex(s['result_coeff_pi'], s['result_value'])}$"
    return statement, hints, steps, answer


def _build_solid_surface(s, meta):
    kind, d = s["kind"], s["dims"]
    formulas = {
        "rectangular_prism": "total surface $= 2(ab+ac+bc)$ (all faces)",
        "triangular_prism": "total surface $=$ 2 triangular bases $+$ lateral faces (perimeter of base × length)",
        "square_pyramid": "total surface $=$ base $a^2$ $+$ 4 triangular faces $\\frac{1}{2}a\\ell$ each",
        "cylinder": "total surface $= 2\\pi r^2 + 2\\pi r h$ (two caps + lateral)",
        "cone": "total surface $= \\pi r^2 + \\pi r\\ell$ (base + lateral, slant $\\ell$)",
        "sphere": "surface $= 4\\pi r^2$",
        "cylinder_frustum": "total surface $= \\pi R^2 + \\pi r^2 + \\pi(R+r)h$",
        "cone_frustum": "total surface $= \\pi R^2 + \\pi r^2 + \\pi(R+r)\\ell$",
    }
    statement = (f"Find the total surface area of {_solid_description(s)} (exact form; slant heights are given in the dimensions where relevant)."
                 f"{_constraint_note(meta['constraint'])}")
    hints = ("Decompose into bases + lateral faces; for round solids every curved piece is a multiple of $\\pi$.",)
    steps = (
        f"Decomposition: {formulas[kind]}.",
        f"Substitute the dimensions: surface $= {_solid_result_latex(s['result_coeff_pi'], s['result_value'])}$.",
    )
    answer = f"$S = {_solid_result_latex(s['result_coeff_pi'], s['result_value'])}$"
    return statement, hints, steps, answer


def _build_solid_similar(s, meta):
    k = Rational(s["scale_k"])
    ask = s["ask"]
    desc = _solid_description(s)
    if ask == "ratio_volume":
        statement = (f"A solid is scaled by similarity factor $k = {fmt(k)}$ (all lengths ×$k$). "
                     f"Original: {desc}. Find the ratio (scaled volume)/(original volume)."
                     f"{_constraint_note(meta['constraint'])}")
        steps = (f"Volumes scale with the cube of the length factor: $k^3 = {fmt(k)}^3 = {fmt(k ** 3)}$.",)
        answer = f"$k^3 = {fmt(k ** 3)}$"
    elif ask == "ratio_area":
        statement = (f"A solid is scaled by similarity factor $k = {fmt(k)}$. "
                     f"Original: {desc}. Find the ratio (scaled surface area)/(original surface area)."
                     f"{_constraint_note(meta['constraint'])}")
        steps = (f"Areas scale with the square: $k^2 = {fmt(k ** 2)}$.",)
        answer = f"$k^2 = {fmt(k ** 2)}$"
    else:
        statement = (f"A solid is scaled by similarity factor $k = {fmt(k)}$. "
                     f"Original: {desc}; its volume is ${_solid_result_latex(s['given_coeff_pi'], s['given_volume'])}$. "
                     f"Find the scaled solid's volume."
                     f"{_constraint_note(meta['constraint'])}")
        new_val = (s["given_coeff_pi"] * k ** 3) if s["kind"] in _ROUND_KINDS else (s["given_volume"] * k ** 3)
        steps = (f"Volumes scale by $k^3 = {fmt(k ** 3)}$: new volume $= {_solid_result_latex(s['given_coeff_pi'], s['given_volume'])} \\times {fmt(k ** 3)}$ (in matching units).",)
        answer = f"${_solid_result_latex(s['given_coeff_pi'] * k ** 3 if s['kind'] in _ROUND_KINDS else None, None if s['kind'] in _ROUND_KINDS else s['given_volume'] * k ** 3)}$"
    hints = ("Similarity: lengths ×k, areas ×k², volumes ×k³.",)
    return statement, hints, steps, answer


def _build_solid_inscribed(s, meta):
    scenario, d = s["scenario"], s["dims"]
    if scenario == "cone_in_cylinder":
        statement = (f"A cone is inscribed in a cylinder of radius ${fmt(d['r'])}$ and height ${fmt(d['h'])}$ (same base and height). "
                     f"Find the cone's volume (exact form in $\\pi$).{_constraint_note(meta['constraint'])}")
        steps = (f"Cylinder volume $= \\pi r^2 h$; cone is one third of its circumscribing cylinder with same base/height: $V = \\frac{{1}}{{3}}\\pi({fmt(d['r'])})^2({fmt(d['h'])}) = {fmt(s['result_coeff_pi'])}\\pi$.",)
        answer = f"$V = {fmt(s['result_coeff_pi'])}\\pi$"
    elif scenario == "sphere_in_cube":
        statement = (f"A sphere is inscribed in a cube of side ${fmt(d['a'])}$ (tangent to all faces). Find the sphere's volume (exact form in $\\pi$)."
                     f"{_constraint_note(meta['constraint'])}")
        steps = (f"Inscribed sphere radius is half the side: $r = {fmt(d['r'])}$. Volume $= \\frac{{4}}{{3}}\\pi r^3 = {fmt(s['result_coeff_pi'])}\\pi$.",)
        answer = f"$V = {fmt(s['result_coeff_pi'])}\\pi$"
    elif scenario == "cylinder_in_sphere":
        statement = (f"A right cylinder is inscribed in a sphere of radius $R = {fmt(d['R'])}$; the cylinder's radius is $r = {fmt(d['r'])}$. Find the cylinder's height and volume (exact form in $\\pi$)."
                     f"{_constraint_note(meta['constraint'])}")
        steps = (
            f"Half the cylinder height, the radius $r$ and the sphere radius $R$ form a right triangle: $(h/2)^2 = R^2 - r^2 = {fmt(d['R'] ** 2 - d['r'] ** 2)}$, so $h = {fmt(d['h'])}$.",
            f"Cylinder volume $= \\pi r^2 h = {fmt(s['result_coeff_pi'])}\\pi$.",
        )
        answer = f"$h = {fmt(d['h'])}$; $V = {fmt(s['result_coeff_pi'])}\\pi$"
    else:
        statement = (f"A cube is inscribed in a sphere of radius $R = {fmt(d['R'])}$ (all vertices on the sphere). Find the cube's volume (exact simplified form)."
                     f"{_constraint_note(meta['constraint'])}")
        steps = (
            f"The sphere diameter is the cube's space diagonal: $a\\sqrt{{3}} = 2R$, so $a = \\frac{{2R}}{{\\sqrt{{3}}}}$ and $V = a^3 = \\frac{{8R^3}}{{3\\sqrt{{3}}}} = {_radical_abs_latex(s['result_rad_coeff'], 2, s['result_rad_core'])}$.",
        )
        answer = f"$V = {_radical_abs_latex(s['result_rad_coeff'], 2, s['result_rad_core'])}$"
    hints = ("Inscribed relations come from tangency/shared dimensions: same base+height (cone/cylinder), diameter = side (sphere/cube), diagonal = diameter (cube/sphere).",)
    return statement, hints, steps, answer


def _build_solid_views(s, meta):
    scene = s["scene"]
    direction = s["ask_direction"]
    if scene == "cube_stack":
        rows_txt = "; ".join(
            f"row {i+1}: [{', '.join(fmt(v) for v in row)}]" for i, row in enumerate(s["heights"]))
        statement = (
            f"A solid is built from unit cubes stacked on a 3×3 base. Stack heights (in cube units) "
            f"by row (back to front), left to right within each row — {rows_txt}. "
            f"Find the area (in unit squares) of its {direction} view."
            f"{_constraint_note(meta['constraint'])}"
        )
        if direction == "front":
            cols = [max(s["heights"][r][c] for r in range(3)) for c in range(3)]
            steps = (f"Front view: in each column the visible height is the tallest stack in that column: {', '.join(fmt(v) for v in cols)}.", f"Total area $= {fmt(s['result_area'])}$ unit squares.")
        elif direction == "top":
            nz = sum(1 for row in s["heights"] for v in row if v > 0)
            steps = (f"Top view: every occupied cell shows one square; {nz} cell(s) are occupied.", f"Area $= {fmt(s['result_area'])}$ unit squares.")
        else:
            rows_max = [max(row) for row in s["heights"]]
            steps = (f"Side view (from the right): per row the visible height is the tallest stack in that row: {', '.join(fmt(v) for v in rows_max)}.", f"Total area $= {fmt(s['result_area'])}$ unit squares.")
        answer = f"{fmt(s['result_area'])} unit squares ({direction} view)"
    elif scene == "cylinder_view":
        statement = (
            f"A cylinder of radius ${fmt(s['view_w'] / 2)}$ and height ${fmt(s['view_h'])}$ stands upright. "
            f"Idealising its front silhouette as a rectangle ${fmt(s['view_w'])} \\times {fmt(s['view_h'])}$, "
            f"find the front-view area (unit squares)."
            f"{_constraint_note(meta['constraint'])}"
        )
        steps = (f"Front silhouette is a rectangle of width (diameter) ${fmt(s['view_w'])}$ and height ${fmt(s['view_h'])}$: area ${fmt(s['result_area'])}$.",)
        answer = f"${fmt(s['result_area'])}$ unit squares (front view)"
    else:
        widths_txt = ", ".join(fmt(w) for w in s["layer_widths"])
        statement = (
            f"A cone is approximated by stacked layers (bottom to top) of widths {widths_txt} (each layer 1 unit tall). "
            f"Find the front-view area in unit squares (staircase silhouette)."
            f"{_constraint_note(meta['constraint'])}"
        )
        steps = (f"Front silhouette layers have widths {widths_txt}, each 1 tall: area $= {fmt(s['result_area'])}$.",)
        answer = f"${fmt(s['result_area'])}$ unit squares (front view)"
    hints = (
        "Front view collapses depth (take column maxima), top view counts occupied cells, side view collapses width (row maxima).",
    )
    return statement, hints, steps, answer


# --------------------------------------------------------------------------
# FUVEST gaps: counting, probability (finite sample spaces by enumeration),
# descriptive statistics, and sampling-method identification.
# --------------------------------------------------------------------------

def _dice_cond_eval(cond: dict[str, Any], val: int) -> bool:
    kind = cond["kind"]
    if kind == "even":
        return val % 2 == 0
    if kind == "odd":
        return val % 2 == 1
    if kind == "prime":
        return val in (2, 3, 5)
    if kind == "eq":
        return val == int(cond["value"])
    if kind == "gt":
        return val > int(cond["value"])
    if kind == "lt":
        return val < int(cond["value"])
    return False


def _dice_cond_text(cond: dict[str, Any]) -> str:
    kind = cond["kind"]
    if kind == "even":
        return "an even number"
    if kind == "odd":
        return "an odd number"
    if kind == "prime":
        return "a prime number"
    if kind == "eq":
        return f"equal to {cond['value']}"
    if kind == "gt":
        return f"greater than {cond['value']}"
    return f"less than {cond['value']}"


def _random_dice_cond(rng: random.Random) -> dict[str, Any]:
    kind = rng.choice(["even", "odd", "prime", "eq", "gt", "lt"])
    if kind == "eq":
        return {"kind": "eq", "value": rng.randint(1, 6)}
    if kind == "gt":
        return {"kind": "gt", "value": rng.randint(1, 5)}
    if kind == "lt":
        return {"kind": "lt", "value": rng.randint(2, 6)}
    return {"kind": kind}


def _cp_satisfies(s: dict[str, Any], constraint: str) -> bool:
    if constraint == "none":
        return True
    if constraint == "with_replacement":
        return s["replacement"] == "with"
    if constraint == "without_replacement":
        return s["replacement"] == "without"
    if constraint == "independent_events":
        if s["op"] == "counting":
            return s["subtype"] == "code_repetition"
        if s["op"] == "probability":
            return s["subtype"] in ("dice_two", "coins") or (
                s["subtype"] == "urn_two" and s["replacement"] == "with")
        if s["op"] == "conditional_probability":
            return s["subtype"] == "dice_two_components" or (
                s["subtype"] == "urn_two" and s["replacement"] == "with")
    return False


def _sample_counting_probability(rng: random.Random, difficulty: int, constraint: str,
                                 lens: str | None = None) -> dict[str, Any]:
    import math as _math
    from itertools import product as _product

    for _ in range(1200):
        sampled: dict[str, Any] = {
            "op": lens, "subtype": None, "n": None, "k": None,
            "result_count": None, "replacement": "none",
            "dice_event": None, "favorable_faces": [], "favorable_pairs": [],
            "coin_n": None, "coin_event": None, "coin_k": None,
            "favorable_outcomes": [], "urn_counts": [], "urn_event": None,
            "total_outcomes": None, "favorable_count": None,
            "cond_a": None, "cond_b": None, "given_count": None,
            "both_count": None, "result_fraction": None,
        }
        if lens == "counting":
            if constraint in ("with_replacement", "independent_events"):
                subtype = "code_repetition"
            elif constraint == "without_replacement":
                subtype = rng.choice(["committee", "podium", "line", "round_table"])
            else:
                subtype = rng.choice(["committee", "podium", "line", "code_repetition", "round_table"])
            sampled["subtype"] = subtype
            if subtype == "committee":
                n_val = rng.randint(6, 12)
                k_val = rng.randint(2, 5)
                result = _math.comb(n_val, k_val)
                replacement = "without"
            elif subtype == "podium":
                n_val = rng.randint(6, 10)
                k_val = rng.randint(2, 4)
                result = _math.perm(n_val, k_val)
                replacement = "without"
            elif subtype == "line":
                n_val = rng.randint(4, 9)
                k_val = n_val
                result = _math.factorial(n_val)
                replacement = "without"
            elif subtype == "code_repetition":
                n_val = rng.choice([4, 5, 10])
                k_val = rng.randint(2, 6)
                result = n_val ** k_val
                replacement = "with"
            else:
                n_val = rng.randint(4, 9)
                k_val = n_val
                result = _math.factorial(n_val - 1)
                replacement = "without"
            sampled.update({"n": n_val, "k": k_val, "result_count": result,
                            "replacement": replacement})
        elif lens == "probability":
            if constraint == "without_replacement":
                subtype = "urn_two"
            elif constraint in ("with_replacement", "independent_events"):
                subtype = rng.choice(["dice_one", "dice_two", "coins", "urn_two"])
            else:
                subtype = rng.choice(["dice_one", "dice_two", "coins", "urn_one", "urn_two"])
            sampled["subtype"] = subtype
            if subtype == "dice_one":
                cond = _random_dice_cond(rng)
                faces = [v for v in range(1, 7) if _dice_cond_eval(cond, v)]
                if not faces or len(faces) == 6:
                    continue
                sampled.update({"dice_event": cond, "favorable_faces": faces,
                                "total_outcomes": 6, "favorable_count": len(faces),
                                "replacement": "none"})
            elif subtype == "dice_two":
                ev_kind = rng.choice(["sum_eq", "sum_at_least", "doubles", "distinct"])
                if ev_kind == "sum_eq":
                    event = {"kind": "sum_eq", "value": rng.randint(4, 10)}
                elif ev_kind == "sum_at_least":
                    event = {"kind": "sum_at_least", "value": rng.randint(5, 10)}
                else:
                    event = {"kind": ev_kind}
                pairs = []
                for d1 in range(1, 7):
                    for d2 in range(1, 7):
                        ssum = d1 + d2
                        ok = (ssum == event.get("value") if ev_kind == "sum_eq" else
                              ssum >= event["value"] if ev_kind == "sum_at_least" else
                              d1 == d2 if ev_kind == "doubles" else d1 != d2)
                        if ok:
                            pairs.append([d1, d2])
                sampled.update({"dice_event": event, "favorable_pairs": pairs,
                                "total_outcomes": 36, "favorable_count": len(pairs),
                                "replacement": "with"})
            elif subtype == "coins":
                n_flip = rng.randint(2, 4)
                ev_kind = rng.choice(["all_heads", "exactly_k", "at_least_one_head"])
                k_heads = rng.randint(1, n_flip - 1) if ev_kind == "exactly_k" else None
                outcomes = ["".join(bits) for bits in _product("HT", repeat=n_flip)]
                def _coin_ok(oc):
                    if ev_kind == "all_heads":
                        return set(oc) == {"H"}
                    if ev_kind == "at_least_one_head":
                        return "H" in oc
                    return oc.count("H") == k_heads
                fav = [oc for oc in outcomes if _coin_ok(oc)]
                sampled.update({"coin_n": n_flip, "coin_event": ev_kind,
                                "coin_k": k_heads, "favorable_outcomes": fav,
                                "total_outcomes": len(outcomes),
                                "favorable_count": len(fav), "replacement": "with"})
            elif subtype in ("urn_one", "urn_two"):
                colors = rng.sample(["red", "blue", "green", "yellow"], rng.choice([2, 3]))
                counts = [[c, rng.randint(1, 6)] for c in colors]
                balls = [c for c, cnt in counts for _i in range(cnt)]
                sampled["urn_counts"] = counts
                if subtype == "urn_one":
                    color_idx = rng.randrange(len(counts))
                    sampled.update({
                        "urn_event": {"kind": "color", "index": color_idx},
                        "total_outcomes": len(balls),
                        "favorable_count": counts[color_idx][1],
                        "replacement": "none",
                    })
                else:
                    mode = "with" if constraint == "with_replacement" else \
                        "without" if constraint == "without_replacement" else rng.choice(["with", "without"])
                    ev_kind = rng.choice(["both_same", "different", "both_color", "at_least_one_color"])
                    color_idx = rng.randrange(len(counts))
                    pairs = [(balls[i], balls[j]) for i in range(len(balls))
                             for j in range(len(balls)) if mode == "with" or i != j]
                    def _urn_ok(pair):
                        if ev_kind == "both_same":
                            return pair[0] == pair[1]
                        if ev_kind == "different":
                            return pair[0] != pair[1]
                        if ev_kind == "both_color":
                            return pair[0] == pair[1] == colors[color_idx]
                        return colors[color_idx] in pair
                    fav = sum(1 for pr in pairs if _urn_ok(pr))
                    sampled.update({
                        "urn_event": {"kind": ev_kind, "index": color_idx if ev_kind in ("both_color", "at_least_one_color") else None},
                        "total_outcomes": len(pairs), "favorable_count": fav,
                        "replacement": mode,
                    })
            if not sampled["total_outcomes"] or not sampled["favorable_count"]:
                continue
            sampled["result_fraction"] = Rational(sampled["favorable_count"],
                                                  sampled["total_outcomes"])
        elif lens == "conditional_probability":
            if constraint == "without_replacement":
                subtype = "urn_two"
            elif constraint in ("with_replacement", "independent_events"):
                subtype = rng.choice(["dice_two_components", "urn_two"])
            else:
                subtype = rng.choice(["dice_two_components", "urn_two", "coins_three"])
            sampled["subtype"] = subtype
            if subtype == "dice_two_components":
                cond_b = _random_dice_cond(rng)   # on die 1
                cond_a = _random_dice_cond(rng)   # on die 2
                pairs = [(d1, d2) for d1 in range(1, 7) for d2 in range(1, 7)]
                given = [pr for pr in pairs if _dice_cond_eval(cond_b, pr[0])]
                both = [pr for pr in given if _dice_cond_eval(cond_a, pr[1])]
                if not given or not both:
                    continue
                sampled.update({"cond_b": cond_b, "cond_a": cond_a,
                                "total_outcomes": 36, "given_count": len(given),
                                "both_count": len(both), "replacement": "with"})
            elif subtype == "urn_two":
                colors = rng.sample(["red", "blue", "green", "yellow"], rng.choice([2, 3]))
                counts = [[c, rng.randint(2, 5)] for c in colors]
                balls = [c for c, cnt in counts for _i in range(cnt)]
                mode = "with" if constraint in ("with_replacement", "independent_events") \
                    else "without" if constraint == "without_replacement" else rng.choice(["with", "without"])
                idx_b, idx_a = rng.sample(range(len(colors)), 2)
                pairs = [(balls[i], balls[j]) for i in range(len(balls))
                         for j in range(len(balls)) if mode == "with" or i != j]
                given_seq = [pr for pr in pairs if pr[0] == colors[idx_b]]
                both_seq = [pr for pr in given_seq if pr[1] == colors[idx_a]]
                if not given_seq or not both_seq:
                    continue
                sampled.update({
                    "urn_counts": counts, "replacement": mode,
                    "cond_b": {"kind": "first_color", "index": idx_b},
                    "cond_a": {"kind": "second_color", "index": idx_a},
                    "total_outcomes": len(pairs), "given_count": len(given_seq),
                    "both_count": len(both_seq),
                })
            else:  # coins_three: B = first flip heads, A = at least two heads overall
                outcomes = ["".join(bits) for bits in _product("HT", repeat=3)]
                given_seq = [oc for oc in outcomes if oc[0] == "H"]
                both_seq = [oc for oc in given_seq if oc.count("H") >= 2]
                sampled.update({"total_outcomes": 8, "given_count": len(given_seq),
                                "both_count": len(both_seq), "replacement": "with"})
            sampled["result_fraction"] = Rational(sampled["both_count"], sampled["given_count"])
        if not _cp_satisfies(sampled, constraint):
            continue
        return sampled
    raise GenerationError(f"could not sample counting/probability item for constraint {constraint!r}")


def _counting_parameters(s: dict[str, Any]) -> dict[str, Any]:
    def opt(v):
        return None if v is None else rat_str(v)
    return {
        "op": s["op"], "subtype": s["subtype"], "n": s["n"], "k": s["k"],
        "result_count": s["result_count"], "replacement": s["replacement"],
        "dice_event": s["dice_event"], "favorable_faces": list(s["favorable_faces"]),
        "favorable_pairs": [list(p) for p in s["favorable_pairs"]],
        "coin_n": s["coin_n"], "coin_event": s["coin_event"], "coin_k": s["coin_k"],
        "favorable_outcomes": list(s["favorable_outcomes"]),
        "urn_counts": [list(c) for c in s["urn_counts"]],
        "urn_event": s["urn_event"],
        "total_outcomes": s["total_outcomes"],
        "favorable_count": s["favorable_count"],
        "cond_a": s["cond_a"], "cond_b": s["cond_b"],
        "given_count": s["given_count"], "both_count": s["both_count"],
        "result_fraction": opt(s["result_fraction"]),
    }


def _build_cp_counting(s, meta):
    subtype, n_val, k_val = s["subtype"], int(s["n"]), int(s["k"])
    if subtype == "committee":
        statement = (f"A group of ${n_val}$ students must form a committee of ${k_val}$. "
                     f"In how many ways can the committee be chosen (order within the committee does not matter)?"
                     f"{_constraint_note(meta['constraint'])}")
        steps = (f"Committees are combinations: $\\binom{{{n_val}}}{{{k_val}}} = {s['result_count']}$ ways.",)
        hints = ("Order inside the committee does not matter — combinations, not arrangements.",)
    elif subtype == "podium":
        statement = (f"In a race with ${n_val}$ runners, in how many ways can the top ${k_val}$ places be filled (order matters: gold, silver, bronze…)?"
                     f"{_constraint_note(meta['constraint'])}")
        steps = (f"Ordered selection without repetition: $P({n_val}, {k_val}) = \\frac{{{n_val}!}}{{({n_val - k_val})!}} = {s['result_count']}$ ways.",)
        hints = ("Positions are distinct (1st ≠ 2nd), winners are not repeated — arrangements.",)
    elif subtype == "line":
        statement = (f"In how many ways can ${n_val}$ distinct books be arranged in a row on a shelf?"
                     f"{_constraint_note(meta['constraint'])}")
        steps = (f"permutations of distinct objects: ${n_val}! = {s['result_count']}$ arrangements.",)
        hints = ("All objects used, order matters: $n!$ — multiply choices $n \\times (n-1) \\times \\cdots$.",)
    elif subtype == "code_repetition":
        statement = (f"A code has ${k_val}$ positions. Each position is filled with one of ${n_val}$ symbols, repetitions allowed. How many codes are possible?"
                     f"{_constraint_note(meta['constraint'])}")
        steps = (f"Independent choices per position: ${n_val}^{{{k_val}}} = {s['result_count']}$ codes.",)
        hints = ("Each of the $k$ positions has $n$ independent options: multiply.",)
    else:
        statement = (f"In how many ways can ${n_val}$ people be seated around a round table, considering rotations identical?"
                     f"{_constraint_note(meta['constraint'])}")
        steps = (f"Fix one person's seat to break rotational symmetry, arrange the rest: $({n_val}-1)! = {s['result_count']}$ ways.",)
        hints = ("Around a circle, rotations of the whole arrangement are the same seating — fix one reference seat.",)
    answer = f"${s['result_count']}$ ways"
    return statement, hints, steps, answer


def _urn_text(s) -> str:
    parts = ", ".join(f"${cnt}$ {color}" for color, cnt in s["urn_counts"])
    return f"an urn with {parts} balls (balls of the same colour indistinguishable except by colour)"


def _build_cp_probability(s, meta):
    subtype = s["subtype"]
    total, fav = int(s["total_outcomes"]), int(s["favorable_count"])
    hints = ("Probability = favourable outcomes / total equally likely outcomes. Count each side carefully (replacement changes the sample space for repeated draws).",)
    if subtype == "dice_one":
        cond = s["dice_event"]
        statement = (f"A fair die is rolled once. What is the probability the result is {_dice_cond_text(cond)}?"
                     f"{_constraint_note(meta['constraint'])}")
        steps = (
            f"Sample space: ${{1, 2, 3, 4, 5, 6}}$ — $6$ equally likely outcomes.",
            f"Favourable faces ({_dice_cond_text(cond)}): ${{{', '.join(str(v) for v in s['favorable_faces'])}}}$ — ${fav}$ outcome(s).",
            f"Probability $= {fav}/6 = {fmt(s['result_fraction'])}$.",
        )
    elif subtype == "dice_two":
        ev = s["dice_event"]
        if ev["kind"] == "sum_eq":
            ev_txt = f"the sum is {ev['value']}"
        elif ev["kind"] == "sum_at_least":
            ev_txt = f"the sum is at least {ev['value']}"
        elif ev["kind"] == "doubles":
            ev_txt = "both dice show the same number (doubles)"
        else:
            ev_txt = "the two dice show different numbers"
        pairs_txt = ", ".join(f"({a},{b})" for a, b in s["favorable_pairs"])
        statement = (f"Two fair dice are rolled. What is the probability that {ev_txt}?"
                     f"{_constraint_note(meta['constraint'])}")
        steps = (
            "Sample space: $6 \\times 6 = 36$ equally likely ordered pairs.",
            f"Favourable pairs: {pairs_txt} — ${fav}$ in total.",
            f"Probability $= {fav}/36 = {fmt(s['result_fraction'])}$.",
        )
    elif subtype == "coins":
        n_flip = int(s["coin_n"])
        ev_kind = s["coin_event"]
        if ev_kind == "all_heads":
            ev_txt = "all flips are heads"
        elif ev_kind == "at_least_one_head":
            ev_txt = "at least one head appears"
        else:
            ev_txt = f"exactly {s['coin_k']} heads appear"
        statement = (f"A fair coin is flipped ${n_flip}$ times. What is the probability that {ev_txt}?"
                     f"{_constraint_note(meta['constraint'])}")
        steps = (
            f"Sample space: $2^{{{n_flip}}} = {total}$ equally likely sequences.",
            f"Favourable sequences: {', '.join(s['favorable_outcomes'])} — ${fav}$ in total.",
            f"Probability $= {fav}/{total} = {fmt(s['result_fraction'])}$.",
        )
    elif subtype == "urn_one":
        color = s["urn_counts"][int(s["urn_event"]["index"])][0]
        statement = (f"One ball is drawn at random from {_urn_text(s)}. What is the probability it is {color}?"
                     f"{_constraint_note(meta['constraint'])}")
        steps = (
            f"Total balls: ${total}$.",
            f"Favourable ({color}): ${fav}$ ball(s).",
            f"Probability $= {fav}/{total} = {fmt(s['result_fraction'])}$.",
        )
    else:
        ev = s["urn_event"]
        colors = [c for c, _cnt in s["urn_counts"]]
        if ev["kind"] == "both_same":
            ev_txt = "both balls have the same colour"
        elif ev["kind"] == "different":
            ev_txt = "the balls have different colours"
        elif ev["kind"] == "both_color":
            ev_txt = f"both balls are {colors[int(ev['index'])]}"
        else:
            ev_txt = f"at least one ball is {colors[int(ev['index'])]}"
        mode_txt = "with replacement (first ball returned)" if s["replacement"] == "with" else "without replacement (first ball kept)"
        statement = (f"Two balls are drawn in order from {_urn_text(s)}, {mode_txt}. What is the probability that {ev_txt}?"
                     f"{_constraint_note(meta['constraint'])}")
        steps = (
            f"Ordered sample space size: ${total}$ outcomes ({mode_txt}).",
            f"Favourable ordered outcomes: ${fav}$ (count by colour cases).",
            f"Probability $= {fav}/{total} = {fmt(s['result_fraction'])}$.",
        )
    answer = f"$P = {fmt(s['result_fraction'])}$"
    return statement, hints, steps, answer


def _build_cp_conditional(s, meta):
    subtype = s["subtype"]
    given_n, both_n = int(s["given_count"]), int(s["both_count"])
    hints = ("Conditional probability restricts the sample space to the given event: $P(A\\mid B) = \\frac{P(A\\cap B)}{P(B)}$ = (both count)/(given count).",)
    if subtype == "dice_two_components":
        statement = (
            f"Two fair dice are rolled. Given that the first die shows {_dice_cond_text(s['cond_b'])}, "
            f"what is the probability the second die shows {_dice_cond_text(s['cond_a'])}?"
            f"{_constraint_note(meta['constraint'])}"
        )
        steps = (
            f"Outcomes where die 1 is {_dice_cond_text(s['cond_b'])}: ${given_n}$ of $36$.",
            f"Among those, outcomes where die 2 is {_dice_cond_text(s['cond_a'])}: ${both_n}$.",
            f"$P = {both_n}/{given_n} = {fmt(s['result_fraction'])}$.",
        )
    elif subtype == "urn_two":
        colors = [c for c, _cnt in s["urn_counts"]]
        color_b = colors[int(s["cond_b"]["index"])]
        color_a = colors[int(s["cond_a"]["index"])]
        mode_txt = "with replacement" if s["replacement"] == "with" else "without replacement"
        statement = (
            f"Two balls are drawn in order from {_urn_text(s)}, {mode_txt}. Given the first ball is {color_b}, "
            f"what is the probability the second ball is {color_a}?"
            f"{_constraint_note(meta['constraint'])}"
        )
        steps = (
            f"Conditioning on first = {color_b} leaves ${given_n}$ ordered outcomes (of ${s['total_outcomes']}$).",
            f"Among them, second = {color_a} in ${both_n}$ outcomes.",
            f"$P = {both_n}/{given_n} = {fmt(s['result_fraction'])}$.",
        )
    else:
        statement = (
            "A fair coin is flipped three times. Given the first flip is heads, what is the probability of at least two heads in total?"
            f"{_constraint_note(meta['constraint'])}"
        )
        steps = (
            f"First flip heads leaves ${given_n}$ sequences (H··).",
            f"Of those, at least two heads overall in ${both_n}$ (HHT, HHH).",
            f"$P = {both_n}/{given_n} = {fmt(s['result_fraction'])}$.",
        )
    answer = f"$P = {fmt(s['result_fraction'])}$"
    return statement, hints, steps, answer


# --------------------------------------------------------------------------
# FUVEST gaps: descriptive statistics + sampling methods
# --------------------------------------------------------------------------

def _percentile_value(sorted_vals: list[Rational], pct: int) -> Rational:
    n = len(sorted_vals)
    rank = Rational(pct * (n - 1), 100)
    lo = int(rank)
    frac = rank - lo
    if lo + 1 >= n:
        return sorted_vals[-1]
    return sorted_vals[lo] * (1 - frac) + sorted_vals[lo + 1] * frac


def _stats_satisfies(s: dict[str, Any], constraint: str) -> bool:
    if constraint == "none":
        return True
    if s["op"] == "frequency_table":
        total = sum(int(c) for _label, c in s["categories"])
        if constraint == "even_count":
            return total % 2 == 0
        if constraint == "repeated_values":
            counts = [int(c) for _label, c in s["categories"]]
            return len(set(counts)) < len(counts)
        if constraint == "decimal_data":
            idx = int(s["ask_index"])
            return (Rational(s["categories"][idx][1] * 100, total)).q != 1
        return False
    data = s["dataset"]
    if constraint == "even_count":
        return len(data) % 2 == 0
    if constraint == "repeated_values":
        return len(set(data)) < len(data)
    if constraint == "decimal_data":
        return any(Rational(v).q != 1 for v in data)
    return False


_SAMPLING_TEMPLATES: list[tuple[str, str, str]] = [
    ("A researcher numbers all 200 students in a school and draws 20 names at random without replacement to survey habits.",
     "simple random sampling",
     "Every individual has an equal chance of selection by lot — simple random sampling."),
    ("A researcher interviews every 10th person in a long queue of voters exiting a polling station, starting from a random first person.",
     "systematic sampling",
     "Selection at a fixed interval (every 10th) after a random start — systematic sampling."),
    ("To survey a university, the researcher samples proportionally from each year group separately: 10 first-years, 8 second-years and 6 third-years chosen at random within each group.",
     "stratified sampling",
     "Population divided into homogeneous strata (year groups) sampled separately and proportionally — stratified sampling."),
    ("A researcher randomly chooses 4 whole classrooms out of 30 and surveys every student in the chosen classrooms.",
     "cluster sampling",
     "Naturally formed groups (classrooms) are randomly chosen whole — cluster sampling."),
    ("A journalist interviews shoppers who agreed to stop outside one shopping mall on a Saturday afternoon about city transport habits.",
     "convenience sampling",
     "Whoever is accessible/volunteers is asked — convenience (non-probabilistic) sampling, prone to bias."),
]


def _sample_statistics(rng: random.Random, difficulty: int, constraint: str,
                       lens: str | None = None) -> dict[str, Any]:
    for _ in range(1500):
        sampled: dict[str, Any] = {
            "op": lens, "dataset": [], "categories": [], "ask_index": None,
            "scenario_id": None, "method": None,
            "mean": None, "median": None, "modes": [], "range": None,
            "variance": None, "std_coeff": None, "std_core": None,
            "q1": None, "q3": None, "iqr": None,
            "relative_percent": None, "cumulative_count": None,
        }
        if lens == "frequency_table":
            label_sets = [["Apples", "Oranges", "Bananas"],
                          ["Cats", "Dogs", "Birds"],
                          ["Red", "Blue", "Green"]]
            labels = rng.choice(label_sets)
            counts = [rng.randint(2, 15) for _ in labels]
            total = sum(counts)
            idx = rng.randrange(len(labels))
            sampled.update({
                "categories": [[lab, cnt] for lab, cnt in zip(labels, counts)],
                "ask_index": idx,
                "relative_percent": Rational(counts[idx] * 100, total),
                "cumulative_count": sum(counts[:idx + 1]),
            })
            if not _stats_satisfies(sampled, constraint):
                continue
            return sampled
        # dataset-based lenses (measures / quartiles / sampling_method)
        if constraint == "even_count":
            n_vals = rng.choice([6, 8, 10])
        else:
            n_vals = rng.choice([5, 6, 7, 8, 9, 10, 11])
        if constraint == "decimal_data":
            dataset = [Rational(rng.randint(2, 60), 2) for _ in range(n_vals)]
        else:
            hi = 20 if difficulty == 1 else 30
            dataset = [Rational(rng.randint(1, hi)) for _ in range(n_vals)]
            if rng.random() < 0.3:
                dataset = [v / 2 if rng.random() < 0.4 else v for v in dataset]
        if constraint == "repeated_values":
            dataset[-1] = dataset[0]
        sampled["dataset"] = dataset
        if lens == "sampling_method":
            idx = rng.randrange(len(_SAMPLING_TEMPLATES))
            sampled.update({"scenario_id": idx,
                            "method": _SAMPLING_TEMPLATES[idx][1]})
        elif lens == "measures":
            ordered = sorted(dataset)
            mean = sum(dataset) / len(dataset)
            mid = len(dataset) // 2
            median = ordered[mid] if len(dataset) % 2 else (ordered[mid - 1] + ordered[mid]) / 2
            freq: dict[Rational, int] = {}
            for v in dataset:
                freq[v] = freq.get(v, 0) + 1
            max_freq = max(freq.values())
            modes = sorted(v for v, c in freq.items() if c == max_freq) if max_freq > 1 else []
            variance = sum((v - mean) ** 2 for v in dataset) / len(dataset)
            # std dev = sqrt(variance), written coeff*sqrt(core)
            from sympy import sqrt as _sqrt
            std_expr = _sqrt(variance).simplify()
            sampled.update({"mean": mean, "median": median, "modes": modes,
                            "range": max(dataset) - min(dataset),
                            "variance": variance, "std_expr": str(std_expr)})
        elif lens == "quartiles":
            ordered = sorted(dataset)
            sampled.update({"q1": _percentile_value(ordered, 25),
                            "median": _percentile_value(ordered, 50),
                            "q3": _percentile_value(ordered, 75)})
            sampled["iqr"] = sampled["q3"] - sampled["q1"]
        if not _stats_satisfies(sampled, constraint):
            continue
        return sampled
    raise GenerationError(f"could not sample statistics item for constraint {constraint!r}")


def _statistics_parameters(s: dict[str, Any]) -> dict[str, Any]:
    def opt(v):
        return None if v is None else rat_str(v)
    return {
        "op": s["op"],
        "dataset": [rat_str(v) for v in s["dataset"]],
        "categories": [[str(lab), int(cnt)] for lab, cnt in s["categories"]],
        "ask_index": s["ask_index"], "scenario_id": s["scenario_id"],
        "method": s["method"], "mean": opt(s["mean"]), "median": opt(s["median"]),
        "modes": [rat_str(v) for v in s["modes"]], "range": opt(s["range"]),
        "variance": opt(s["variance"]), "std_expr": s.get("std_expr"),
        "q1": opt(s["q1"]), "q3": opt(s["q3"]), "iqr": opt(s["iqr"]),
        "relative_percent": opt(s["relative_percent"]),
        "cumulative_count": s["cumulative_count"],
    }


def _build_stats_measures(s, meta):
    data = s["dataset"]
    ordered = sorted(data)
    data_txt = ", ".join(fmt(v) for v in data)
    sorted_txt = ", ".join(fmt(v) for v in ordered)
    modes_txt = ", ".join(fmt(v) for v in s["modes"]) if s["modes"] else "none (no value repeats)"
    statement = (
        f"For the dataset ${data_txt}$, find the mean, median, mode(s), range, "
        f"population variance and population standard deviation."
        f"{_constraint_note(meta['constraint'])}"
    )
    hints = (
        "Order the data first. Median is the middle value (average of the two middles for even counts); variance averages squared deviations from the mean.",
    )
    steps = (
        f"Sorted data: {sorted_txt}$.",
        f"Mean $= {fmt(s['mean'])}$ (sum ${fmt(sum(data))}$ over ${len(data)}$ values). Median $= {fmt(s['median'])}$; mode(s): {modes_txt}.",
        f"Range $= {fmt(s['range'])}$. Population variance $= {fmt(s['variance'])}$, so standard deviation $= \\sqrt{{{fmt(s['variance'])}}} = {latex(sympify(s['std_expr']))}$.",
    )
    answer = (f"mean ${fmt(s['mean'])}$; median ${fmt(s['median'])}$; mode(s) {modes_txt}; "
              f"range ${fmt(s['range'])}$; variance ${fmt(s['variance'])}$; std. dev. ${latex(sympify(s['std_expr']))}$")
    return statement, hints, steps, answer


def _build_stats_quartiles(s, meta):
    ordered = sorted(s["dataset"])
    data_txt = ", ".join(fmt(v) for v in ordered)
    n_vals = len(ordered)
    ranks = {p: Rational(p * (n_vals - 1), 100) for p in (25, 50, 75)}
    statement = (
        f"For the (sorted) dataset ${data_txt}$, using the percentile position "
        f"$r = p(n-1)/100$ with linear interpolation between neighbouring ranks, "
        f"find $Q_1$, the median, $Q_3$ and the interquartile range $Q_3 - Q_1$."
        f"{_constraint_note(meta['constraint'])}"
    )
    hints = (
        "Position for percentile $p$ is $r = p(n-1)/100$ (0-based from the smallest). Interpolate linearly between the two surrounding sorted values.",
    )
    steps = (
        f"With $n = {n_vals}$: $Q_1$ rank ${fmt(ranks[25])}$, median rank ${fmt(ranks[50])}$, $Q_3$ rank ${fmt(ranks[75])}$.",
        f"Interpolating in the sorted list gives $Q_1 = {fmt(s['q1'])}$, median $= {fmt(s['median'])}$, $Q_3 = {fmt(s['q3'])}$.",
        f"IQR $= Q_3 - Q_1 = {fmt(s['iqr'])}$.",
    )
    answer = f"$Q_1 = {fmt(s['q1'])}$, median ${fmt(s['median'])}$, $Q_3 = {fmt(s['q3'])}$, IQR ${fmt(s['iqr'])}$"
    return statement, hints, steps, answer


def _build_stats_frequency(s, meta):
    total = sum(int(c) for _lab, c in s["categories"])
    idx = int(s["ask_index"])
    label = s["categories"][idx][0]
    table_txt = "; ".join(f"{lab}: {cnt}" for lab, cnt in s["categories"])
    statement = (
        f"A frequency table gives: {table_txt} (total ${total}$). "
        f"Find (a) the relative frequency (as a percentage) of '{label}' and "
        f"(b) the cumulative count up to and including '{label}' (in the order listed)."
        f"{_constraint_note(meta['constraint'])}"
    )
    hints = (
        "Relative frequency is count divided by total (×100 for percent); cumulative count adds counts in order up to the category.",
    )
    steps = (
        f"Total $= {total}$. '{label}' count $= {s['categories'][idx][1]}$: relative frequency $= \\frac{{{s['categories'][idx][1]}}}{{{total}}} \\times 100\\% = {fmt(s['relative_percent'])}\\%$.",
        f"Cumulative count up to '{label}': {' + '.join(str(int(c)) for _l, c in s['categories'][:idx + 1])} = {s['cumulative_count']}$.",
    )
    answer = f"(a) {fmt(s['relative_percent'])}\\% (b) {s['cumulative_count']}"
    return statement, hints, steps, answer


def _build_stats_sampling(s, meta):
    scenario_txt, method, _rationale = _SAMPLING_TEMPLATES[int(s["scenario_id"])]
    data_txt = ", ".join(fmt(v) for v in s["dataset"])
    statement = (
        f"A study is described as follows: \"{scenario_txt}\" The collected sample values were: ${data_txt}$. "
        f"Identify the sampling method (simple random, systematic, stratified, cluster, or convenience)."
        f"{_constraint_note(meta['constraint'])}"
    )
    hints = (
        "Ask: is every individual equally likely to be picked (random), picked every k-th (systematic), picked within subgroups proportionally (stratified), picked in whole groups (cluster), or just whoever is handy (convenience)?",
    )
    steps = (
        f"Key feature: {_rationale}",
    )
    answer = f"{method}"
    return statement, hints, steps, answer


# --------------------------------------------------------------------------
# Fusion: genuine two-concept problems.  Part (b) depends on part (a)'s
# result — neither half is decorative.  Tags record the concepts/blocks.
# --------------------------------------------------------------------------

FUSED_TEMPLATES: dict[str, dict[str, Any]] = {
    "finance_sequences": {"concepts": ["compound interest (annuity)", "geometric series"], "blocks": [0, 0], "primary_block": 0},
    "geometry_trig_area": {"concepts": ["law of cosines", "triangle area via sine"], "blocks": [3, 2], "primary_block": 3},
    "analytic_radical_area": {"concepts": ["distance formula", "simplified radicals", "triangle area from coordinates"], "blocks": [1, 2, 3], "primary_block": 1},
    "counting_probability_urn": {"concepts": ["counting principle", "probability without replacement"], "blocks": [4, 4], "primary_block": 4},
    "statistics_probability": {"concepts": ["relative frequency (statistics)", "probability without replacement"], "blocks": [4, 4], "primary_block": 4},
    "exponents_radicals": {"concepts": ["exponent rules", "radical conversion"], "blocks": [2, 2], "primary_block": 2},
    "logs_exponents_equation": {"concepts": ["exponent product rule", "logarithms"], "blocks": [2, 2], "primary_block": 2},
    "quadratic_analytic_intersection": {"concepts": ["quadratic equations", "line intersection (analytic geometry)"], "blocks": [2, 1], "primary_block": 1},
    "composition_quadratic_equation": {"concepts": ["function composition", "quadratic equations"], "blocks": [2, 2], "primary_block": 2},
    "finance_log_doubling": {"concepts": ["compound interest", "logarithms"], "blocks": [0, 2], "primary_block": 0},
    "similarity_scaling": {"concepts": ["similarity scaling", "solid volume & surface area"], "blocks": [3, 3], "primary_block": 3},
}


def _fused_sample_finance_sequences(rng, difficulty):
    for _ in range(400):
        r = rng.choice([Rational(v) for v in ["1/20", "1/10", "1/5", "1/4", "1/2"]])
        n = rng.randint(2, 6)
        factor = ((1 + r) ** n - 1) / r
        if factor.q > 200_000:
            continue
        deposit = Rational(rng.choice([1, 2, 5, 10, 20]) * factor.q)
        if deposit > 1_000_000:
            continue
        return {"deposit": deposit, "rate": r, "n": n, "fv": deposit * factor, "factor": factor}
    raise GenerationError("finance_sequences sampling failed")


def _fused_sample_geometry_trig_area(rng, difficulty):
    a_side = rng.choice([Rational(v) for v in ["2", "3", "4", "5", "6", "8"]])
    b_side = rng.choice([Rational(v) for v in ["2", "3", "4", "5", "6", "8"]])
    included = rng.choice([60, 120])
    c_sq = a_side ** 2 + b_side ** 2 - a_side * b_side if included == 60 \
        else a_side ** 2 + b_side ** 2 + a_side * b_side
    from sympy import sqrt as _sqrt
    c_expr = _sqrt(c_sq).simplify()
    coeff_out, _s, core = _extract_radical(Rational(1), 2, int(c_sq)) if c_sq.q == 1 else (None, None, None)
    return {"side_a": a_side, "side_b": b_side, "included_angle": included,
            "c_sq": c_sq, "c_coeff": coeff_out, "c_core": core,
            "c_expr": str(c_expr), "area_coeff": a_side * b_side / 4}


def _fused_sample_analytic_radical_area(rng, difficulty):
    for _ in range(400):
        diffs = rng.choice([(3, 4), (6, 8), (5, 12), (1, 1), (2, 3), (4, 3)])
        scale_f = rng.choice([Rational(1), Rational(1), Rational(2), Rational(1, 2)])
        dx, dy = Rational(diffs[0]) * scale_f, Rational(diffs[1]) * scale_f
        a_pt = [Rational(rng.randint(-4, 4)), Rational(rng.randint(-4, 4))]
        b_pt = [a_pt[0] + dx, a_pt[1] + dy]
        c_pt = [a_pt[0] + Rational(rng.randint(-4, 5)), a_pt[1] + Rational(rng.randint(-4, 5))]
        cross = dx * (c_pt[1] - a_pt[1]) - dy * (c_pt[0] - a_pt[0])
        if cross == 0:
            continue
        dist_sq = dx ** 2 + dy ** 2
        # sqrt(p/q) = sqrt(pq)/q, then extract from pq
        pq = int(dist_sq.p * dist_sq.q)
        coeff_out, _s, core = _extract_radical(Rational(1, int(dist_sq.q)), 2, pq)
        return {"point_a": a_pt, "point_b": b_pt, "point_c": c_pt,
                "dist_sq": dist_sq, "dist_coeff": coeff_out, "dist_core": core,
                "triangle_area": abs(cross) / 2}
    raise GenerationError("analytic_radical_area sampling failed")


def _fused_sample_counting_probability_urn(rng, difficulty):
    counts = [["red", rng.randint(2, 6)], ["blue", rng.randint(2, 6)]]
    total_balls = sum(c for _lab, c in counts)
    idx = rng.randrange(2)
    c_count = counts[idx][1]
    return {"urn_counts": counts, "event_index": idx,
            "total_ordered": total_balls * (total_balls - 1),
            "fav_ordered": c_count * (c_count - 1),
            "prob_both": Rational(c_count * (c_count - 1), total_balls * (total_balls - 1))}


def _fused_sample_statistics_probability(rng, difficulty):
    labels = rng.choice([["Apples", "Oranges", "Bananas"], ["Cats", "Dogs", "Birds"]])
    counts = [[lab, rng.randint(3, 15)] for lab in labels]
    total = sum(c for _lab, c in counts)
    idx = rng.randrange(len(counts))
    c_count = counts[idx][1]
    return {"categories": counts, "cat_index": idx, "total_count": total,
            "rel_freq": Rational(c_count, total),
            "prob_two": Rational(c_count * (c_count - 1), total * (total - 1))}


def _fused_sample_exponents_radicals(rng, difficulty):
    for _ in range(600):
        prime = rng.choice([2, 3, 5])
        n_root = rng.choice([2, 3])
        a_exp = Rational(rng.randint(-2, 4))
        b_exp = rng.randint(1, 2 * n_root)
        c_exp = Rational(rng.randint(0, 3))
        total_exp = a_exp + Rational(b_exp, n_root) - c_exp
        if total_exp == 0 or total_exp.q > 3 or abs(total_exp) > 6:
            continue
        if a_exp == 0 and c_exp == 0:
            continue
        eval_value = Rational(prime) ** total_exp if total_exp.q == 1 else None
        return {"prime_base": prime, "exp_a": a_exp, "rad_n": n_root,
                "rad_b": b_exp, "exp_c": c_exp, "total_exp": total_exp,
                "eval_value": eval_value}
    raise GenerationError("exponents_radicals sampling failed")


def _fused_sample_logs_exponents_equation(rng, difficulty):
    pairs = [(2, 2), (2, 4), (3, 3), (2, 8), (4, 4), (5, 5), (2, 16), (4, 8)]
    base_a, base_b = rng.choice(pairs)
    combined = base_a * base_b
    x_choices = [Rational(v) for v in ["-2", "-1", "1", "2", "3"]]
    if combined in (9, 16, 25) and difficulty >= 2:
        x_choices += [Rational(1, 2), Rational(3, 2), Rational(-1, 2)]
    x0 = rng.choice(x_choices)
    target_c = Rational(combined) ** x0
    return {"base_a": base_a, "base_b": base_b, "combined_base": combined,
            "target_c": target_c, "solution_x0": x0}


def _fused_sample_quadratic_analytic(rng, difficulty):
    a_lead = rng.choice([Rational(v) for v in ["1", "-1", "2", "-2", "1/2"]])
    h_vert = Rational(rng.randint(-2, 3))
    k_vert = Rational(rng.randint(-3, 4))
    x1, x2 = sorted(rng.sample(range(-3, 5), 2))
    x1r, x2r = Rational(x1), Rational(x2)
    y1 = a_lead * (x1r - h_vert) ** 2 + k_vert
    y2 = a_lead * (x2r - h_vert) ** 2 + k_vert
    slope = (y2 - y1) / (x2r - x1r)
    intercept = y1 - slope * x1r
    return {"parabola_a": a_lead, "parabola_h": h_vert, "parabola_k": k_vert,
            "x1": x1r, "x2": x2r, "y1": y1, "y2": y2,
            "line_slope": slope, "line_intercept": intercept}


def _fused_sample_composition_quadratic(rng, difficulty):
    for _ in range(400):
        m_in = rng.choice([Rational(v) for v in ["-2", "-1", "1", "2", "3"]])
        c_in = Rational(rng.randint(-3, 3))
        c_out = rng.choice([Rational(v) for v in ["-2", "-1", "0", "1", "2"]])
        x0 = Rational(rng.randint(-3, 4))
        inner0 = m_in * x0 + c_in
        y_val = inner0 ** 2 + c_out
        other = (-inner0 - c_in) / m_in
        solutions = sorted({x0, other})
        return {"outer_c": c_out, "inner_m": m_in, "inner_c": c_in,
                "solution_x0": x0, "comp_y": y_val, "inner0": inner0,
                "solutions": solutions}
    raise GenerationError("composition_quadratic_equation sampling failed")


def _fused_sample_finance_log_doubling(rng, difficulty):
    r = rng.choice([Rational(v) for v in ["1/10", "1/5", "1/4", "1/2", "1"]])
    principal = Rational(rng.choice([100, 200, 500, 1000]))
    from sympy import log as _log
    t_expr = (_log(2) / _log(1 + r)).simplify()
    return {"principal": principal, "rate": r, "growth_factor": 1 + r,
            "doubling_expr": str(t_expr), "doubling_approx": float(t_expr.evalf())}


def _fused_sample_similarity_scaling(rng, difficulty):
    kind = rng.choice(["rectangular_prism", "cylinder", "cone", "sphere"])
    if kind == "rectangular_prism":
        dims = {"a": Rational(rng.randint(2, 6)), "b": Rational(rng.randint(2, 6)),
                "c": Rational(rng.randint(2, 6))}
    elif kind == "cylinder":
        dims = {"r": Rational(rng.randint(2, 6)), "h": Rational(rng.randint(2, 8))}
    elif kind == "cone":
        triple = rng.choice([(3, 4, 5), (6, 8, 10)])
        dims = {"r": Rational(triple[0]), "h": Rational(triple[1]), "l": Rational(triple[2])}
    else:
        dims = {"r": Rational(rng.randint(2, 6))}
    scale_k = rng.choice([Rational(2), Rational(3), Rational(1, 2), Rational(3, 2)])
    sampled = {"kind": kind, "dims": dims, "scale_k": scale_k}
    typ, vol = _solid_volume_coeff(sampled)
    if typ == "pi":
        sampled["orig_coeff_pi"] = vol
        sampled["new_coeff_pi"] = vol * scale_k ** 3
    else:
        sampled["orig_volume"] = vol
        sampled["new_volume"] = vol * scale_k ** 3
    return sampled


_FUSED_SAMPLERS = {
    "finance_sequences": _fused_sample_finance_sequences,
    "geometry_trig_area": _fused_sample_geometry_trig_area,
    "analytic_radical_area": _fused_sample_analytic_radical_area,
    "counting_probability_urn": _fused_sample_counting_probability_urn,
    "statistics_probability": _fused_sample_statistics_probability,
    "exponents_radicals": _fused_sample_exponents_radicals,
    "logs_exponents_equation": _fused_sample_logs_exponents_equation,
    "quadratic_analytic_intersection": _fused_sample_quadratic_analytic,
    "composition_quadratic_equation": _fused_sample_composition_quadratic,
    "finance_log_doubling": _fused_sample_finance_log_doubling,
    "similarity_scaling": _fused_sample_similarity_scaling,
}


def _sample_fused(rng: random.Random, difficulty: int, constraint: str,
                  lens: str | None = None) -> dict[str, Any]:
    meta = FUSED_TEMPLATES[lens]
    sampled = _FUSED_SAMPLERS[lens](rng, difficulty)
    sampled.update({"concepts": list(meta["concepts"]),
                    "blocks": list(meta["blocks"]),
                    "primary_block": int(meta["primary_block"])})
    return sampled


_FUSED_FIELDS = [
    "deposit", "rate", "n", "fv", "factor", "side_a", "side_b",
    "included_angle", "c_sq", "c_coeff", "c_core", "c_expr", "area_coeff",
    "point_a", "point_b", "point_c", "dist_sq", "dist_coeff", "dist_core",
    "triangle_area", "urn_counts", "event_index", "total_ordered",
    "fav_ordered", "prob_both", "categories", "cat_index", "total_count",
    "rel_freq", "prob_two", "prime_base", "exp_a", "rad_n", "rad_b", "exp_c",
    "total_exp", "eval_value", "base_a", "base_b", "combined_base",
    "target_c", "solution_x0", "parabola_a", "parabola_h", "parabola_k",
    "x1", "x2", "y1", "y2", "line_slope", "line_intercept", "outer_c",
    "inner_m", "inner_c", "comp_y", "inner0", "solutions", "principal", "growth_factor",
    "doubling_expr", "doubling_approx",
    "kind", "dims", "scale_k", "orig_volume", "orig_coeff_pi",
    "new_volume", "new_coeff_pi",
]


def _fused_parameters(s: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for field in _FUSED_FIELDS:
        value = s.get(field)
        if value is None:
            out[field] = None
        elif field in ("point_a", "point_b", "point_c"):
            out[field] = [rat_str(value[0]), rat_str(value[1])]
        elif field == "dims":
            out[field] = {kk: rat_str(vv) for kk, vv in value.items()}
        elif field in ("urn_counts", "categories"):
            out[field] = [[str(c[0]), int(c[1])] for c in value]
        elif isinstance(value, list):
            out[field] = [rat_str(v) for v in value]
        elif isinstance(value, Rational):
            out[field] = rat_str(value)
        elif field == "doubling_approx":
            out[field] = float(value)
        else:
            out[field] = value
    out["concepts"] = list(s["concepts"])
    out["blocks"] = list(s["blocks"])
    out["primary_block"] = int(s["primary_block"])
    return out


def _build_fused_finance_sequences(s, meta):
    lang = meta.get("lang", "en")
    deposit, r, n = s["deposit"], s["rate"], int(s["n"])
    statement = (
        _tr(lang,
            f"At the end of each period a deposit of ${fmt(deposit)}$ is made into an account earning "
            f"{_pct(r)} per period, compounded. (a) Show that the grown values of the deposits form a "
            f"geometric progression and give its ratio. (b) Find the value of the account just after the "
            f"{n}-th deposit (geometric series sum).",
            f"No final de cada período, um depósito de ${fmt(deposit)}$ é feito em uma conta que rende "
            f"{_pct(r)} por período, a juros compostos. (a) Mostre que os valores acumulados dos depósitos "
            f"formam uma progressão geométrica e indique sua razão. (b) Determine o saldo da conta logo após "
            f"o {n}-º depósito (soma de uma série geométrica).",
            f"Al final de cada período se hace un depósito de ${fmt(deposit)}$ en una cuenta que rinde "
            f"{_pct(r)} por período, con interés compuesto. (a) Muestre que los valores acumulados de los "
            f"depósitos forman una progresión geométrica e indique su razón. (b) Halle el saldo de la cuenta "
            f"justo después del depósito n.º {n} (suma de una serie geométrica).")
        + _constraint_note(meta['constraint'])
    )
    hints = (
        _tr(lang,
            "A deposit made $k$ periods before the end has grown by $(1+i)^k$ — read the grown deposits as a GP.",
            "Um depósito feito $k$ períodos antes do fim cresceu por $(1+i)^k$ — leia os depósitos acumulados como uma PG.",
            "Un depósito hecho $k$ períodos antes del final ha crecido por $(1+i)^k$ — lea los depósitos acumulados como una PG."),
        _tr(lang,
            "Sum the GP with $S_n = D\\frac{(1+i)^n - 1}{i}$-style closed form (first term, ratio, number of terms).",
            "Some a PG com a forma fechada $S_n = D\\frac{(1+i)^n - 1}{i}$ (primeiro termo, razão e número de termos).",
            "Sume la PG con la forma cerrada $S_n = D\\frac{(1+i)^n - 1}{i}$ (primer término, razón y número de términos)."),
    )
    steps = (
        _tr(lang,
            f"(a) Grown deposits: ${fmt(deposit)}(1+i)^{{{n-1}}}, \\dots, {fmt(deposit)}(1+i), {fmt(deposit)}$ — geometric with ratio $(1+i) = {fmt(1 + r)}$.",
            f"(a) Depósitos acumulados: ${fmt(deposit)}(1+i)^{{{n-1}}}, \\dots, {fmt(deposit)}(1+i), {fmt(deposit)}$ — progressão geométrica de razão $(1+i) = {fmt(1 + r)}$.",
            f"(a) Depósitos acumulados: ${fmt(deposit)}(1+i)^{{{n-1}}}, \\dots, {fmt(deposit)}(1+i), {fmt(deposit)}$ — progresión geométrica de razón $(1+i) = {fmt(1 + r)}$."),
        _tr(lang,
            f"(b) GP sum with first term ${fmt(deposit)}$, ratio ${fmt(1 + r)}$, {n} terms: $FV = {fmt(deposit)} \\cdot \\frac{{({fmt(1 + r)})^{{{n}}} - 1}}{{{fmt(r)}}} = {fmt(s['fv'])}$.",
            f"(b) Soma da PG com primeiro termo ${fmt(deposit)}$, razão ${fmt(1 + r)}$, {n} termos: $FV = {fmt(deposit)} \\cdot \\frac{{({fmt(1 + r)})^{{{n}}} - 1}}{{{fmt(r)}}} = {fmt(s['fv'])}$.",
            f"(b) Suma de la PG con primer término ${fmt(deposit)}$, razón ${fmt(1 + r)}$, {n} términos: $FV = {fmt(deposit)} \\cdot \\frac{{({fmt(1 + r)})^{{{n}}} - 1}}{{{fmt(r)}}} = {fmt(s['fv'])}$."),
    )
    answer = _tr(lang,
                 f"(a) ratio ${fmt(1 + r)}$; (b) $FV = {fmt(s['fv'])}$",
                 f"(a) razão ${fmt(1 + r)}$; (b) $FV = {fmt(s['fv'])}$",
                 f"(a) razón ${fmt(1 + r)}$; (b) $FV = {fmt(s['fv'])}$")
    return statement, hints, steps, answer


def _build_fused_geometry_trig_area(s, meta):
    lang = meta.get("lang", "en")
    c_txt = _radical_abs_latex(s["c_coeff"], 2, s["c_core"]) if s["c_core"] is not None \
        else latex(sympify(s["c_expr"]))
    statement = (
        _tr(lang,
            f"A triangle has sides ${fmt(s['side_a'])}$ and ${fmt(s['side_b'])}$ with included angle "
            f"${int(s['included_angle'])}^\\circ$. (a) Find the third side (law of cosines, exact simplified form). "
            f"(b) Find the triangle's area (sine formula, exact form).",
            f"Um triângulo tem lados ${fmt(s['side_a'])}$ e ${fmt(s['side_b'])}$ com ângulo incluído de "
            f"${int(s['included_angle'])}^\\circ$. (a) Determine o terceiro lado (lei dos cossenos, forma exata simplificada). "
            f"(b) Determine a área do triângulo (fórmula do seno, forma exata).",
            f"Un triángulo tiene lados ${fmt(s['side_a'])}$ y ${fmt(s['side_b'])}$ con ángulo incluido de "
            f"${int(s['included_angle'])}^\\circ$. (a) Halle el tercer lado (ley de cosenos, forma exacta simplificada). "
            f"(b) Halle el área del triángulo (fórmula del seno, forma exacta).")
        + _constraint_note(meta['constraint'])
    )
    hints = (
        _tr(lang,
            "Part (a) is the law of cosines with $\\cos 60^\\circ = 1/2$ / $\\cos 120^\\circ = -1/2$; part (b) is $\\frac{1}{2}ab\\sin C$ with $\\sin 60^\\circ = \\sin 120^\\circ = \\frac{\\sqrt3}{2}$.",
            "A parte (a) é a lei dos cossenos com $\\cos 60^\\circ = 1/2$ / $\\cos 120^\\circ = -1/2$; a parte (b) é $\\frac{1}{2}ab\\sin C$ com $\\sin 60^\\circ = \\sin 120^\\circ = \\frac{\\sqrt3}{2}$.",
            "La parte (a) es la ley de cosenos con $\\cos 60^\\circ = 1/2$ / $\\cos 120^\\circ = -1/2$; la parte (b) es $\\frac{1}{2}ab\\sin C$ con $\\sin 60^\\circ = \\sin 120^\\circ = \\frac{\\sqrt3}{2}$."),
    )
    steps = (
        f"(a) $c^2 = {fmt(s['side_a'])}^2 + {fmt(s['side_b'])}^2 - 2({fmt(s['side_a'])})({fmt(s['side_b'])})\\cos({int(s['included_angle'])}^\\circ) = {fmt(s['c_sq'])}$, so $c = {c_txt}$."
        if lang == "en" else
        _tr(lang,
            "",
            f"(a) $c^2 = {fmt(s['side_a'])}^2 + {fmt(s['side_b'])}^2 - 2({fmt(s['side_a'])})({fmt(s['side_b'])})\\cos({int(s['included_angle'])}^\\circ) = {fmt(s['c_sq'])}$, logo $c = {c_txt}$.",
            f"(a) $c^2 = {fmt(s['side_a'])}^2 + {fmt(s['side_b'])}^2 - 2({fmt(s['side_a'])})({fmt(s['side_b'])})\\cos({int(s['included_angle'])}^\\circ) = {fmt(s['c_sq'])}$, luego $c = {c_txt}$."),
        _tr(lang,
            f"(b) Area $= \\frac{{1}}{{2}}ab\\sin C = \\frac{{1}}{{2}}({fmt(s['side_a'])})({fmt(s['side_b'])}) \\cdot \\frac{{\\sqrt3}}{{2}} = {_radical_abs_latex(s['area_coeff'], 2, 3)}$.",
            f"(b) Área $= \\frac{{1}}{{2}}ab\\sin C = \\frac{{1}}{{2}}({fmt(s['side_a'])})({fmt(s['side_b'])}) \\cdot \\frac{{\\sqrt3}}{{2}} = {_radical_abs_latex(s['area_coeff'], 2, 3)}$.",
            f"(b) Área $= \\frac{{1}}{{2}}ab\\sin C = \\frac{{1}}{{2}}({fmt(s['side_a'])})({fmt(s['side_b'])}) \\cdot \\frac{{\\sqrt3}}{{2}} = {_radical_abs_latex(s['area_coeff'], 2, 3)}$."),
    )
    answer = f"(a) $c = {c_txt}$; (b) $A = {_radical_abs_latex(s['area_coeff'], 2, 3)}$"
    return statement, hints, steps, answer


def _build_fused_analytic_radical_area(s, meta):
    lang = meta.get("lang", "en")
    a_pt, b_pt, c_pt = s["point_a"], s["point_b"], s["point_c"]
    statement = (
        _tr(lang,
            f"Points $A = {_pt_latex(a_pt)}$, $B = {_pt_latex(b_pt)}$ and $C = {_pt_latex(c_pt)}$ form a triangle. "
            f"(a) Find the distance $AB$ in simplified radical form. (b) Find the area of triangle $ABC$ (coordinate/determinant method).",
            f"Os pontos $A = {_pt_latex(a_pt)}$, $B = {_pt_latex(b_pt)}$ e $C = {_pt_latex(c_pt)}$ formam um triângulo. "
            f"(a) Determine a distância $AB$ na forma radical simplificada. (b) Determine a área do triângulo $ABC$ (método das coordenadas/determinante).",
            f"Los puntos $A = {_pt_latex(a_pt)}$, $B = {_pt_latex(b_pt)}$ y $C = {_pt_latex(c_pt)}$ forman un triángulo. "
            f"(a) Halle la distancia $AB$ en forma radical simplificada. (b) Halle el área del triángulo $ABC$ (método de coordenadas/determinante).")
        + _constraint_note(meta['constraint'])
    )
    hints = (
        _tr(lang,
            " (a) Pythagoras on coordinate differences, then extract perfect squares from the radicand. (b) Shoelace/determinant: area $= \\frac{1}{2}|(B-A)\\times(C-A)|$.",
            "(a) Pitágoras nas diferenças de coordenadas, depois extraia os quadrados perfeitos do radicando. (b) Shoelace/determinante: área $= \\frac{1}{2}|(B-A)\\times(C-A)|$.",
            "(a) Pitágoras en las diferencias de coordenadas y extracción de cuadrados perfectos del radicando. (b) Shoelace/determinante: área $= \\frac{1}{2}|(B-A)\\times(C-A)|$."),
    )
    cross = (b_pt[0] - a_pt[0]) * (c_pt[1] - a_pt[1]) - (b_pt[1] - a_pt[1]) * (c_pt[0] - a_pt[0])
    steps = (
        f"(a) $\\Delta x = {fmt(b_pt[0] - a_pt[0])}$, $\\Delta y = {fmt(b_pt[1] - a_pt[1])}$: $AB = \\sqrt{{{fmt(s['dist_sq'])}}} = {_radical_abs_latex(s['dist_coeff'], 2, s['dist_core'])}$.",
        _tr(lang,
            f"(b) Determinant $(B-A)\\times(C-A) = {fmt(cross)}$: area $= \\frac{{1}}{{2}}|{fmt(cross)}| = {fmt(s['triangle_area'])}$.",
            f"(b) Determinante $(B-A)\\times(C-A) = {fmt(cross)}$: área $= \\frac{{1}}{{2}}|{fmt(cross)}| = {fmt(s['triangle_area'])}$.",
            f"(b) Determinante $(B-A)\\times(C-A) = {fmt(cross)}$: área $= \\frac{{1}}{{2}}|{fmt(cross)}| = {fmt(s['triangle_area'])}$."),
    )
    answer = _tr(lang,
                 f"(a) $AB = {_radical_abs_latex(s['dist_coeff'], 2, s['dist_core'])}$; (b) area ${fmt(s['triangle_area'])}$",
                 f"(a) $AB = {_radical_abs_latex(s['dist_coeff'], 2, s['dist_core'])}$; (b) área ${fmt(s['triangle_area'])}$",
                 f"(a) $AB = {_radical_abs_latex(s['dist_coeff'], 2, s['dist_core'])}$; (b) área ${fmt(s['triangle_area'])}$")
    return statement, hints, steps, answer


def _build_fused_counting_probability_urn(s, meta):
    lang = meta.get("lang", "en")
    counts = s["urn_counts"]
    color_en = counts[int(s["event_index"])][0]
    adj = {"red": ("red", "vermelhas", "rojas"), "blue": ("blue", "azuis", "azules"),
           "green": ("green", "verdes", "verdes"), "yellow": ("yellow", "amarelas", "amarillas")}
    idx_lang = {"en": 0, "pt": 1, "es": 2}[lang if lang in ("pt", "es") else "en"]
    def _adj(label):
        return adj.get(label, (label, label, label))[idx_lang]
    color = _adj(color_en)
    if lang == "pt":
        urn_txt = ", ".join(f"${cnt}$ bolas {adj.get(lab, (lab, lab, lab))[1]}" for lab, cnt in counts)
    elif lang == "es":
        urn_txt = ", ".join(f"${cnt}$ bolas {adj.get(lab, (lab, lab, lab))[2]}" for lab, cnt in counts)
    else:
        urn_txt = ", ".join(f"${cnt}$ {lab}" for lab, cnt in counts)
    statement = (
        _tr(lang,
            f"An urn contains {urn_txt} balls. Two balls are drawn in order without replacement. "
            f"(a) Using the counting principle, count the ordered outcomes in total and those with both balls {color}. "
            f"(b) Hence find the probability both balls are {color}.",
            f"Uma urna contém {urn_txt} bolas. Duas bolas são sorteadas em ordem, sem reposição. "
            f"(a) Usando o princípio da contagem, conte os resultados ordenados possíveis no total e aqueles com as duas bolas {color}. "
            f"(b) Portanto, determine a probabilidade de as duas bolas serem {color}.",
            f"Una urna contiene {urn_txt} bolas. Se extraen dos bolas en orden, sin reposición. "
            f"(a) Usando el principio de conteo, cuente los resultados ordenados posibles en total y los que tienen ambas bolas {color}. "
            f"(b) Por lo tanto, halle la probabilidad de que ambas bolas sean {color}.")
        + _constraint_note(meta['constraint'])
    )
    hints = (
        _tr(lang,
            "Ordered draws without replacement: $N(N-1)$ total pairs; favourable colour pairs multiply the same way. Probability is favourable/total.",
            "Sorteios ordenados sem reposição: $N(N-1)$ pares no total; pares favoráveis da cor multiplicam da mesma forma. Probabilidade é favoráveis/total.",
            "Extracciones ordenadas sin reposición: $N(N-1)$ pares en total; los pares favorables del color se multiplican igual. La probabilidad es favorables/total."),
    )
    total_balls = sum(c for _l, c in counts)
    fav_c = counts[int(s['event_index'])][1]
    step_a_en = f"Total ordered pairs: ${total_balls} \\times {total_balls - 1} = {s['total_ordered']}$; both-{color_en} pairs: ${fav_c} \\times {fav_c - 1} = {s['fav_ordered']}$."
    step_a_pt = f"Pares ordenados no total: ${total_balls} \\times {total_balls - 1} = {s['total_ordered']}$; pares com as duas bolas {color}: ${fav_c} \\times {fav_c - 1} = {s['fav_ordered']}$."
    step_a_es = f"Pares ordenados en total: ${total_balls} \\times {total_balls - 1} = {s['total_ordered']}$; pares con ambas bolas {color}: ${fav_c} \\times {fav_c - 1} = {s['fav_ordered']}$."
    steps = (
        f"(a) {_tr(lang, step_a_en, step_a_pt, step_a_es)}",
        f"(b) $P = \\frac{{{s['fav_ordered']}}}{{{s['total_ordered']}}} = {fmt(s['prob_both'])}$.",
    )
    answer = _tr(lang,
                 f"(a) favourable {s['fav_ordered']} of {s['total_ordered']}; (b) $P = {fmt(s['prob_both'])}$",
                 f"(a) favoráveis {s['fav_ordered']} de {s['total_ordered']}; (b) $P = {fmt(s['prob_both'])}$",
                 f"(a) favorables {s['fav_ordered']} de {s['total_ordered']}; (b) $P = {fmt(s['prob_both'])}$")
    return statement, hints, steps, answer


def _build_fused_statistics_probability(s, meta):
    lang = meta.get("lang", "en")
    cats = s["categories"]
    idx = int(s["cat_index"])
    label_en = cats[idx][0]
    label_map = {"Apples": ("Apples", "Maçãs", "Manzanas"), "Oranges": ("Oranges", "Laranjas", "Naranjas"),
                 "Bananas": ("Bananas", "Bananas", "Bananas"), "Cats": ("Cats", "Gatos", "Gatos"),
                 "Dogs": ("Dogs", "Cachorros", "Perros"), "Birds": ("Birds", "Pássaros", "Pájaros")}
    idx_lang = {"en": 0, "pt": 1, "es": 2}[lang if lang in ("pt", "es") else "en"]
    def _lab(lab):
        return label_map.get(lab, (lab, lab, lab))[idx_lang]
    label = _lab(label_en)
    table_txt = "; ".join(f"{_lab(lab)}: {cnt}" for lab, cnt in cats)
    statement = (
        _tr(lang,
            f"A population is summarised by the frequency table — {table_txt} (total ${s['total_count']}$). "
            f"(a) Find the relative frequency of '{label}'. (b) Two distinct individuals are chosen at random "
            f"without replacement; find the probability both are '{label}'.",
            f"Uma população é resumida pela tabela de frequências — {table_txt} (total ${s['total_count']}$). "
            f"(a) Determine a frequência relativa de '{label}'. (b) Dois indivíduos distintos são escolhidos ao acaso "
            f"sem reposição; determine a probabilidade de ambos serem '{label}'.",
            f"Una población se resume en la tabla de frecuencias — {table_txt} (total ${s['total_count']}$). "
            f"(a) Halle la frecuencia relativa de '{label}'. (b) Se eligen dos individuos distintos al azar "
            f"sin reposición; halle la probabilidad de que ambos sean '{label}'.")
        + _constraint_note(meta['constraint'])
    )
    hints = (
        _tr(lang,
            "Relative frequency is count/total. For (b), multiply sequentially: first draw from the table, second draw from the remaining count/total−1.",
            "Frequência relativa é contagem/total. Para (b), multiplique sequencialmente: primeiro sorteio da tabela, segundo sorteio da contagem restante/total−1.",
            "La frecuencia relativa es conteo/total. Para (b), multiplique secuencialmente: primera extracción de la tabla, segunda extracción del conteo restante/total−1."),
    )
    steps = (
        f"(a) $\\frac{{{cats[idx][1]}}}{{{s['total_count']}}} = {fmt(s['rel_freq'])}$.",
        f"(b) $P = \\frac{{{cats[idx][1]}}}{{{s['total_count']}}} \\cdot \\frac{{{cats[idx][1] - 1}}}{{{s['total_count'] - 1}}} = {fmt(s['prob_two'])}$.",
    )
    answer = f"(a) {fmt(s['rel_freq'])}; (b) $P = {fmt(s['prob_two'])}$"
    return statement, hints, steps, answer


def _build_fused_exponents_radicals(s, meta):
    lang = meta.get("lang", "en")
    p_base, n_root = int(s["prime_base"]), int(s["rad_n"])
    a_exp, c_exp = Rational(s["exp_a"]), Rational(s["exp_c"])
    root_sym = f"\\sqrt{{{p_base}^{{{int(s['rad_b'])}}}}}" if n_root == 2 else f"\\sqrt[3]{{{p_base}^{{{int(s['rad_b'])}}}}}"
    expr_parts = []
    if a_exp != 0:
        expr_parts.append(f"{p_base}^{{{fmt(a_exp)}}}")
    expr_parts.append(root_sym)
    if c_exp != 0:
        expr_s = " \\cdot ".join(expr_parts) + f" \\cdot {p_base}^{{{fmt(-c_exp)}}}"
    else:
        expr_s = " \\cdot ".join(expr_parts)
    statement = (
        _tr(lang,
            f"Simplify ${expr_s}$: (a) rewrite the radical with a fractional exponent, "
            f"(b) combine into a single power of ${p_base}$, and (c) evaluate it if the exponent is an integer.",
            f"Simplifique ${expr_s}$: (a) reescreva o radical com expoente fracionário, "
            f"(b) combine em uma única potência de ${p_base}$, e (c) avalie se o expoente for inteiro.",
            f"Simplifique ${expr_s}$: (a) reescriba el radical con exponente fraccionario, "
            f"(b) combínelo en una sola potencia de ${p_base}$, y (c) evalúelo si el exponente es entero.")
        + _constraint_note(meta['constraint'])
    )
    hints = (
        _tr(lang,
            f"Radical-to-exponent: $\\sqrt[{n_root}]{{x}} = x^{{1/{n_root}}}$ — so $\\sqrt[{n_root}]{{{p_base}^{{{int(s['rad_b'])}}}}} = {p_base}^{{{fmt(Rational(int(s['rad_b']), n_root))}}}$; then add exponents over the same base.",
            f"Radical para expoente: $\\sqrt[{n_root}]{{x}} = x^{{1/{n_root}}}$ — logo $\\sqrt[{n_root}]{{{p_base}^{{{int(s['rad_b'])}}}}} = {p_base}^{{{fmt(Rational(int(s['rad_b']), n_root))}}}$; depois some os expoentes de mesma base.",
            f"Radical a exponente: $\\sqrt[{n_root}]{{x}} = x^{{1/{n_root}}}$ — luego $\\sqrt[{n_root}]{{{p_base}^{{{int(s['rad_b'])}}}}} = {p_base}^{{{fmt(Rational(int(s['rad_b']), n_root))}}}$; después sume los exponentes de la misma base."),
    )
    steps = (
        f"(a) $\\sqrt[{n_root}]{{{p_base}^{{{int(s['rad_b'])}}}}} = {p_base}^{{{fmt(Rational(int(s['rad_b']), n_root))}}}$.",
        _tr(lang,
            f"(b) Add exponents for base ${p_base}$: ${fmt(a_exp)} + {fmt(Rational(int(s['rad_b']), n_root))} - {fmt(c_exp)} = {fmt(s['total_exp'])}$, giving ${p_base}^{{{fmt(s['total_exp'])}}}$.",
            f"(b) Some os expoentes para a base ${p_base}$: ${fmt(a_exp)} + {fmt(Rational(int(s['rad_b']), n_root))} - {fmt(c_exp)} = {fmt(s['total_exp'])}$, resultando em ${p_base}^{{{fmt(s['total_exp'])}}}$.",
            f"(b) Sume los exponentes para la base ${p_base}$: ${fmt(a_exp)} + {fmt(Rational(int(s['rad_b']), n_root))} - {fmt(c_exp)} = {fmt(s['total_exp'])}$, dando ${p_base}^{{{fmt(s['total_exp'])}}}$."),
    )
    if s["eval_value"] is not None:
        steps += (_tr(lang,
                      f"(c) Integer exponent: ${p_base}^{{{fmt(s['total_exp'])}}} = {fmt(s['eval_value'])}$.",
                      f"(c) Expoente inteiro: ${p_base}^{{{fmt(s['total_exp'])}}} = {fmt(s['eval_value'])}$.",
                      f"(c) Exponente entero: ${p_base}^{{{fmt(s['total_exp'])}}} = {fmt(s['eval_value'])}$."),)
        answer = f"${p_base}^{{{fmt(s['total_exp'])}}} = {fmt(s['eval_value'])}$"
    else:
        steps += (_tr(lang,
                      "(c) The exponent is fractional, so the single-power form above is the final answer.",
                      "(c) O expoente é fracionário, logo a forma de potência única acima é a resposta final.",
                      "(c) El exponente es fraccionario, luego la forma de potencia única anterior es la respuesta final."),)
        answer = f"${p_base}^{{{fmt(s['total_exp'])}}}$"
    return statement, hints, steps, answer


def _build_fused_logs_exponents_equation(s, meta):
    lang = meta.get("lang", "en")
    a_b, b_b, combined = int(s["base_a"]), int(s["base_b"]), int(s["combined_base"])
    statement = (
        _tr(lang,
            f"Solve ${a_b}^x \\cdot {b_b}^x = {fmt(s['target_c'])}$ for $x$: "
            f"(a) combine the bases using the exponent product rule, (b) solve the resulting exponential equation with logarithms.",
            f"Resolva ${a_b}^x \\cdot {b_b}^x = {fmt(s['target_c'])}$ para $x$: "
            f"(a) combine as bases usando a regra do produto de expoentes, (b) resolva a equação exponencial resultante com logaritmos.",
            f"Resuelva ${a_b}^x \\cdot {b_b}^x = {fmt(s['target_c'])}$ para $x$: "
            f"(a) combine las bases usando la regla del producto de exponentes, (b) resuelva la ecuación exponencial resultante con logaritmos.")
        + _constraint_note(meta['constraint'])
    )
    hints = (
        _tr(lang,
            f"Product rule in reverse: ${a_b}^x \\cdot {b_b}^x = ({a_b} \\cdot {b_b})^x = {combined}^x$.",
            f"Regra do produto ao contrário: ${a_b}^x \\cdot {b_b}^x = ({a_b} \\cdot {b_b})^x = {combined}^x$.",
            f"Regla del producto al revés: ${a_b}^x \\cdot {b_b}^x = ({a_b} \\cdot {b_b})^x = {combined}^x$."),
        _tr(lang,
            f"Then $x = \\log_{{{combined}}}({fmt(s['target_c'])})$ — recognise the perfect power.",
            f"Então $x = \\log_{{{combined}}}({fmt(s['target_c'])})$ — reconheça a potência perfeita.",
            f"Entonces $x = \\log_{{{combined}}}({fmt(s['target_c'])})$ — reconozca la potencia perfecta."),
    )
    steps = (
        f"(a) ${a_b}^x \\cdot {b_b}^x = ({a_b} \\cdot {b_b})^x = {combined}^x$.",
        _tr(lang,
            f"(b) ${combined}^x = {fmt(s['target_c'])} = {combined}^{{{fmt(s['solution_x0'])}}}$ (recognise the power), so by injectivity of the exponential (equivalently $\\log_{{{combined}}}$), $x = {fmt(s['solution_x0'])}$.",
            f"(b) ${combined}^x = {fmt(s['target_c'])} = {combined}^{{{fmt(s['solution_x0'])}}}$ (reconheça a potência), logo pela injetividade da exponencial (equivalentemente $\\log_{{{combined}}}$), $x = {fmt(s['solution_x0'])}$.",
            f"(b) ${combined}^x = {fmt(s['target_c'])} = {combined}^{{{fmt(s['solution_x0'])}}}$ (reconozca la potencia), luego por la inyectividad de la exponencial (equivalentemente $\\log_{{{combined}}}$), $x = {fmt(s['solution_x0'])}$."),
    )
    answer = f"$x = {fmt(s['solution_x0'])}$"
    return statement, hints, steps, answer


def _build_fused_quadratic_analytic(s, meta):
    lang = meta.get("lang", "en")
    a_lead, h_v, k_v = s["parabola_a"], s["parabola_h"], s["parabola_k"]
    x1, x2, y1, y2 = s["x1"], s["x2"], s["y1"], s["y2"]
    quad_txt = _quad_expr_latex({"a": a_lead, "h": h_v, "k": k_v})
    line_txt = f"y = {fmt(s['line_slope'])}x + ({fmt(s['line_intercept'])})"
    statement = (
        _tr(lang,
            f"Find the intersection points of the parabola $y = {quad_txt}$ and the line ${line_txt}$: "
            f"(a) solve the resulting quadratic equation for $x$, (b) get the $y$-coordinates from the line.",
            f"Determine os pontos de interseção da parábola $y = {quad_txt}$ com a reta ${line_txt}$: "
            f"(a) resolva a equação quadrática resultante para $x$, (b) obtenha as coordenadas $y$ a partir da reta.",
            f"Halle los puntos de intersección de la parábola $y = {quad_txt}$ con la recta ${line_txt}$: "
            f"(a) resuelva la ecuación cuadrática resultante para $x$, (b) obtenga las coordenadas $y$ desde la recta.")
        + _constraint_note(meta['constraint'])
    )
    hints = (
        _tr(lang,
            "Set parabola = line and collect: the difference factors as $a(x-x_1)(x-x_2)$ with the roots you are to find; then substitute into the line.",
            "Iguale parábola = reta e agrupe: a diferença fatora como $a(x-x_1)(x-x_2)$ com as raízes a determinar; depois substitua na reta.",
            "Iguale parábola = recta y agrupe: la diferencia se factoriza como $a(x-x_1)(x-x_2)$ con las raíces que debe hallar; luego sustituya en la recta."),
    )
    steps = (
        _tr(lang,
            f"(a) Equating and simplifying, the difference factors as $({fmt(a_lead)})(x - ({fmt(x1)}))(x - ({fmt(x2)})) = 0$, so $x = {fmt(x1)}$ or $x = {fmt(x2)}$.",
            f"(a) Igualando e simplificando, a diferença fatora como $({fmt(a_lead)})(x - ({fmt(x1)}))(x - ({fmt(x2)})) = 0$, logo $x = {fmt(x1)}$ ou $x = {fmt(x2)}$.",
            f"(a) Igualando y simplificando, la diferencia se factoriza como $({fmt(a_lead)})(x - ({fmt(x1)}))(x - ({fmt(x2)})) = 0$, luego $x = {fmt(x1)}$ o $x = {fmt(x2)}$."),
        _tr(lang,
            f"(b) From the line: $y_1 = {fmt(y1)}$ at $x = {fmt(x1)}$, and $y_2 = {fmt(y2)}$ at $x = {fmt(x2)}$ (both also satisfy the parabola).",
            f"(b) A partir da reta: $y_1 = {fmt(y1)}$ em $x = {fmt(x1)}$, e $y_2 = {fmt(y2)}$ em $x = {fmt(x2)}$ (ambos também satisfazem a parábola).",
            f"(b) Desde la recta: $y_1 = {fmt(y1)}$ en $x = {fmt(x1)}$, e $y_2 = {fmt(y2)}$ en $x = {fmt(x2)}$ (ambos también satisfacen la parábola)."),
    )
    answer = f"$({fmt(x1)}, {fmt(y1)})$ and $({fmt(x2)}, {fmt(y2)})$" if lang == "en" else \
        (f"$({fmt(x1)}, {fmt(y1)})$ e $({fmt(x2)}, {fmt(y2)})$" if lang == "pt"
         else f"$({fmt(x1)}, {fmt(y1)})$ y $({fmt(x2)}, {fmt(y2)})$")
    return statement, hints, steps, answer


def _build_fused_composition_quadratic(s, meta):
    lang = meta.get("lang", "en")
    m_in, c_in, c_out = s["inner_m"], s["inner_c"], s["outer_c"]
    sols = s["solutions"]
    inner_txt = f"{fmt(m_in)}x + ({fmt(c_in)})" if m_in != 1 else f"x + ({fmt(c_in)})"
    if m_in == -1:
        inner_txt = f"-x + ({fmt(c_in)})"
    statement = (
        _tr(lang,
            f"Let $g(x) = {inner_txt}$ and $f(t) = t^2 + ({fmt(c_out)})$. "
            f"(a) Expand $(f \\circ g)(x)$. (b) Solve $(f \\circ g)(x) = {fmt(s['comp_y'])}$ exactly.",
            f"Seja $g(x) = {inner_txt}$ e $f(t) = t^2 + ({fmt(c_out)})$. "
            f"(a) Expanda $(f \\circ g)(x)$. (b) Resolva $(f \\circ g)(x) = {fmt(s['comp_y'])}$ exatamente.",
            f"Sea $g(x) = {inner_txt}$ y $f(t) = t^2 + ({fmt(c_out)})$. "
            f"(a) Expanda $(f \\circ g)(x)$. (b) Resuelva $(f \\circ g)(x) = {fmt(s['comp_y'])}$ exactamente.")
        + _constraint_note(meta['constraint'])
    )
    hints = (
        _tr(lang,
            "Expand $(mx+b)^2 + c$ for (a). For (b), undo the outer square first ($g(x) = \\pm$ a known value), then solve the linear inner equation in each case.",
            "Expanda $(mx+b)^2 + c$ para (a). Para (b), desfaça primeiro o quadrado externo ($g(x) = \\pm$ um valor conhecido) e depois resolva a equação linear interna em cada caso.",
            "Expanda $(mx+b)^2 + c$ para (a). Para (b), deshaga primero el cuadrado externo ($g(x) = \\pm$ un valor conocido) y luego resuelva la ecuación lineal interna en cada caso."),
    )
    expanded = (m_in * X + c_in) ** 2 + c_out
    steps = [
        f"(a) $(f \\circ g)(x) = ({inner_txt})^2 + ({fmt(c_out)}) = {latex(expanded.expand())}$.",
        _tr(lang,
            f"(b) $g(x)^2 = {fmt(s['comp_y'] - c_out)}$, so $g(x) = \\pm {fmt(abs(s['inner0']))}$.",
            f"(b) $g(x)^2 = {fmt(s['comp_y'] - c_out)}$, logo $g(x) = \\pm {fmt(abs(s['inner0']))}$.",
            f"(b) $g(x)^2 = {fmt(s['comp_y'] - c_out)}$, luego $g(x) = \\pm {fmt(abs(s['inner0']))}$."),
    ]
    if len(sols) == 1:
        steps.append(_tr(lang,
                         f"Both signs give the same linear equation here, yielding the unique solution $x = {fmt(sols[0])}$.",
                         f"Ambos os sinais dão a mesma equação linear aqui, resultando na solução única $x = {fmt(sols[0])}$.",
                         f"Ambos los signos dan la misma ecuación lineal aquí, resultando en la solución única $x = {fmt(sols[0])}$."))
    else:
        for sol in sols:
            steps.append(_tr(lang,
                             f"Case $g(x) = {fmt(m_in * sol + c_in)}$: solving ${fmt(m_in)}x + ({fmt(c_in)}) = {fmt(m_in * sol + c_in)}$ gives $x = {fmt(sol)}$.",
                             f"Caso $g(x) = {fmt(m_in * sol + c_in)}$: resolver ${fmt(m_in)}x + ({fmt(c_in)}) = {fmt(m_in * sol + c_in)}$ dá $x = {fmt(sol)}$.",
                             f"Caso $g(x) = {fmt(m_in * sol + c_in)}$: resolver ${fmt(m_in)}x + ({fmt(c_in)}) = {fmt(m_in * sol + c_in)}$ da $x = {fmt(sol)}$."))
    steps.append(_tr(lang,
                     f"Solutions: $x \\in \\{{{', '.join(fmt(v) for v in sols)}\\}}$ (verify by substitution).",
                     f"Soluções: $x \\in \\{{{', '.join(fmt(v) for v in sols)}\\}}$ (verifique por substituição).",
                     f"Soluciones: $x \\in \\{{{', '.join(fmt(v) for v in sols)}\\}}$ (verifique por sustitución)."))
    answer = _tr(lang,
                 f"(a) $(f \\circ g)(x) = {latex(expanded.expand())}$; (b) $x \\in \\{{{', '.join(fmt(v) for v in sols)}\\}}$",
                 f"(a) $(f \\circ g)(x) = {latex(expanded.expand())}$; (b) $x \\in \\{{{', '.join(fmt(v) for v in sols)}\\}}$",
                 f"(a) $(f \\circ g)(x) = {latex(expanded.expand())}$; (b) $x \\in \\{{{', '.join(fmt(v) for v in sols)}\\}}$")
    return statement, hints, tuple(steps), answer


def _build_fused_finance_log_doubling(s, meta):
    lang = meta.get("lang", "en")
    principal, r = s["principal"], s["rate"]
    statement = (
        _tr(lang,
            f"A capital of ${fmt(principal)}$ grows under compound interest at {_pct(r)} per period. "
            f"(a) Write the amount after $t$ periods and state the growth factor per period. "
            f"(b) Using logarithms, find the exact doubling time (and a decimal approximation).",
            f"Um capital de ${fmt(principal)}$ cresce a juros compostos de {_pct(r)} por período. "
            f"(a) Escreva o valor após $t$ períodos e indique o fator de crescimento por período. "
            f"(b) Usando logaritmos, determine o tempo exato de duplicação (e uma aproximação decimal).",
            f"Un capital de ${fmt(principal)}$ crece con interés compuesto al {_pct(r)} por período. "
            f"(a) Escriba el monto después de $t$ períodos e indique el factor de crecimiento por período. "
            f"(b) Usando logaritmos, halle el tiempo exacto de duplicación (y una aproximación decimal).")
        + _constraint_note(meta['constraint'])
    )
    hints = (
        _tr(lang,
            "Amount: $M(t) = P(1+i)^t$. Doubling means $(1+i)^t = 2$ — take natural logarithms of both sides.",
            "Valor: $M(t) = P(1+i)^t$. Duplicar significa $(1+i)^t = 2$ — tome logaritmos naturais dos dois lados.",
            "Monto: $M(t) = P(1+i)^t$. Duplicar significa $(1+i)^t = 2$ — tome logaritmos naturales de ambos lados."),
    )
    steps = (
        _tr(lang,
            f"(a) $M(t) = {fmt(principal)}({fmt(1 + r)})^t$; growth factor per period is ${fmt(1 + r)}$.",
            f"(a) $M(t) = {fmt(principal)}({fmt(1 + r)})^t$; fator de crescimento por período é ${fmt(1 + r)}$.",
            f"(a) $M(t) = {fmt(principal)}({fmt(1 + r)})^t$; factor de crecimiento por período es ${fmt(1 + r)}$."),
        _tr(lang,
            f"(b) $(1+i)^t = 2 \\Rightarrow t\\ln(1+i) = \\ln 2 \\Rightarrow t = \\frac{{\\ln 2}}{{\\ln({fmt(1 + r)})}} = {latex(sympify(s['doubling_expr']))} \\approx {float(s['doubling_approx']):.4f}$ periods.",
            f"(b) $(1+i)^t = 2 \\Rightarrow t\\ln(1+i) = \\ln 2 \\Rightarrow t = \\frac{{\\ln 2}}{{\\ln({fmt(1 + r)})}} = {latex(sympify(s['doubling_expr']))} \\approx {float(s['doubling_approx']):.4f}$ períodos.",
            f"(b) $(1+i)^t = 2 \\Rightarrow t\\ln(1+i) = \\ln 2 \\Rightarrow t = \\frac{{\\ln 2}}{{\\ln({fmt(1 + r)})}} = {latex(sympify(s['doubling_expr']))} \\approx {float(s['doubling_approx']):.4f}$ períodos."),
    )
    answer = _tr(lang,
                 f"(a) factor ${fmt(1 + r)}$; (b) $t = {latex(sympify(s['doubling_expr']))} \\approx {float(s['doubling_approx']):.4f}$ periods",
                 f"(a) fator ${fmt(1 + r)}$; (b) $t = {latex(sympify(s['doubling_expr']))} \\approx {float(s['doubling_approx']):.4f}$ períodos",
                 f"(a) factor ${fmt(1 + r)}$; (b) $t = {latex(sympify(s['doubling_expr']))} \\approx {float(s['doubling_approx']):.4f}$ períodos")
    return statement, hints, steps, answer


def _build_fused_similarity_scaling(s, meta):
    lang = meta.get("lang", "en")
    k = Rational(s["scale_k"])
    kind_names = {
        "rectangular_prism": ("a rectangular prism (box)", "um prisma retangular (paralelepípedo)", "un prisma rectangular (paralelepípedo)"),
        "cylinder": ("a cylinder", "um cilindro", "un cilindro"),
        "cone": ("a cone", "um cone", "un cono"),
        "sphere": ("a sphere", "uma esfera", "una esfera"),
    }
    dim_txt = ", ".join(f"${kk} = {fmt(vv)}$" for kk, vv in s["dims"].items())
    if lang == "en":
        desc = _solid_description(s)
    elif lang == "pt":
        desc = f"{kind_names[s['kind']][1]} com {dim_txt}"
    else:
        desc = f"{kind_names[s['kind']][2]} con {dim_txt}"
    if s.get("orig_coeff_pi") is not None:
        orig_txt = f"{fmt(s['orig_coeff_pi'])}\\pi"
        new_txt = f"{fmt(s['new_coeff_pi'])}\\pi"
    else:
        orig_txt = fmt(s["orig_volume"])
        new_txt = fmt(s["new_volume"])
    statement = (
        _tr(lang,
            f"A solid — {desc} — has volume ${orig_txt}$. It is scaled by similarity factor "
            f"$k = {fmt(k)}$ (all lengths ×$k$). (a) Find the ratio of surface areas "
            f"(scaled/original). (b) Find the scaled solid's volume.",
            f"Um sólido — {desc} — tem volume ${orig_txt}$. Ele é ampliado por semelhança com fator "
            f"$k = {fmt(k)}$ (todos os comprimentos ×$k$). (a) Determine a razão entre as áreas superficiais "
            f"(ampliado/original). (b) Determine o volume do sólido ampliado.",
            f"Un sólido — {desc} — tiene volumen ${orig_txt}$. Se escala por semejanza con factor "
            f"$k = {fmt(k)}$ (todas las longitudes ×$k$). (a) Halle la razón de áreas superficiales "
            f"(escalado/original). (b) Halle el volumen del sólido escalado.")
        + _constraint_note(meta['constraint'])
    )
    hints = (
        _tr(lang,
            "Similarity scaling: lengths ×k, areas ×k², volumes ×k³ — first confirm the original volume from the dimensions, then scale.",
            "Escala por semelhança: comprimentos ×k, áreas ×k², volumes ×k³ — primeiro confirme o volume original a partir das dimensões e depois escale.",
            "Escala por semejanza: longitudes ×k, áreas ×k², volúmenes ×k³ — primero confirme el volumen original desde las dimensiones y luego escale."),
    )
    steps = (
        _tr(lang,
            f"(a) Surface-area ratio $= k^2 = {fmt(k)}^2 = {fmt(k ** 2)}$.",
            f"(a) Razão de áreas superficiais $= k^2 = {fmt(k)}^2 = {fmt(k ** 2)}$.",
            f"(a) Razón de áreas superficiales $= k^2 = {fmt(k)}^2 = {fmt(k ** 2)}$."),
        _tr(lang,
            f"(b) Volume ratio $= k^3 = {fmt(k ** 3)}$: new volume $= {orig_txt} \\times {fmt(k ** 3)} = {new_txt}$.",
            f"(b) Razão de volumes $= k^3 = {fmt(k ** 3)}$: novo volume $= {orig_txt} \\times {fmt(k ** 3)} = {new_txt}$.",
            f"(b) Razón de volúmenes $= k^3 = {fmt(k ** 3)}$: nuevo volumen $= {orig_txt} \\times {fmt(k ** 3)} = {new_txt}$."),
    )
    answer = _tr(lang,
                 f"(a) area ratio ${fmt(k ** 2)}$; (b) new volume ${new_txt}$",
                 f"(a) razão de áreas ${fmt(k ** 2)}$; (b) novo volume ${new_txt}$",
                 f"(a) razón de áreas ${fmt(k ** 2)}$; (b) nuevo volumen ${new_txt}$")
    return statement, hints, steps, answer


# --------------------------------------------------------------------------
# Quadratic fusion: a quadratic equation in a substituted variable u(x) —
# solve for u (quadratic), then invert u to solve for x (topic concept).
# --------------------------------------------------------------------------

QUADRATIC_FUSION_TEMPLATES: dict[str, dict[str, Any]] = {
    "with_trig": {"concepts": ["quadratic equations", "trigonometric equations"], "blocks": [2, 2], "primary_block": 2},
    "with_exponentials": {"concepts": ["quadratic equations", "exponential equations"], "blocks": [2, 2], "primary_block": 2},
    "with_logarithms": {"concepts": ["quadratic equations", "logarithmic equations"], "blocks": [2, 2], "primary_block": 2},
    "with_radicals": {"concepts": ["quadratic equations", "radical equations (square roots)"], "blocks": [2, 2], "primary_block": 2},
    "with_exponents": {"concepts": ["quadratic equations", "fractional exponents (cube roots)"], "blocks": [2, 2], "primary_block": 2},
    "with_modular": {"concepts": ["quadratic equations", "absolute value equations"], "blocks": [2, 2], "primary_block": 2},
    "with_rational": {"concepts": ["quadratic equations", "rational equations"], "blocks": [2, 2], "primary_block": 2},
    "with_composition": {"concepts": ["quadratic equations", "function composition (affine inner)"], "blocks": [2, 2], "primary_block": 2},
    "with_sequences": {"concepts": ["quadratic equations", "quadratic sequences (second differences)"], "blocks": [2, 0], "primary_block": 0},
    "with_finance": {"concepts": ["quadratic equations (break-even roots)", "revenue/cost/profit (vertex)"], "blocks": [2, 0], "primary_block": 0},
    "with_analytic": {"concepts": ["quadratic equations", "parabola–line intersections + area between curves"], "blocks": [2, 1], "primary_block": 1},
    "with_geometry": {"concepts": ["quadratic equations", "right-triangle Pythagoras & area"], "blocks": [2, 3], "primary_block": 3},
    "with_solids": {"concepts": ["quadratic equations", "box volume & surface area"], "blocks": [2, 3], "primary_block": 3},
    "with_counting": {"concepts": ["quadratic equations", "combinations & probability"], "blocks": [2, 4], "primary_block": 4},
    "with_statistics": {"concepts": ["quadratic equations", "data variance (statistics)"], "blocks": [2, 4], "primary_block": 4},
    "with_piecewise": {"concepts": ["quadratic equations", "piecewise functions (case analysis)"], "blocks": [2, 2], "primary_block": 2},
    "with_recurrence": {"concepts": ["quadratic equations (fixed points)", "logistic recurrence & stability"], "blocks": [2, 0], "primary_block": 0},
}

_GENERIC_SUBTYPES = ("trig", "exponentials", "logarithms", "radicals",
                     "exponents", "modular", "rational", "composition")


def _qf_generic_sample(rng: random.Random, difficulty: int, subtype: str) -> dict[str, Any]:
    lead = rng.choice([Rational(1), Rational(1), Rational(-1), Rational(2)])
    center = None
    comp_m = comp_b = None
    if subtype == "trig":
        roots = [x for x in rng.sample(
            [Rational(v) for v in ["-1", "-1/2", "0", "1/2", "1"]], 2)]
        solutions_by_root = [
            _trig_equation_solutions("sin", r, Rational(1), Rational(0)) for r in roots]
    elif subtype == "exponentials":
        exps = rng.sample([-2, -1, 1, 2, 3], 2)
        roots = [Rational(2) ** e for e in exps]
        solutions_by_root = [[Rational(e)] for e in exps]
    elif subtype == "logarithms":
        roots = [Rational(v) for v in rng.sample([-2, -1, 0, 1, 2, 3], 2)]
        solutions_by_root = [[Rational(2) ** r] for r in roots]
    elif subtype == "radicals":
        roots = rng.sample([Rational(v) for v in ["1/2", "1", "3/2", "2", "3"]], 2)
        solutions_by_root = [[r ** 2] for r in roots]
    elif subtype == "exponents":
        roots = rng.sample([Rational(v) for v in ["-2", "-1", "-1/2", "1/2", "1", "2"]], 2)
        solutions_by_root = [[r ** 3] for r in roots]
    elif subtype == "modular":
        center = rng.choice([Rational(v) for v in ["-2", "-1", "0", "1", "2", "3"]])
        roots = rng.sample([Rational(v) for v in ["0", "1/2", "1", "2", "3"]], 2)
        solutions_by_root = []
        for r in roots:
            sols = [center] if r == 0 else sorted([center - r, center + r])
            solutions_by_root.append(sols)
    elif subtype == "rational":
        center = rng.choice([Rational(v) for v in ["-2", "-1", "0", "1", "2"]])
        roots = rng.sample([Rational(v) for v in ["-3", "-2", "-1", "-1/2", "1/2", "1", "2", "3"]], 2)
        solutions_by_root = [[center + 1 / r] for r in roots]
    else:  # composition: u = mx + b
        comp_m = rng.choice([Rational(v) for v in ["-2", "-1", "1", "2", "3"]])
        comp_b = Rational(rng.randint(-3, 3))
        roots = rng.sample([Rational(v) for v in ["-2", "-1", "0", "1", "2", "3"]], 2)
        solutions_by_root = [[(r - comp_b) / comp_m] for r in roots]
    solutions = sorted({v for group in solutions_by_root for v in group})
    return {
        "sub_type": subtype, "lead": lead, "roots": roots,
        "quad_b": -lead * (roots[0] + roots[1]),
        "quad_c": lead * roots[0] * roots[1],
        "solutions": solutions, "solutions_by_root": solutions_by_root,
        "center": center, "comp_m": comp_m, "comp_b": comp_b,
    }


def _qf_u_expr(s: dict[str, Any]) -> str:
    subtype = s["sub_type"]
    if subtype == "trig":
        return "\\sin(x)"
    if subtype == "exponentials":
        return "2^x"
    if subtype == "logarithms":
        return "\\log_2(x)"
    if subtype == "radicals":
        return "\\sqrt{x}"
    if subtype == "exponents":
        return "\\sqrt[3]{x}"
    if subtype == "modular":
        return f"|x - ({fmt(s['center'])})|"
    if subtype == "rational":
        return f"\\frac{{1}}{{x - ({fmt(s['center'])})}}"
    # composition: u = mx + b
    m_c, b_c = Rational(s["comp_m"]), Rational(s["comp_b"])
    lead = "x" if m_c == 1 else ("-x" if m_c == -1 else f"{fmt(m_c)}x")
    return f"{lead} + ({fmt(b_c)})" if b_c != 0 else lead


def _qf_solution_text(s: dict[str, Any], values: list[Rational]) -> str:
    if s["sub_type"] == "trig":
        parts = ["0" if v == 0 else f"{fmt(v)}\\pi" for v in values]
        return "$x \\in \\{" + ", ".join(parts) + "\\}$"
    return "$x \\in \\{" + ", ".join(fmt(v) for v in values) + "\\}$"


def _build_quadratic_fusion_generic(s, meta):
    subtype = s["sub_type"]
    lead, roots = s["lead"], s["roots"]
    u_expr = _qf_u_expr(s)
    quad_latex = f"{fmt(lead) if lead != 1 else ''}({u_expr})^2 + ({fmt(s['quad_b'])})({u_expr}) + ({fmt(s['quad_c'])}) = 0"
    statement = (
        f"Let $u$ be the expression ${u_expr}$. Solve ${quad_latex}$ for real $x$: "
        f"(a) solve the quadratic for $u$, (b) hence solve $u = $ each root for $x$ (all real solutions)."
        f"{_constraint_note(meta['constraint'])}"
    )
    hints = (
        "Treat $u$ as an ordinary unknown first: factor/solve the quadratic in $u$, then undo the substitution for each root.",
    )
    factored = (f"({u_expr} - ({fmt(roots[0])}))({u_expr} - ({fmt(roots[1])})) = 0"
                if lead == 1 else
                f"{fmt(lead)}({u_expr} - ({fmt(roots[0])}))({u_expr} - ({fmt(roots[1])})) = 0")
    steps = [
        f"(a) Factor: ${factored}$, so $u = {fmt(roots[0])}$ or $u = {fmt(roots[1])}$.",
    ]
    for root, sols in zip(roots, s["solutions_by_root"]):
        if subtype == "trig":
            step = f"Solve $\\sin(x) = {fmt(root)}$ on $[0, 2\\pi)$: $x \\in \\{{{', '.join('0' if v == 0 else fmt(v) + '\\pi' for v in sols)}\\}}$."
        elif subtype == "exponentials":
            step = f"Solve $2^x = {fmt(root)}$: $x = \\log_2({fmt(root)}) = {fmt(sols[0])}$."
        elif subtype == "logarithms":
            step = f"Solve $\\log_2(x) = {fmt(root)}$: $x = 2^{{{fmt(root)}}} = {fmt(sols[0])}$."
        elif subtype == "radicals":
            step = f"Solve $\\sqrt{{x}} = {fmt(root)}$ (square, root ≥ 0 checks): $x = {fmt(sols[0])}$."
        elif subtype == "exponents":
            step = f"Solve $\\sqrt[3]{{x}} = {fmt(root)}$ (cube both sides): $x = {fmt(sols[0])}$."
        elif subtype == "modular":
            step = f"Solve $|x - ({fmt(s['center'])})| = {fmt(root)}$: $x \\in \\{{{', '.join(fmt(v) for v in sols)}\\}}$."
        elif subtype == "rational":
            step = f"Solve $\\frac{{1}}{{x - ({fmt(s['center'])})}} = {fmt(root)}$ (reciprocate): $x = {fmt(sols[0])}$."
        else:
            step = f"Solve ${fmt(s['comp_m'])}x + ({fmt(s['comp_b'])}) = {fmt(root)}$: $x = {fmt(sols[0])}$."
        steps.append(f"(b) {step}")
    steps.append(f"All real solutions: {_qf_solution_text(s, s['solutions'])}.")
    answer = _qf_solution_text(s, s["solutions"])
    return statement, hints, tuple(steps), answer


# --------------------------------------------------------------------------
# Quadratic fusion, bespoke pairings: the quadratic result feeds the topic.
# --------------------------------------------------------------------------

def _qf_sample_sequences(rng, difficulty):
    for _ in range(400):
        a_c = rng.choice([Rational(v) for v in ["1", "-1", "2", "-2", "1/2"]])
        b_c = Rational(rng.randint(-5, 6))
        c_c = Rational(rng.randint(-5, 6))
        terms = [a_c * n * n + b_c * n + c_c for n in (1, 2, 3, 4)]
        n0 = rng.randint(5, 10)
        target = a_c * n0 * n0 + b_c * n0 + c_c
        other = -b_c / a_c - n0
        solutions = sorted({n0, other} & {x for x in (Rational(n0), other)
                                          if x > 0 and x.q == 1})
        return {"seq_a": a_c, "seq_b": b_c, "seq_c": c_c, "terms": terms,
                "target_n0": n0, "target_value": target, "solutions": solutions,
                "other_root": other}
    raise GenerationError("with_sequences sampling failed")


def _qf_sample_finance(rng, difficulty):
    a_p = rng.choice([Rational(1), Rational(2)])
    h_q = Rational(rng.choice([10, 20, 25, 30, 40, 50]))
    s_off = rng.choice([Rational(v) for v in ["5", "10", "15"]])
    k_max = a_p * s_off ** 2
    cost_m = rng.choice([Rational(v) for v in ["2", "5", "10"]])
    cost_c = rng.choice([Rational(v) for v in ["0", "50", "100"]])
    return {"profit_a": a_p, "profit_h": h_q, "profit_k": k_max,
            "cost_m": cost_m, "cost_c": cost_c,
            "breakeven_roots": sorted([h_q - s_off, h_q + s_off])}


def _qf_sample_analytic(rng, difficulty):
    a_lead = rng.choice([Rational(v) for v in ["1", "-1", "2", "-2", "1/2"]])
    h_v = Rational(rng.randint(-2, 3))
    k_v = Rational(rng.randint(-3, 4))
    x1, x2 = sorted(rng.sample(range(-3, 5), 2))
    x1r, x2r = Rational(x1), Rational(x2)
    y1 = a_lead * (x1r - h_v) ** 2 + k_v
    y2 = a_lead * (x2r - h_v) ** 2 + k_v
    slope = (y2 - y1) / (x2r - x1r)
    intercept = y1 - slope * x1r
    width = x2r - x1r
    area = abs(a_lead) * width ** 3 / 6
    return {"parabola_a": a_lead, "parabola_h": h_v, "parabola_k": k_v,
            "x1": x1r, "x2": x2r, "y1": y1, "y2": y2,
            "line_slope": slope, "line_intercept": intercept, "area_between": area}


def _qf_sample_geometry(rng, difficulty):
    legs_big, legs_small, hyp = rng.choice([(4, 3, 5), (8, 6, 10), (12, 5, 13), (15, 8, 17)])
    d_diff = Rational(legs_big - legs_small)
    return {"leg_diff": d_diff, "hypotenuse": Rational(hyp),
            "solution_t": Rational(legs_big), "triangle_area": Rational(legs_big * legs_small, 2)}


def _qf_sample_solids(rng, difficulty):
    w_box = Rational(rng.randint(1, 3))
    h_box = Rational(rng.randint(2, 5))
    x0 = Rational(rng.randint(int(w_box) + 2, 10))
    volume = x0 * (x0 - w_box) * h_box
    width = x0 - w_box
    surface = 2 * (x0 * width + x0 * h_box + width * h_box)
    return {"box_w": w_box, "box_h": h_box, "solution_x": x0,
            "box_volume": volume, "box_surface": surface}


def _qf_sample_counting(rng, difficulty):
    import math as _m

    n0 = rng.randint(6, 15)
    subgroup = rng.randint(2, n0 - 2)
    target_pairs = _m.comb(n0, 2)
    prob = Rational(_m.comb(subgroup, 2), _m.comb(n0, 2))
    return {"n0": n0, "subgroup_s": subgroup, "target_pairs": target_pairs,
            "prob_both_subgroup": prob}


def _qf_sample_statistics(rng, difficulty):
    fixed = [Rational(rng.randint(2, 12)) for _ in range(4)]
    t0 = Rational(rng.randint(2, 20))
    dataset = [*fixed[:2], t0, *fixed[2:]]
    mean = sum(dataset) / 5
    variance = sum((v - mean) ** 2 for v in dataset) / 5
    s_fixed = sum(fixed)
    other = s_fixed / 2 - t0
    solutions = sorted({t0, other})
    return {"fixed_values": fixed, "unknown_pos": 2, "t0": t0,
            "other_root": other, "variance_given": variance,
            "solutions": solutions}


def _qf_sample_piecewise(rng, difficulty):
    for _ in range(400):
        a_q = rng.choice([Rational(v) for v in ["1", "-1", "2", "1/2"]])
        h_q = Rational(rng.randint(-2, 3))
        k_q = Rational(rng.randint(-3, 4))
        c_j = h_q + rng.choice([Rational(2), Rational(3)]) if a_q > 0 else \
            h_q - rng.choice([Rational(2), Rational(3)])
        x0 = c_j - rng.choice([Rational(1), Rational(2)])
        quad_at = lambda xv: a_q * (xv - h_q) ** 2 + k_q
        y_target = quad_at(x0)
        # quadratic roots of quad(x)=y: h ± |x0-h|
        disc_root = abs(x0 - h_q)
        quad_solutions = [xv for xv in (h_q - disc_root, h_q + disc_root) if xv < c_j]
        m_lin = rng.choice([Rational(v) for v in ["-2", "-1", "1", "2", "3"]])
        lin_intercept = quad_at(c_j) - m_lin * c_j
        lin_root = (y_target - lin_intercept) / m_lin
        solutions = sorted(set(quad_solutions) | ({lin_root} if lin_root >= c_j else set()))
        return {"quad_a": a_q, "quad_h": h_q, "quad_k": k_q, "junction_c": c_j,
                "lin_m": m_lin, "lin_intercept": lin_intercept,
                "target_y": y_target, "solution_x0": x0, "solutions": solutions}
    raise GenerationError("with_piecewise sampling failed")


def _qf_sample_recurrence(rng, difficulty):
    r_rate = rng.choice([Rational(v) for v in ["3/2", "2", "5/2"]])
    fixed_nonzero = (r_rate - 1) / r_rate
    return {"rec_r": r_rate, "fixed_nonzero": fixed_nonzero,
            "deriv_at_zero": r_rate, "deriv_at_fixed": 2 - r_rate}


_BESPOKE_SAMPLERS = {
    "with_sequences": _qf_sample_sequences,
    "with_finance": _qf_sample_finance,
    "with_analytic": _qf_sample_analytic,
    "with_geometry": _qf_sample_geometry,
    "with_solids": _qf_sample_solids,
    "with_counting": _qf_sample_counting,
    "with_statistics": _qf_sample_statistics,
    "with_piecewise": _qf_sample_piecewise,
    "with_recurrence": _qf_sample_recurrence,
}

_GENERIC_LENS_TO_SUBTYPE = {
    "with_trig": "trig", "with_exponentials": "exponentials",
    "with_logarithms": "logarithms", "with_radicals": "radicals",
    "with_exponents": "exponents", "with_modular": "modular",
    "with_rational": "rational", "with_composition": "composition",
}

QUADRATIC_FUSION_TEMPLATES: dict[str, dict[str, Any]] = {
    "with_trig": {"concepts": ["quadratic equations", "trigonometric equations"], "blocks": [2, 2], "primary_block": 2},
    "with_exponentials": {"concepts": ["quadratic equations", "exponential equations"], "blocks": [2, 2], "primary_block": 2},
    "with_logarithms": {"concepts": ["quadratic equations", "logarithmic equations"], "blocks": [2, 2], "primary_block": 2},
    "with_radicals": {"concepts": ["quadratic equations", "radical equations (square roots)"], "blocks": [2, 2], "primary_block": 2},
    "with_exponents": {"concepts": ["quadratic equations", "fractional exponents (cube roots)"], "blocks": [2, 2], "primary_block": 2},
    "with_modular": {"concepts": ["quadratic equations", "absolute value equations"], "blocks": [2, 2], "primary_block": 2},
    "with_rational": {"concepts": ["quadratic equations", "rational equations"], "blocks": [2, 2], "primary_block": 2},
    "with_composition": {"concepts": ["quadratic equations", "function composition (affine inner)"], "blocks": [2, 2], "primary_block": 2},
    "with_sequences": {"concepts": ["quadratic equations", "quadratic sequences"], "blocks": [2, 0], "primary_block": 0},
    "with_finance": {"concepts": ["quadratic equations (break-even roots)", "revenue/cost/profit vertex"], "blocks": [2, 0], "primary_block": 0},
    "with_analytic": {"concepts": ["quadratic equations", "parabola–line intersections + area between curves"], "blocks": [2, 1], "primary_block": 1},
    "with_geometry": {"concepts": ["quadratic equations", "right-triangle Pythagoras & area"], "blocks": [2, 3], "primary_block": 3},
    "with_solids": {"concepts": ["quadratic equations", "box volume & surface area"], "blocks": [2, 3], "primary_block": 3},
    "with_counting": {"concepts": ["quadratic equations", "combinations & probability"], "blocks": [2, 4], "primary_block": 4},
    "with_statistics": {"concepts": ["quadratic equations", "data variance (statistics)"], "blocks": [2, 4], "primary_block": 4},
    "with_piecewise": {"concepts": ["quadratic equations", "piecewise functions (case analysis)"], "blocks": [2, 2], "primary_block": 2},
    "with_recurrence": {"concepts": ["quadratic equations (fixed points)", "logistic recurrence & stability"], "blocks": [2, 0], "primary_block": 0},
}


def _sample_quadratic_fusion(rng: random.Random, difficulty: int, constraint: str,
                             lens: str | None = None) -> dict[str, Any]:
    if lens in _GENERIC_LENS_TO_SUBTYPE:
        sampled = _qf_generic_sample(rng, difficulty, _GENERIC_LENS_TO_SUBTYPE[lens])
    else:
        sampled = _BESPOKE_SAMPLERS[lens](rng, difficulty)
    meta = QUADRATIC_FUSION_TEMPLATES[lens]
    sampled.update({"concepts": list(meta["concepts"]),
                    "blocks": list(meta["blocks"]),
                    "primary_block": int(meta["primary_block"])})
    return sampled


def _qf_serialize(value: Any) -> Any:
    if isinstance(value, Rational):
        return rat_str(value)
    if isinstance(value, dict):
        return {kk: _qf_serialize(vv) for kk, vv in value.items()}
    if isinstance(value, (list, tuple)):
        return [_qf_serialize(v) for v in value]
    return value


def _quadratic_fusion_parameters(s: dict[str, Any]) -> dict[str, Any]:
    return {kk: _qf_serialize(vv) for kk, vv in s.items()
            if kk not in ("concepts", "blocks", "primary_block")}


def _build_qf_sequences(s, meta):
    a_c, b_c, c_c = s["seq_a"], s["seq_b"], s["seq_c"]
    terms = s["terms"]
    terms_txt = ", ".join(fmt(v) for v in terms)
    statement = (
        f"A sequence begins {terms_txt}$. (a) Determine the (constant) second difference and a closed "
        f"form $a_n$ quadratic in $n$. (b) Find all positive integers $n$ with $a_n = {fmt(s['target_value'])}$."
        f"{_constraint_note(meta['constraint'])}"
    )
    hints = ("Second differences of a quadratic sequence are constant ($=2A$). Use the first three terms to solve for $A, B, C$ in $a_n = An^2+Bn+C$, then solve $a_n = $ target as a quadratic in $n$.",)
    steps = (
        f"(a) First differences: {', '.join(fmt(terms[i+1]-terms[i]) for i in range(3))}; second differences: {fmt(terms[2]-2*terms[1]+terms[0])} (constant). So $2A = {fmt(2*a_c)}$, $A = {fmt(a_c)}$; solving with the first terms gives $B = {fmt(b_c)}$, $C = {fmt(c_c)}$: $a_n = {fmt(a_c)}n^2 + ({fmt(b_c)})n + ({fmt(c_c)})$.",
        f"(b) $a_n = {fmt(s['target_value'])}$ rearranges to $({fmt(a_c)})(n - ({fmt(s['target_n0'])}))(n - ({fmt(s['other_root'])})) = 0$; the positive integer solution(s) are $n \\in \\{{{', '.join(fmt(v) for v in s['solutions'])}\\}}$ (the other root is not a positive integer, or is excluded by $n \\ge 1$).",
    )
    answer = f"(a) $a_n = {fmt(a_c)}n^2 + ({fmt(b_c)})n + ({fmt(c_c)})$; (b) $n \\in \\{{{', '.join(fmt(v) for v in s['solutions'])}\\}}$"
    return statement, hints, steps, answer


def _build_qf_finance(s, meta):
    a_p, h_q, k_max = s["profit_a"], s["profit_h"], s["profit_k"]
    m_c, c_c = s["cost_m"], s["cost_c"]
    from sympy import expand as _expnd
    profit_expr = _expnd(-a_p * (X - h_q) ** 2 + k_max)
    revenue_expr = _expnd(profit_expr + m_c * X + c_c)
    r1, r2 = s["breakeven_roots"]
    statement = (
        f"A firm has revenue $R(x) = {latex(revenue_expr)}$ and cost $C(x) = {fmt(m_c)}x + ({fmt(c_c)})$ "
        f"for producing $x$ units. (a) Find the profit function $P(x) = R(x)-C(x)$ in vertex form. "
        f"(b) Find the break-even quantities where $P(x)=0$. (c) Find the quantity maximising profit and the maximum profit."
        f"{_constraint_note(meta['constraint'])}"
    )
    hints = ("Profit is revenue minus cost — a downward parabola here. Break-evens are its roots; the vertex gives the optimum.",)
    steps = (
        f"(a) $P(x) = R(x)-C(x) = {-a_p if a_p != 1 else '-'} (x - ({fmt(h_q)}))^2 + ({fmt(k_max)})$ in vertex form (expanded: ${latex(profit_expr)}$).",
        f"(b) $P(x) = 0 \\Rightarrow (x - ({fmt(h_q)}))^2 = {fmt(k_max / a_p)}$, so $x = {fmt(r1)}$ or $x = {fmt(r2)}$ (break-even quantities; negative side rejected/interpreted in context).",
        f"(c) Vertex at $x = {fmt(h_q)}$: maximum profit ${fmt(k_max)}$.",
    )
    answer = f"(a) $P(x) = {latex(profit_expr)}$; (b) $x = {fmt(r1)}, {fmt(r2)}$; (c) max profit ${fmt(k_max)}$ at $x = {fmt(h_q)}$"
    return statement, hints, steps, answer


def _build_qf_analytic(s, meta):
    a_lead, h_v, k_v = s["parabola_a"], s["parabola_h"], s["parabola_k"]
    x1, x2, y1, y2 = s["x1"], s["x2"], s["y1"], s["y2"]
    quad_txt = _quad_expr_latex({"a": a_lead, "h": h_v, "k": k_v})
    line_txt = f"y = {fmt(s['line_slope'])}x + ({fmt(s['line_intercept'])})"
    statement = (
        f"Find the intersection points of $y = {quad_txt}$ and ${line_txt}$, and the area between the curves "
        f"on the interval between them: (a) solve the quadratic for $x$, (b) get $y$ from the line, (c) integrate the difference."
        f"{_constraint_note(meta['constraint'])}"
    )
    hints = ("Subtracting line from parabola gives a quadratic factoring as $a(x-x_1)(x-x_2)$; the area integral of that factor between the roots is $\\frac{|a|\\,|x_2-x_1|^3}{6}$.",)
    steps = (
        f"(a) Parabola − line $= ({fmt(a_lead)})(x - ({fmt(x1)}))(x - ({fmt(x2)})) = 0$, so $x = {fmt(x1)}$ or $x = {fmt(x2)}$.",
        f"(b) From the line: $({fmt(x1)}, {fmt(y1)})$ and $({fmt(x2)}, {fmt(y2)})$.",
        f"(c) Area $= \\int_{{{fmt(x1)}}}^{{{fmt(x2)}}} |a(x-x_1)(x-x_2)|\\,dx = \\frac{{|{fmt(a_lead)}|\\cdot|{fmt(x2 - x1)}|^3}}{{6}} = {fmt(s['area_between'])}$.",
    )
    answer = f"points $({fmt(x1)}, {fmt(y1)})$, $({fmt(x2)}, {fmt(y2)})$; area ${fmt(s['area_between'])}$"
    return statement, hints, steps, answer


def _build_qf_geometry(s, meta):
    d_diff, hyp = s["leg_diff"], s["hypotenuse"]
    statement = (
        f"A right triangle's legs differ by ${fmt(d_diff)}$ and its hypotenuse is ${fmt(hyp)}$. "
        f"(a) Set the longer leg as $x$ and solve the resulting quadratic for $x$. (b) Find the triangle's area."
        f"{_constraint_note(meta['constraint'])}"
    )
    hints = ("Pythagoras with legs $x$ and $x-d$: $x^2 + (x-d)^2 = H^2$ — a quadratic in $x$; reject the negative root.",)
    steps = (
        f"(a) $x^2 + (x - ({fmt(d_diff)}))^2 = {fmt(hyp)}^2$ expands to a quadratic with positive root $x = {fmt(s['solution_t'])}$ (the other root is negative).",
        f"(b) Shorter leg $= {fmt(s['solution_t'] - d_diff)}$: area $= \\frac{{1}}{{2}} \\cdot {fmt(s['solution_t'])} \\cdot {fmt(s['solution_t'] - d_diff)} = {fmt(s['triangle_area'])}$.",
    )
    answer = f"(a) longer leg ${fmt(s['solution_t'])}$; (b) area ${fmt(s['triangle_area'])}$"
    return statement, hints, steps, answer


def _build_qf_solids(s, meta):
    statement = (
        f"A box has length $x$, width $x - ({fmt(s['box_w'])})$ and height ${fmt(s['box_h'])}$. Its volume is ${fmt(s['box_volume'])}$. "
        f"(a) Solve the resulting quadratic for $x$ (positive root). (b) Find the box's total surface area."
        f"{_constraint_note(meta['constraint'])}"
    )
    hints = ("Volume $x(x-w)h = V$ is quadratic in $x$; then surface area is $2(lw+lh+wh)$ with the solved dimensions.",)
    steps = (
        f"(a) $x(x - ({fmt(s['box_w'])}))({fmt(s['box_h'])}) = {fmt(s['box_volume'])}$; solving the quadratic and taking the admissible (positive, > width) root gives $x = {fmt(s['solution_x'])}$ (width ${fmt(s['solution_x'] - s['box_w'])}$).",
        f"(b) Surface area $= 2(\\ell w + \\ell h + wh) = {fmt(s['box_surface'])}$ with $\\ell = {fmt(s['solution_x'])}$, $w = {fmt(s['solution_x'] - s['box_w'])}$, $h = {fmt(s['box_h'])}$.",
    )
    answer = f"(a) $x = {fmt(s['solution_x'])}$; (b) surface area ${fmt(s['box_surface'])}$"
    return statement, hints, steps, answer


def _build_qf_counting(s, meta):
    statement = (
        f"At a party every pair of the $n$ guests shakes hands exactly once, for a total of ${int(s['target_pairs'])}$ handshakes. "
        f"(a) Solve the quadratic $\\frac{{n(n-1)}}{{2}} = {int(s['target_pairs'])}$ for $n$ (positive root). "
        f"(b) Two distinct guests are chosen at random; find the probability both belong to a subgroup of ${int(s['subgroup_s'])}$ guests."
        f"{_constraint_note(meta['constraint'])}"
    )
    hints = ("Handshakes are combinations $\\binom{n}{2}$ — set $n(n-1)/2$ equal to the total and solve the quadratic; part (b) is favourable pairs over all pairs.",)
    steps = (
        f"(a) $n^2 - n - {2 * int(s['target_pairs'])} = 0$ has positive root $n = {int(s['n0'])}$ (the other root $1-n$ is negative).",
        f"(b) $P = \\frac{{\\binom{{{int(s['subgroup_s'])}}}{{2}}}}{{\\binom{{{int(s['n0'])}}}{{2}}}} = {fmt(s['prob_both_subgroup'])}$.",
    )
    answer = f"(a) $n = {int(s['n0'])}$; (b) $P = {fmt(s['prob_both_subgroup'])}$"
    return statement, hints, steps, answer


def _build_qf_statistics(s, meta):
    fixed = s["fixed_values"]
    display = [fmt(v) for v in fixed]
    display.insert(2, "x")
    data_txt = ", ".join(display)
    statement = (
        f"A dataset is ${data_txt}$ (values are the four numbers shown with one unknown $x$). "
        f"Its population variance is ${fmt(s['variance_given'])}$. (a) Write the variance equation in $x$ and simplify it to a quadratic. "
        f"(b) Find all values of $x$ consistent with the given variance."
        f"{_constraint_note(meta['constraint'])}"
    )
    hints = (
        "With $n=5$, mean $=(S+x)/5$ where $S$ is the sum of the known values; variance $= \\frac{\\sum (v_i-\\bar{x})^2}{5}$ — clearing denominators gives a quadratic in $x$.",
    )
    sols_txt = ", ".join(fmt(v) for v in s["solutions"])
    steps = (
        f"(a) Let $S = {fmt(sum(fixed))}$ (sum of known values). Mean $= (S+x)/5$; population variance $\\times 5$ gives a quadratic in $x$ after clearing denominators.",
        f"(b) The quadratic factors with roots $x = {sols_txt}$ — both values reproduce variance ${fmt(s['variance_given'])}$ (check by direct computation).",
    )
    answer = f"$x \\in \\{{{sols_txt}\\}}$"
    return statement, hints, steps, answer


def _build_qf_piecewise(s, meta):
    a_q, h_q, k_q = s["quad_a"], s["quad_h"], s["quad_k"]
    c_j, m_lin = s["junction_c"], s["lin_m"]
    quad_txt = _quad_expr_latex({"a": a_q, "h": h_q, "k": k_q})
    line_txt = f"{fmt(m_lin)}x + ({fmt(s['lin_intercept'])})"
    statement = (
        f"Let $f(x) = {quad_txt}$ for $x < {fmt(c_j)}$, and $f(x) = {line_txt}$ for $x \\ge {fmt(c_j)}$ (the pieces agree at the junction). "
        f"Solve $f(x) = {fmt(s['target_y'])}$: (a) in the quadratic region, (b) in the linear region, (c) collect all solutions and check each lies in its region."
        f"{_constraint_note(meta['constraint'])}"
    )
    hints = (
        "Solve each piece's equation separately, then discard roots outside that piece's region — a root from the wrong piece is extraneous.",
    )
    steps = [
        f"(a) Quadratic region ($x < {fmt(c_j)}$): $f(x) = {fmt(s['target_y'])}$ is a quadratic in $x$; its roots in this region are the solutions listed below that lie left of ${fmt(c_j)}$.",
        f"(b) Linear region ($x \\ge {fmt(c_j)}$): solve {line_txt} $= {fmt(s['target_y'])}$ linearly and keep the root only if it lies at or right of ${fmt(c_j)}$.",
        f"(c) All solutions: $x \\in \\{{{', '.join(fmt(v) for v in s['solutions'])}\\}}$ (each verified in its own piece).",
    ]
    answer = f"$x \\in \\{{{', '.join(fmt(v) for v in s['solutions'])}\\}}$"
    return statement, hints, tuple(steps), answer


def _build_qf_recurrence(s, meta):
    r_rate = s["rec_r"]
    statement = (
        f"A logistic recurrence is $x_{{n+1}} = {fmt(r_rate)}x_n(1-x_n)$. "
        f"(a) Find its fixed points by solving the resulting quadratic (factor it). "
        f"(b) Using $f'(x) = {fmt(r_rate)}(1-2x)$ for $f(x) = {fmt(r_rate)}x(1-x)$, classify each fixed point's stability ($|f'(x^*)| < 1$ stable)."
        f"{_constraint_note(meta['constraint'])}"
    )
    hints = (
        "Fixed points solve $x = rx(1-x)$: rearranged, $x(rx - (r-1)) = 0$ after factoring out $x$. Stability is the derivative test at each root.",
    )
    steps = (
        f"(a) $x = {fmt(r_rate)}x(1-x) \\Rightarrow x\\left({fmt(r_rate)}x - ({fmt(r_rate - 1)})\\right) = 0$ after rearrangement/factoring: fixed points $x = 0$ and $x = {fmt(s['fixed_nonzero'])}$.",
        f"(b) $f'(0) = {fmt(s['deriv_at_zero'])}$ ($|f'|>1$: unstable); $f'({fmt(s['fixed_nonzero'])}) = {fmt(s['deriv_at_fixed'])}$ ($|f'|<1$: stable).",
    )
    answer = f"fixed points $0$ (unstable) and ${fmt(s['fixed_nonzero'])}$ (stable)"
    return statement, hints, steps, answer


# --------------------------------------------------------------------------
# dispatch + public entry point
# --------------------------------------------------------------------------

_BUILDERS: dict[str, dict[str, Callable]] = {
    "markov_2state": {
        "linear_system": _build_markov_linear_system,
        "eigen": _build_markov_eigen,
        "closed_form": _build_markov_closed_form,
        "recurrence": _build_markov_recurrence,
    },
    "recurrence_2d": {
        "eigen": _build_recurrence_eigen,
        "closed_form": _build_recurrence_closed_form,
        "geometric": _build_recurrence_geometric,
        "linear_system": _build_recurrence_linear_system,
    },
    "rational_function": {
        "graph": _build_rational_graph,
        "sign_chart": _build_rational_sign_chart,
        "partial_fractions": _build_rational_partial_fractions,
        "evaluation": _build_rational_evaluation,
        "limit_at_hole": _build_rational_limit_at_hole,
        "derivative": _build_rational_derivative,
    },
    "exp_log_function": {
        "graph": _build_exp_graph,
        "equation": _build_exp_equation,
        "inverse": _build_exp_inverse,
        "growth": _build_exp_growth,
        "derivative": _build_exp_derivative,
        "integral": _build_exp_integral,
    },
    "trig_function": {
        "graph": _build_trig_graph,
        "evaluation": _build_trig_evaluation,
        "equation": _build_trig_equation,
        "modeling": _build_trig_modeling,
        "derivative": _build_trig_derivative,
        "integral": _build_trig_integral,
        "tangent_graph": _build_trig_tangent_graph,
        "identity": _build_trig_identity,
    },
    "seq_series": {
        "identify": _build_seq_identify,
        "closed_form": _build_seq_closed_form,
        "sum": _build_seq_sum,
        "equation": _build_seq_equation,
    },
    "polynomial": {
        "critical_points": _build_poly_critical_points,
        "tangent_line": _build_poly_tangent_line,
        "optimization": _build_poly_optimization,
        "integral": _build_poly_integral,
        "division": _build_poly_division,
    },
    "piecewise_function": {
        "limits": _build_pw_limits,
        "continuity": _build_pw_continuity,
        "derivative_at_junction": _build_pw_derivative_at_junction,
        "parameter_continuity": _build_pw_parameter_continuity,
    },
    "area_between_curves": {
        "area": _build_area_area,
        "average_difference": _build_area_average_difference,
        "intersections": _build_area_intersections,
        "setup_integral": _build_area_setup_integral,
    },
    "ode_model": {
        "solve": _build_ode_solve,
        "slope_at_point": _build_ode_slope_at_point,
        "long_term": _build_ode_long_term,
        "doubling_time": _build_ode_doubling_time,
    },
    "exponents": {
        "simplify": _build_exp_simplify,
        "evaluate": _build_exp_evaluate,
        "missing_exponent": _build_exp_missing_exponent,
        "equivalent": _build_exp_equivalent,
        "expansion": _build_exp_expansion,
    },
    "radicals": {
        "simplify": _build_rad_simplify,
        "product": _build_rad_product,
        "quotient": _build_rad_quotient,
        "rationalize": _build_rad_rationalize,
    },
    "logarithms": {
        "expand": _build_log_expand,
        "condense": _build_log_condense,
        "evaluate": _build_log_evaluate,
        "equation": _build_log_equation,
    },
    "financial_math": {
        "amount": _build_fin_amount,
        "rate": _build_fin_rate,
        "time": _build_fin_time,
        "compare": _build_fin_compare,
    },
    "quantities": {
        "scientific_notation": _build_q_scientific,
        "unit_conversion": _build_q_units,
        "rounding_error": _build_q_rounding_error,
        "number_bases": _build_q_bases,
    },
    "analytic_geometry": {
        "line_equation": _build_an_line_equation,
        "circle_equation": _build_an_circle_equation,
        "distance": _build_an_distance,
        "intersection": _build_an_intersection,
        "linear_system": _build_an_linear_system,
    },
    "plane_geometry": {
        "triangle_metrics": _build_plane_triangle,
        "similarity": _build_plane_similarity,
        "circle_metrics": _build_plane_circle,
        "transformation": _build_plane_transformation,
        "tiling": _build_plane_tiling,
    },
    "solid_geometry": {
        "volume": _build_solid_volume,
        "surface_area": _build_solid_surface,
        "similar_solids": _build_solid_similar,
        "inscribed": _build_solid_inscribed,
        "orthogonal_views": _build_solid_views,
    },
    "counting_probability": {
        "counting": _build_cp_counting,
        "probability": _build_cp_probability,
        "conditional_probability": _build_cp_conditional,
    },
    "statistics": {
        "measures": _build_stats_measures,
        "quartiles": _build_stats_quartiles,
        "frequency_table": _build_stats_frequency,
        "sampling_method": _build_stats_sampling,
    },
    "quadratic_fusion": {
        "with_trig": _build_quadratic_fusion_generic,
        "with_exponentials": _build_quadratic_fusion_generic,
        "with_logarithms": _build_quadratic_fusion_generic,
        "with_radicals": _build_quadratic_fusion_generic,
        "with_exponents": _build_quadratic_fusion_generic,
        "with_modular": _build_quadratic_fusion_generic,
        "with_rational": _build_quadratic_fusion_generic,
        "with_composition": _build_quadratic_fusion_generic,
        "with_sequences": _build_qf_sequences,
        "with_finance": _build_qf_finance,
        "with_analytic": _build_qf_analytic,
        "with_geometry": _build_qf_geometry,
        "with_solids": _build_qf_solids,
        "with_counting": _build_qf_counting,
        "with_statistics": _build_qf_statistics,
        "with_piecewise": _build_qf_piecewise,
        "with_recurrence": _build_qf_recurrence,
    },
    "fused_problem": {
        "finance_sequences": _build_fused_finance_sequences,
        "geometry_trig_area": _build_fused_geometry_trig_area,
        "analytic_radical_area": _build_fused_analytic_radical_area,
        "counting_probability_urn": _build_fused_counting_probability_urn,
        "statistics_probability": _build_fused_statistics_probability,
        "exponents_radicals": _build_fused_exponents_radicals,
        "logs_exponents_equation": _build_fused_logs_exponents_equation,
        "quadratic_analytic_intersection": _build_fused_quadratic_analytic,
        "composition_quadratic_equation": _build_fused_composition_quadratic,
        "finance_log_doubling": _build_fused_finance_log_doubling,
        "similarity_scaling": _build_fused_similarity_scaling,
    },
    "modular_function": {
        "graph_features": _build_mod_graph_features,
        "equation": _build_mod_equation,
        "inequality": _build_mod_inequality,
        "values": _build_mod_values,
    },
    "quadratic": {
        "vertex_graph": _build_quad_vertex_graph,
        "roots": _build_quad_roots,
        "optimization_interval": _build_quad_optimization_interval,
        "equation_value": _build_quad_equation_value,
    },
    "affine_function": {
        "slope_intercept": _build_aff_slope_intercept,
        "parallel_perpendicular": _build_aff_parallel_perp,
        "zero_monotonic": _build_aff_zero_monotonic,
        "table_values": _build_aff_table_values,
    },
    "function_composition": {
        "composition_formula": _build_comp_formula,
        "composition_evaluate": _build_comp_evaluate,
        "composition_equation": _build_comp_equation,
    },
}

_SAMPLERS: dict[str, Callable] = {
    "markov_2state": _sample_markov,
    "recurrence_2d": _sample_recurrence,
    "rational_function": _sample_rational,
    "exp_log_function": _sample_exp_log,
    "trig_function": _sample_trig,
    "seq_series": _sample_seq,
    "polynomial": _sample_polynomial,
    "piecewise_function": _sample_piecewise,
    "area_between_curves": _sample_area,
    "ode_model": _sample_ode,
    "exponents": _sample_exponents,
    "radicals": _sample_radicals,
    "logarithms": _sample_logarithms,
    "financial_math": _sample_financial,
    "quantities": _sample_quantities,
    "analytic_geometry": _sample_analytic,
    "plane_geometry": _sample_plane,
    "solid_geometry": _sample_solid,
    "counting_probability": _sample_counting_probability,
    "statistics": _sample_statistics,
    "fused_problem": _sample_fused,
    "quadratic_fusion": _sample_quadratic_fusion,
    "modular_function": _sample_modular,
    "quadratic": _sample_quadratic,
    "affine_function": _sample_affine,
    "function_composition": _sample_composition,
}

_PARAMETERISERS: dict[str, Callable] = {
    "markov_2state": _markov_parameters,
    "recurrence_2d": _recurrence_parameters,
    "rational_function": _rational_parameters,
    "exp_log_function": _exp_parameters,
    "trig_function": _trig_parameters,
    "seq_series": _seq_parameters,
    "polynomial": _polynomial_parameters,
    "piecewise_function": _piecewise_parameters,
    "area_between_curves": _area_parameters,
    "ode_model": _ode_parameters,
    "exponents": _exponents_parameters,
    "radicals": _radicals_parameters,
    "logarithms": _logarithms_parameters,
    "financial_math": _financial_parameters,
    "quantities": _quantities_parameters,
    "analytic_geometry": _analytic_parameters,
    "plane_geometry": _plane_parameters,
    "solid_geometry": _solid_parameters,
    "counting_probability": _counting_parameters,
    "statistics": _statistics_parameters,
    "fused_problem": _fused_parameters,
    "quadratic_fusion": _quadratic_fusion_parameters,
    "modular_function": _modular_parameters,
    "quadratic": _quadratic_parameters,
    "affine_function": _affine_parameters,
    "function_composition": _composition_parameters,
}


def generate_item(
    seed: int,
    structure: str,
    lens: str | None = None,
    constraint: str | None = None,
    difficulty: int = 2,
    lang: str = "en",
) -> Item:
    """Generate one oracle-verified item.

    ``(seed, structure, lens, constraint, difficulty, lang)`` fully determines
    the item — replaying those values regenerates it byte-for-byte.
    Non-English generation currently covers the fused_problem templates
    (the `--fuvest` path) and quadratic; other structures raise for lang != "en".
    """
    from .oracle import verify_item  # deferred: oracle imports nothing from here at module level

    if structure not in STRUCTURE_LENSES:
        raise ValueError(f"unknown structure {structure!r}; valid: {sorted(STRUCTURE_LENSES)}")
    # resolve omitted roles deterministically from the seed
    resolver = random.Random(f"resolve|v{GENERATOR_VERSION}|{seed}|{structure}|{lens}|{constraint}")
    if lens is None:
        lens = resolver.choice(STRUCTURE_LENSES[structure])
    if constraint is None:
        constraint = resolver.choice(STRUCTURE_CONSTRAINTS[structure]) \
            if resolver.random() < 0.5 else DEFAULT_CONSTRAINT[structure]
    if lens not in STRUCTURE_LENSES[structure]:
        raise ValueError(
            f"lens {lens!r} is not valid for structure {structure!r}; "
            f"valid lenses: {', '.join(STRUCTURE_LENSES[structure])}"
        )
    if constraint not in STRUCTURE_CONSTRAINTS[structure]:
        raise ValueError(
            f"constraint {constraint!r} is not valid for structure {structure!r}; "
            f"valid constraints: {', '.join(STRUCTURE_CONSTRAINTS[structure])}"
        )
    if difficulty not in (1, 2, 3):
        raise ValueError(f"difficulty must be 1, 2 or 3, got {difficulty!r}")
    if lang not in SUPPORTED_LANGS:
        raise ValueError(f"lang must be one of {SUPPORTED_LANGS}, got {lang!r}")
    if lang != "en" and structure not in LANG_SUPPORTED_STRUCTURES:
        raise ValueError(
            f"lang={lang!r} is currently supported only for fused_problem and quadratic items "
            f"(the --fuvest path); structure {structure!r} is English-only for now"
        )

    # --- constrained sampling with rejection (degenerate cases never ship)
    rng = random.Random(
        f"v{GENERATOR_VERSION}|{seed}|{structure}|{lens}|{constraint}|d{difficulty}"
    )
    last_error: Exception | None = None
    for _attempt in range(20):
        try:
            sampled = _SAMPLERS[structure](rng, difficulty, constraint, lens)
            break
        except GenerationError as exc:  # draw fresh parameters and retry
            last_error = exc
    else:
        raise GenerationError(
            f"could not sample {structure}/{lens}/{constraint} at difficulty {difficulty}"
        ) from last_error

    statement, hints, steps, answer = _BUILDERS[structure][lens](sampled, {
        "constraint": constraint,
        "lang": lang,
    })
    tags: dict[str, Any] = {
        "difficulty": int(difficulty),
        "bridge_type": BRIDGE_TYPE.get(lens, "representation"),
    }
    if sampled.get("concepts"):
        tags["concepts"] = list(sampled["concepts"])
        tags["blocks"] = list(sampled["blocks"])
        tags["primary_block"] = int(sampled["primary_block"])
    if lang != "en":
        tags["lang"] = lang
    item = Item(
        seed=int(seed),
        structure_concept=structure,
        lens_concept=lens,
        constraint_concept=constraint,
        parameters=_PARAMETERISERS[structure](sampled),
        statement=statement,
        hints=tuple(hints),
        solution_steps=tuple(steps),
        answer=answer,
        checks=(),
        tags=tags,
    )
    verified_checks = verify_item(item)  # raises VerificationError if degenerate
    return item.with_checks(tuple(verified_checks))
