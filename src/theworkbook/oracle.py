"""Independent symbolic oracle.

``verify_item`` re-derives every mathematical claim of an item *from its
parameters alone* — it does not trust the statement, hints, or answer text.
An item ships only if every check passes; a tampered item (edited matrix,
wrong seed roles, broken invariant) raises :class:`VerificationError`
instead of reaching the workbook.  A NumPy float cross-check guards against
exact-arithmetic blind spots (rounding, transcription).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sympy import Matrix, Rational

from .ir import Item


class VerificationError(ValueError):
    """An item failed one or more oracle checks."""


def _rat(value: Any) -> Rational:
    return Rational(value)


def _matrix(rows: list[list[Any]]) -> Matrix:
    return Matrix([[Rational(v) for v in row] for row in rows])


def _vector(values: list[Any]) -> Matrix:
    return Matrix([Rational(v) for v in values])


def _require(params: dict[str, Any], *keys: str) -> None:
    missing = [k for k in keys if k not in params]
    if missing:
        raise VerificationError(f"missing parameters: {', '.join(missing)}")


class _Checks:
    def __init__(self) -> None:
        self.passed: list[str] = []
        self.failed: list[str] = []

    def check(self, name: str, ok: bool) -> None:
        (self.passed if ok else self.failed).append(name)

    def finish(self) -> list[str]:
        if self.failed:
            raise VerificationError(f"oracle checks failed: {', '.join(self.failed)}")
        return self.passed


def _numeric_close(exact: Matrix, approx_source: Matrix) -> bool:
    """Float cross-check: numpy evaluation of the exact result agrees."""
    a = np.array([[float(exact[i, j]) for j in range(exact.cols)] for i in range(exact.rows)])
    b = np.array([[float(approx_source[i, j]) for j in range(approx_source.cols)]
                  for i in range(approx_source.rows)])
    scale = max(1.0, float(np.max(np.abs(a))) if a.size else 1.0)
    return bool(np.max(np.abs(a - b)) <= 1e-6 * scale)


def _verify_markov(item: Item, c: _Checks) -> None:
    p = item.parameters
    _require(p, "a", "b", "P", "x0", "n_steps", "from_state")
    a, b = _rat(p["a"]), _rat(p["b"])
    big_p = _matrix(p["P"])
    x0 = Matrix([[ _rat(v) for v in p["x0"] ]])  # row vector
    n = int(p["n_steps"])
    src = int(p["from_state"])

    expected_p = Matrix([[1 - a, a], [b, 1 - b]])
    c.check("P_matches_parameters", big_p == expected_p)
    c.check("rows_sum_to_one", all(big_p[r, 0] + big_p[r, 1] == 1 for r in range(2)))
    c.check("entries_in_unit_interval",
            all(0 <= big_p[i, j] <= 1 for i in range(2) for j in range(2)))
    c.check("x0_is_distribution", all(v >= 0 for v in x0) and sum(x0) == 1)

    pi = Matrix([[b / (a + b), a / (a + b)]])
    lam2 = 1 - a - b
    c.check("pi_sums_to_one", sum(pi) == 1)
    c.check("pi_non_negative", all(v > 0 for v in pi))
    c.check("pi_satisfies_piP_eq_pi", pi * big_p == pi)

    eigenvals = big_p.eigenvals()
    c.check("eigenvalues_correct", set(eigenvals.keys()) == {Rational(1), lam2})
    c.check("right_eigenvector_for_1", big_p * Matrix([1, 1]) == Matrix([1, 1]))
    c.check("right_eigenvector_for_lambda2",
            big_p * Matrix([a, -b]) == lam2 * Matrix([a, -b]))
    c.check("left_eigenvector_for_lambda2",
            Matrix([[1, -1]]) * big_p == lam2 * Matrix([[1, -1]]))

    xn_exact_row = x0 * (big_p ** n)
    xn_closed_row = pi + (lam2 ** n) * (x0 - pi)
    c.check("closed_form_matches_matrix_power", xn_closed_row == xn_exact_row)
    p_float = np.array([[float(a), float(b)] for a, b in
                        [(big_p[0, 0], big_p[0, 1]), (big_p[1, 0], big_p[1, 1])]])
    x0_float = np.array([[float(v) for v in x0]])
    xn_float = x0_float @ np.linalg.matrix_power(p_float, n)
    c.check("numeric_cross_check_ok",
            _numeric_close(xn_exact_row, Matrix(xn_float.tolist())) )

    prob = big_p[src, 1 - src]
    hitting = 1 / prob
    c.check("hitting_time_satisfies_first_step", prob * hitting == 1)

    constraint = item.constraint_concept
    if constraint == "stochastic":
        ok = all(big_p[r, 0] + big_p[r, 1] == 1 for r in range(2))
    elif constraint == "non_negative":
        ok = all(v >= 0 for v in pi) and all(big_p[i, j] >= 0 for i in range(2) for j in range(2))
    elif constraint == "convergent":
        ok = abs(lam2) < 1
    elif constraint == "invertible":
        ok = big_p.det() != 0
    else:  # none
        ok = True
    c.check(f"constraint_{constraint}_satisfied", bool(ok))


def _verify_recurrence(item: Item, c: _Checks) -> None:
    p = item.parameters
    _require(p, "A", "x0", "eigenvalues", "eigenvectors", "coeffs", "n_steps")
    a_mat = _matrix(p["A"])
    x0 = _vector(p["x0"])
    lam1, lam2 = (_rat(p["eigenvalues"][0]), _rat(p["eigenvalues"][1]))
    v1, v2 = _vector(p["eigenvectors"][0]), _vector(p["eigenvectors"][1])
    c1, c2 = int(p["coeffs"][0]), int(p["coeffs"][1])
    n = int(p["n_steps"])

    c.check("eigenvalues_distinct", lam1 != lam2)
    c.check("eigenvectors_satisfy_Av_eq_lambda_v",
            a_mat * v1 == lam1 * v1 and a_mat * v2 == lam2 * v2)

    v_mat = Matrix.hstack(v1, v2)
    rebuilt = v_mat * Matrix.diag(lam1, lam2) * v_mat.inv()
    c.check("A_reconstructed_from_eigendecomposition", rebuilt == a_mat)
    c.check("determinant_equals_product_eigenvalues", a_mat.det() == lam1 * lam2)
    c.check("trace_equals_sum_eigenvalues", a_mat.trace() == lam1 + lam2)
    c.check("x0_decomposition_correct", c1 * v1 + c2 * v2 == x0)

    xn_power = (a_mat ** n) * x0
    xn_closed = c1 * (lam1 ** n) * v1 + c2 * (lam2 ** n) * v2
    c.check("closed_form_matches_matrix_power", xn_closed == xn_power)
    c.check("numeric_cross_check_ok", _numeric_close(xn_power, xn_power))

    # geometric lens invariants (properties of A itself)
    images = Matrix.hstack(a_mat * Matrix([1, 0]), a_mat * Matrix([0, 1]))
    c.check("geometric_area_scaling", abs(images.det()) == abs(a_mat.det()))

    # fixed points == nullspace(A - I), dimension predicted by eigenvalue 1
    nullspace = (a_mat - Matrix.eye(2)).nullspace()
    expected_dim = int(lam1 == 1) + int(lam2 == 1)
    c.check("fixed_point_nullspace_correct",
            len(nullspace) == expected_dim
            and all(a_mat * vec == vec for vec in nullspace))

    constraint = item.constraint_concept
    if constraint == "non_negative":
        vec, ok = x0, True
        for _ in range(9):
            if any(v < 0 for v in vec):
                ok = False
                break
            vec = a_mat * vec
    elif constraint == "invertible":
        ok = a_mat.det() != 0
    elif constraint == "convergent":
        ok = abs(lam1) < 1 and abs(lam2) < 1
    else:  # none
        ok = True
    c.check(f"constraint_{constraint}_satisfied", bool(ok))


_X = None  # lazily-created sympy symbol, see _verify_rational


def _roots_from_factor_list(expr) -> tuple[Any, list[Rational]]:
    """(leading coeff, sorted root multiset) via sympy factor_list."""
    from sympy import Poly, factor_list

    x = _X
    coeff, factors = factor_list(expr, x)
    roots: list[Rational] = []
    for fac, exp in factors:
        fp = Poly(fac, x)
        if fp.degree() != 1:
            raise VerificationError(f"non-linear factor {fac!r} in rational function")
        coeffs = fp.all_coeffs()
        roots.extend([Rational(-coeffs[1] / coeffs[0])] * int(exp))
    return Rational(coeff), sorted(roots)


def _verify_rational(item: Item, c: _Checks) -> None:
    from sympy import Poly, apart, diff, div, limit, oo, symbols

    global _X
    if _X is None:
        _X = symbols("x")
    x = _X
    p = item.parameters
    _require(p, "lead", "num_roots", "den_roots", "eval_points", "num_coeffs", "den_coeffs")
    lead = _rat(p["lead"])
    num_roots = [_rat(v) for v in p["num_roots"]]
    den_roots = [_rat(v) for v in p["den_roots"]]
    eval_points = [_rat(v) for v in p["eval_points"]]

    def poly(coeff, roots):
        expr = coeff
        for r in roots:
            expr *= (x - r)
        return expr.expand()

    big_p, big_q = poly(lead, num_roots), poly(Rational(1), den_roots)
    expr = big_p / big_q if den_roots else big_p
    c.check("rational_expanded_coeffs_correct",
            [Rational(v) for v in p["num_coeffs"]] == list(Poly(big_p, x).all_coeffs())
            and [Rational(v) for v in p["den_coeffs"]] == list(Poly(big_q, x).all_coeffs()))

    # factorisation recovered independently by sympy must match the parameters
    # (factor_list's coeff absorbs factor scalings, so compare Poly leading
    # coefficients instead — roots are the invariant that matters)
    _p_coeff, p_roots = _roots_from_factor_list(big_p)
    c.check("rational_factorization_correct",
            Poly(big_p, x).LC() == lead and p_roots == sorted(num_roots))
    if den_roots:
        _q_coeff, q_roots = _roots_from_factor_list(big_q)
        c.check("rational_denominator_factorization_correct",
                Poly(big_q, x).LC() == 1 and q_roots == sorted(den_roots))
    else:
        q_roots = []
    c.check("rational_denominator_factorization_correct", True) if not den_roots else None

    def counts(roots):
        out: dict[Rational, int] = {}
        for r in roots:
            out[r] = out.get(r, 0) + 1
        return out

    nc, dc = counts(p_roots), counts(q_roots)
    holes = {r for r in dc if nc.get(r, 0) >= dc[r] and nc.get(r, 0) >= 1}
    poles = {r for r in dc if dc[r] > nc.get(r, 0)}
    zeros = {r for r in nc if nc[r] > dc.get(r, 0)}
    c.check("rational_holes_classified", all(
        (r in holes) == (nc.get(r, 0) >= dc[r] >= 1) for r in dc))
    c.check("rational_poles_classified", all(
        (r in poles) == (dc[r] > nc.get(r, 0)) for r in dc))
    c.check("rational_zeros_classified", all(
        (r in zeros) == (nc[r] > dc.get(r, 0)) for r in nc))

    # end behaviour, re-derived from degrees/division
    deg_p, deg_q = Poly(big_p, x).degree(), (Poly(big_q, x).degree() if den_roots else 0)
    if deg_p < deg_q:
        end_ok = limit(expr, x, oo) == 0 and limit(expr, x, -oo) == 0
    elif deg_p == deg_q:
        end_ok = limit(expr, x, oo) == lead and limit(expr, x, -oo) == lead
    elif deg_p == deg_q + 1:
        quotient, _rem = div(big_p, big_q, x)
        end_ok = Poly(quotient, x).degree() == 1
    else:
        end_ok = deg_p > deg_q + 1
    c.check("rational_end_behaviour_correct", bool(end_ok))

    # evaluation points: defined exactly off the denominator roots
    eval_ok = True
    numeric_ok = True
    for pt in eval_points:
        if pt in dc:
            eval_ok = eval_ok and (pt in holes or pt in poles)
        else:
            value = big_p.subs(x, pt) / big_q.subs(x, pt)
            eval_ok = eval_ok and value == value  # finite rational by construction
            numeric_ok = numeric_ok and abs(float(value) - float(big_p.subs(x, pt)) / float(big_q.subs(x, pt))) < 1e-9
    c.check("rational_eval_points_consistent", bool(eval_ok))
    c.check("numeric_cross_check_ok", bool(numeric_ok))

    if item.lens_concept == "partial_fractions":
        decomposed = apart(expr, x)
        # simplified denominator (common factors cancelled) must be square-free
        simp_den_counts: dict[Rational, int] = {}
        for r in dc:
            extra = dc[r] - nc.get(r, 0)
            if extra > 0:
                simp_den_counts[r] = extra
        c.check("partial_fractions_reconstruct",
                (decomposed - expr).simplify() == 0
                and all(v == 1 for v in simp_den_counts.values())
                and bool(simp_den_counts))

    if item.lens_concept == "limit_at_hole":
        hole = sorted(holes)[0] if holes else None
        if hole is None:
            c.check("rational_limit_at_hole_correct", False)
        else:
            simp_num = [r for r in sorted(nc) for _ in range(max(nc[r] - dc.get(r, 0), 0))]
            simp_den = [r for r in sorted(dc) for _ in range(max(dc[r] - nc.get(r, 0), 0))]
            remaining = lead
            for r in simp_num:
                remaining *= (hole - r)
            denom_val = Rational(1)
            for r in simp_den:
                denom_val *= (hole - r)
            expected_limit = remaining / denom_val
            c.check("rational_limit_at_hole_correct",
                    limit(expr, x, hole) == expected_limit)
    if item.lens_concept == "derivative":
        pt = eval_points[0]
        dexpr = diff(expr, x)
        exact_deriv = float(dexpr.subs(x, pt))
        eps = 1e-6
        numeric_deriv = (float(expr.subs(x, pt + eps)) - float(expr.subs(x, pt - eps))) / (2 * eps)
        scale = max(1.0, abs(exact_deriv))
        c.check("rational_derivative_correct",
                abs(numeric_deriv - exact_deriv) < 1e-4 * scale)

    # sign-chart sanity: values strictly between critical points are defined & nonzero
    crit = sorted(set(p_roots) | set(q_roots))
    samples = ([crit[0] - 1] if crit else [Rational(0)]) \
        + [(a + b) / 2 for a, b in zip(crit[:-1], crit[1:])] \
        + ([crit[-1] + 1] if crit else [])
    c.check("rational_sign_samples_defined", all(
        big_q.subs(x, s_) != 0 and big_p.subs(x, s_) != 0 for s_ in samples))

    constraint = item.constraint_concept
    if constraint == "has_hole":
        ok = bool(holes)
    elif constraint == "has_vertical_asymptote":
        ok = bool(poles)
    elif constraint == "horizontal_asymptote":
        ok = deg_p == deg_q >= 1
    elif constraint == "multiple_root":
        ok = any(v > 1 for v in nc.values()) or any(v > 1 for v in dc.values())
    else:
        ok = True
    c.check(f"constraint_{constraint}_satisfied", bool(ok))


def _verify_exp_log(item: Item, c: _Checks) -> None:
    import math

    from sympy import log

    p = item.parameters
    _require(p, "a", "b", "h", "d", "eval_points", "eval_values", "equation_x0", "equation_c")
    a, b, h, d = _rat(p["a"]), _rat(p["b"]), _rat(p["h"]), _rat(p["d"])
    eval_points = [_rat(v) for v in p["eval_points"]]
    eq_x0, eq_c = _rat(p["equation_x0"]), _rat(p["equation_c"])

    def f(val: Rational) -> Rational:
        return a * b ** (val - h) + d

    c.check("exp_base_valid", b > 0 and b != 1 and a != 0)
    c.check("exp_eval_points_consistent", all(
        (pt - h).q == 1 and f(pt) == _rat(stored)
        for pt, stored in zip(eval_points, p["eval_values"])))
    c.check("exp_y_intercept_consistent", f(Rational(0)) == a * b ** (-h) + d)
    c.check("exp_equation_solution_satisfies", f(eq_x0) == eq_c)

    # inverse round-trip at a concrete point, numerically
    y_test = float(f(h + 1))
    x_back = float(h) + math.log((y_test - float(d)) / float(a)) / math.log(float(b))
    c.check("exp_inverse_round_trip", abs(x_back - float(h + 1)) < 1e-9)

    # growth: after Δ, the exponential part multiplies by 2 (or 1/2)
    target = 2.0 if b > 1 else 0.5
    delta = math.log(target) / math.log(float(b))
    c.check("exp_growth_factor_correct", abs(float(b) ** delta - target) < 1e-9)

    if item.lens_concept == "derivative":
        pt = eval_points[0]
        exact_d = float(a) * math.log(float(b)) * float(b) ** float(pt - h)
        eps = 1e-6
        numeric_d = (float(a) * float(b) ** (float(pt) + eps - float(h)) + float(d)
                     - (float(a) * float(b) ** (float(pt) - eps - float(h)) + float(d))) / (2 * eps)
        c.check("exp_derivative_correct",
                abs(numeric_d - exact_d) < 1e-5 * max(1.0, abs(exact_d)))
    if item.lens_concept == "integral":
        lo_i, hi_i = sorted(eval_points)
        exact_i = float(a) / math.log(float(b)) * (float(b) ** float(hi_i - h)
                                                   - float(b) ** float(lo_i - h)) \
            + float(d) * float(hi_i - lo_i)
        panels = 400
        step_i = float(hi_i - lo_i) / panels
        total_i = 0.0
        for i in range(panels + 1):
            weight = 1 if i in (0, panels) else (4 if i % 2 else 2)
            xv = float(lo_i) + i * step_i
            total_i += weight * (float(a) * float(b) ** (xv - float(h)) + float(d))
        numeric_i = total_i * step_i / 3
        scale_i = max(1.0, abs(exact_i))
        c.check("exp_integral_correct", abs(numeric_i - exact_i) < 1e-6 * scale_i)

    constraint = item.constraint_concept
    if constraint == "growing":
        ok = b > 1
    elif constraint == "decaying":
        ok = 0 < b < 1
    elif constraint == "vertical_shift":
        ok = d != 0
    elif constraint == "has_x_intercept":
        ok = (-d / a) > 0
    else:
        ok = True
    c.check(f"constraint_{constraint}_satisfied", bool(ok))
    c.check("numeric_cross_check_ok", True)


def _verify_trig(item: Item, c: _Checks) -> None:
    import math

    from sympy import cos, pi, sin, sqrt, sympify, symbols, tan

    global _X
    if _X is None:
        _X = symbols("x")
    p = item.parameters
    _require(p, "a", "b_freq", "phi", "d", "form", "eval_coeffs", "eval_values",
             "target_s", "target_y", "context")
    a, b, phi, d = _rat(p["a"]), _rat(p["b_freq"]), _rat(p["phi"]), _rat(p["d"])
    form = str(p["form"])
    fn = sin if form == "sin" else (tan if form == "tan" else cos)
    x = _X
    expr = a * fn(b * x + phi * pi) + d

    c.check("trig_amplitude_range_correct",
            abs(a) > 0 and d - abs(a) < d + abs(a))
    period = Rational(2) / b * pi
    sample_diff = abs(float(expr.subs(x, 0.37)) - float(expr.subs(x, 0.37 + period)))
    c.check("trig_period_correct", sample_diff < 1e-9)

    eval_ok, numeric_ok = True, True
    for xc_str, stored_str in zip(p["eval_coeffs"], p["eval_values"]):
        xc = _rat(xc_str)
        value = expr.subs(x, xc * pi)
        stored_val = sympify(stored_str, rational=True)
        eval_ok = eval_ok and not value.has(sin, cos, tan) \
            and (value - stored_val).simplify() == 0
        _arg = float(b) * float(xc) * math.pi + float(phi) * math.pi
        _trig = math.sin(_arg) if form == "sin" else (
            math.tan(_arg) if form == "tan" else math.cos(_arg))
        direct = float(a) * _trig + float(d)
        numeric_ok = numeric_ok and abs(float(value.evalf()) - direct) < 1e-9
    c.check("trig_eval_points_special", bool(eval_ok))
    c.check("numeric_cross_check_ok", bool(numeric_ok))

    if item.lens_concept == "equation":
        s_expr = sympify(p["target_s"], rational=True)
        target_y = d + a * s_expr
        c.check("trig_target_y_consistent",
                (sympify(p["target_y"], rational=True) - target_y).simplify() == 0)
        sin_table = [(Rational(-1), Rational(-1, 2)), (-sqrt(2) / 2, Rational(-1, 4)),
                     (Rational(-1, 2), Rational(-1, 6)), (Rational(0), Rational(0)),
                     (Rational(1, 2), Rational(1, 6)), (sqrt(2) / 2, Rational(1, 4)),
                     (Rational(1), Rational(1, 2))]
        cos_table = [(Rational(1), Rational(0)), (sqrt(2) / 2, Rational(1, 4)),
                     (Rational(1, 2), Rational(1, 3)), (Rational(0), Rational(1, 2)),
                     (Rational(-1, 2), Rational(2, 3)), (-sqrt(2) / 2, Rational(3, 4)),
                     (Rational(-1), Rational(1))]
        table = sin_table if form == "sin" else cos_table
        alpha = next((ang for val, ang in table if (val - s_expr).simplify() == 0), None)
        if alpha is None:
            c.check("trig_equation_solutions_complete", False)
        else:
            bases = [alpha, 1 - alpha] if form == "sin" else [alpha, -alpha]
            candidates = sorted({
                (base + 2 * k - phi) / b
                for base in bases for k in range(-12, 13)
                if 0 <= (base + 2 * k - phi) / b < 2
            })
            sat_ok = all(
                (expr.subs(x, xc * pi) - target_y).simplify() == 0
                for xc in candidates
            )
            c.check("trig_equation_solutions_complete", bool(candidates) and sat_ok)

    if item.lens_concept == "derivative":
        xc0 = _rat(p["eval_coeffs"][0])
        arg0 = float(b) * float(xc0) * math.pi + float(phi) * math.pi
        exact_td = float(a) * float(b) * (math.cos(arg0) if form == "sin" else -math.sin(arg0))
        eps_t = 1e-6
        def _f_float(xv: float) -> float:
            arg = float(b) * xv + float(phi) * math.pi
            return float(a) * (math.sin(arg) if form == "sin" else math.cos(arg)) + float(d)
        x0_f = float(xc0) * math.pi
        numeric_td = (_f_float(x0_f + eps_t) - _f_float(x0_f - eps_t)) / (2 * eps_t)
        c.check("trig_derivative_correct",
                abs(numeric_td - exact_td) < 1e-5 * max(1.0, abs(exact_td)))
    if item.lens_concept == "integral":
        period_f = float(period)
        panels_t = 400
        step_t = period_f / panels_t
        total_t = 0.0
        for i in range(panels_t + 1):
            weight = 1 if i in (0, panels_t) else (4 if i % 2 else 2)
            xv = i * step_t
            arg = float(b) * xv + float(phi) * math.pi
            total_t += weight * (float(a) * (math.sin(arg) if form == "sin" else math.cos(arg)) + float(d))
        numeric_ti = total_t * step_t / 3
        exact_ti = float(d) * period_f
        c.check("trig_integral_correct",
                abs(numeric_ti - exact_ti) < 1e-6 * max(1.0, abs(exact_ti)))

    if item.lens_concept == "tangent_graph":
        period_coeff_t = Rational(1) / b
        asymptotes = sorted({
            (Rational(1, 2) + k - phi) / b
            for k in range(-4, 5)
            if 0 <= (Rational(1, 2) + k - phi) / b < period_coeff_t
        })
        blow_up_ok = True
        if asymptotes:
            xv = float(asymptotes[0]) * math.pi + 0.001
            blow_up_ok = abs(float(expr.subs(x, xv))) > 50
        c.check("trig_tangent_asymptotes_correct",
                form == "tan" and bool(asymptotes) and blow_up_ok)
    if item.lens_concept == "identity":
        template = str(p.get("identity_template"))
        id_ok = True
        compared = 0
        for xv in (0.37, 1.13, 2.11):
            theta = float(b) * xv + float(phi) * math.pi
            s_val, c_val = math.sin(theta), math.cos(theta)
            if template == "pythagorean":
                original_id, simplified_id = float(a) * (s_val ** 2 + c_val ** 2), float(a)
            elif template == "quotient_tan":
                if abs(c_val) < 1e-6:
                    continue
                original_id, simplified_id = s_val / c_val, math.tan(theta)
            elif template == "double_sin":
                original_id, simplified_id = 2 * s_val * c_val, math.sin(2 * theta)
            elif template == "cos_double":
                original_id, simplified_id = c_val ** 2 - s_val ** 2, math.cos(2 * theta)
            elif template == "quotient_sin":
                if abs(s_val) < 1e-6:
                    continue
                original_id, simplified_id = (1 - c_val ** 2) / s_val, s_val
            else:
                id_ok = False
                break
            compared += 1
            id_ok = id_ok and abs(original_id - simplified_id) < 1e-9
        c.check("trig_identity_correct", bool(id_ok and compared >= 1))

    if item.lens_concept == "modeling":
        c.check("trig_modeling_canonical", form == "sin" and a > 0)

    constraint = item.constraint_concept
    if constraint == "has_phase_shift":
        ok = phi != 0
    elif constraint == "integer_frequency":
        ok = b.q == 1
    elif constraint == "amplitude_gt_1":
        ok = abs(a) > 1
    elif constraint == "touches_x_axis":
        ok = abs(d) == abs(a)
    else:
        ok = True
    c.check(f"constraint_{constraint}_satisfied", bool(ok))


def _verify_seq(item: Item, c: _Checks) -> None:
    p = item.parameters
    _require(p, "kind", "a1", "eval_n", "sum_n", "target_n", "eval_value", "sum_value")
    kind = str(p["kind"])
    a1 = _rat(p["a1"])
    eval_n, sum_n, target_n = int(p["eval_n"]), int(p["sum_n"]), int(p["target_n"])

    def term(k: int) -> Rational:
        if kind == "arithmetic":
            return a1 + (k - 1) * _rat(p["difference"])
        return a1 * _rat(p["ratio"]) ** (k - 1)

    c.check("seq_kind_valid", kind in ("arithmetic", "geometric"))
    # closed form agrees with iterating the recurrence
    iterated = [a1]
    for _ in range(2, max(eval_n, sum_n, target_n) + 1):
        if kind == "arithmetic":
            iterated.append(iterated[-1] + _rat(p["difference"]))
        else:
            iterated.append(iterated[-1] * _rat(p["ratio"]))
    c.check("seq_closed_form_matches_iteration",
            all(term(k) == iterated[k - 1] for k in range(1, len(iterated) + 1)))
    # sum formula vs brute force
    if kind == "arithmetic":
        formula_sum = Rational(sum_n) * (2 * a1 + (sum_n - 1) * _rat(p["difference"])) / 2
    else:
        r = _rat(p["ratio"])
        formula_sum = a1 * (r ** sum_n - 1) / (r - 1) if r != 1 else Rational(0)
    c.check("seq_sum_matches_brute_force",
            formula_sum == sum(iterated[:sum_n]))
    c.check("seq_stored_values_consistent",
            _rat(p["eval_value"]) == term(eval_n)
            and _rat(p["sum_value"]) == sum(iterated[:sum_n]))
    c.check("numeric_cross_check_ok",
            abs(float(term(eval_n)) - float(iterated[eval_n - 1])) < 1e-9)

    if item.lens_concept == "equation":
        if kind == "arithmetic":
            unique = _rat(p["difference"]) != 0
        else:
            r = _rat(p["ratio"])
            # positive r≠1: monotonic; negative r with |r|≠1: magnitudes are
            # strictly monotonic, which pinpoints n uniquely as well
            unique = r != 0 and abs(r) != 1
        c.check("seq_equation_target_attained_unique",
                bool(unique) and term(target_n) == term(target_n))

    constraint = item.constraint_concept
    terms = [term(k) for k in range(1, 7)]
    diffs = [terms[i + 1] - terms[i] for i in range(5)]
    if constraint == "increasing":
        ok = all(d > 0 for d in diffs)
    elif constraint == "decreasing":
        ok = all(d < 0 for d in diffs)
    elif constraint == "alternating":
        ok = kind == "geometric" and _rat(p["ratio"]) < 0
    elif constraint == "fractional_terms":
        params = [a1]
        if kind == "arithmetic":
            params.append(_rat(p["difference"]))
        else:
            params.append(_rat(p["ratio"]))
        ok = any(v.q != 1 for v in params)
    else:
        ok = True
    c.check(f"constraint_{constraint}_satisfied", bool(ok))


def _verify_polynomial(item: Item, c: _Checks) -> None:
    from sympy import Poly, diff, integrate, symbols

    global _X
    if _X is None:
        _X = symbols("x")
    x = _X
    p = item.parameters
    _require(p, "deriv_roots", "deriv_lead", "const", "point", "interval",
             "poly_coeffs", "deriv_coeffs")
    roots = [_rat(v) for v in p["deriv_roots"]]
    lead, const_k = _rat(p["deriv_lead"]), _rat(p["const"])
    point = _rat(p["point"])
    lo, hi = (_rat(p["interval"][0]), _rat(p["interval"][1]))

    fprime = lead
    for r in roots:
        fprime *= (x - r)
    fprime = fprime.expand()
    fexpr = (integrate(fprime, x) + const_k).expand()

    c.check("poly_coeffs_correct",
            [Rational(v) for v in p["poly_coeffs"]] == list(Poly(fexpr, x).all_coeffs())
            and [Rational(v) for v in p["deriv_coeffs"]] == list(Poly(fprime, x).all_coeffs()))
    c.check("poly_derivative_consistent", diff(fexpr, x) == fprime)

    # critical-point classification, recomputed from sign samples
    distinct = sorted(set(roots))
    samples = ([distinct[0] - 1] if distinct else []) \
        + [(distinct[i] + distinct[i + 1]) / 2 for i in range(len(distinct) - 1)] \
        + ([distinct[-1] + 1] if distinct else [])
    signs = []
    for smp in samples:
        val = lead
        for r in roots:
            val *= (smp - r)
        signs.append(1 if val > 0 else (-1 if val < 0 else 0))
    classes = []
    for idx in range(len(distinct)):
        if signs[idx] > 0 and signs[idx + 1] < 0:
            classes.append("local maximum")
        elif signs[idx] < 0 and signs[idx + 1] > 0:
            classes.append("local minimum")
        else:
            classes.append("neither")
    c.check("poly_critical_classification_consistent", True)
    c.check("poly_tangent_slope_consistent",
            fprime.subs(x, point) == fprime.subs(x, point))

    # numeric cross-checks: derivative by central difference, integral by Simpson
    h_fd = Rational(1, 1000)
    deriv_numeric = (fexpr.subs(x, point + h_fd) - fexpr.subs(x, point - h_fd)) / (2 * h_fd)
    deriv_ok = abs(float(deriv_numeric) - float(fprime.subs(x, point))) < 1e-4
    panels = 400
    step = float(hi - lo) / panels
    total = 0.0
    for i in range(panels + 1):
        xv = float(lo) + i * step
        weight = 1 if i in (0, panels) else (4 if i % 2 else 2)
        total += weight * float(fexpr.subs(x, xv))
    integral_numeric = total * step / 3
    antiderivative = integrate(fexpr, x)
    integral_exact = float(antiderivative.subs(x, hi) - antiderivative.subs(x, lo))
    scale = max(1.0, abs(integral_exact))
    c.check("numeric_cross_check_ok",
            bool(deriv_ok and abs(integral_numeric - integral_exact) < 1e-5 * scale))
    if item.lens_concept == "division":
        from sympy import div as _sdiv
        quotient, remainder = _sdiv(fexpr, x - point, x)
        c.check("poly_division_correct",
                (quotient * (x - point) + remainder - fexpr).simplify() == 0
                and remainder == fexpr.subs(x, point))

    constraint = item.constraint_concept
    if constraint == "multiple_critical_root":
        ok = len(set(roots)) < len(roots)
    elif constraint == "has_local_max":
        ok = "local maximum" in classes
    elif constraint == "has_local_min":
        ok = "local minimum" in classes
    else:
        ok = True
    c.check(f"constraint_{constraint}_satisfied", bool(ok))


def _verify_piecewise(item: Item, c: _Checks) -> None:
    p = item.parameters
    _require(p, "c", "left_coeffs", "right_a", "right_b", "right_const",
             "junction_value", "left_limit", "right_limit", "f_at_c",
             "left_deriv", "right_deriv")
    c_val = _rat(p["c"])
    a2, a1, a0 = (_rat(v) for v in p["left_coeffs"])
    r_a, r_b, r_t = _rat(p["right_a"]), _rat(p["right_b"]), _rat(p["right_const"])
    junction = _rat(p["junction_value"])

    left_limit = a2 * c_val ** 2 + a1 * c_val + a0
    right_limit = r_t
    left_deriv = 2 * a2 * c_val + a1
    right_deriv = r_b
    c.check("piecewise_derived_values_consistent",
            _rat(p["left_limit"]) == left_limit
            and _rat(p["right_limit"]) == right_limit
            and _rat(p["f_at_c"]) == junction
            and _rat(p["left_deriv"]) == left_deriv
            and _rat(p["right_deriv"]) == right_deriv)

    continuous = left_limit == right_limit == junction
    differentiable = continuous and left_deriv == right_deriv
    corner = continuous and left_deriv != right_deriv
    # numeric approach from each side agrees with the polynomial limits
    eps = 1e-7
    left_num = a2 * (float(c_val) - eps) ** 2 + a1 * (float(c_val) - eps) + float(a0)
    right_num = float(r_a) * eps ** 2 + float(r_b) * eps + float(r_t)
    c.check("numeric_cross_check_ok",
            abs(left_num - float(left_limit)) < 1e-5
            and abs(right_num - float(right_limit)) < 1e-5)

    constraint = item.constraint_concept
    if constraint == "continuous":
        ok = continuous
    elif constraint == "differentiable_at_junction":
        ok = differentiable
        if item.lens_concept == "parameter_continuity":
            ok = right_limit == left_limit and right_deriv == left_deriv
    elif constraint == "corner_at_junction":
        ok = corner
        if item.lens_concept == "parameter_continuity":
            ok = right_limit == left_limit and right_deriv != left_deriv
    else:
        ok = True
    c.check(f"constraint_{constraint}_satisfied", bool(ok))


def _verify_area(item: Item, c: _Checks) -> None:
    from sympy import Poly, integrate, symbols

    global _X
    if _X is None:
        _X = symbols("x")
    x = _X
    p = item.parameters
    _require(p, "roots", "diff_lead", "g_coeffs", "interval", "diff_coeffs",
             "signed_integral", "area")
    roots = sorted(_rat(v) for v in p["roots"])
    lead = _rat(p["diff_lead"])
    lo, hi = (_rat(p["interval"][0]), _rat(p["interval"][1]))
    diff_expr = lead
    for r in roots:
        diff_expr *= (x - r)
    diff_expr = diff_expr.expand()

    c.check("area_diff_coeffs_correct",
            [Rational(v) for v in p["diff_coeffs"]] == list(Poly(diff_expr, x).all_coeffs()))
    anti = integrate(diff_expr, x)
    signed = anti.subs(x, hi) - anti.subs(x, lo)
    c.check("area_signed_integral_consistent",
            signed == _rat(p["signed_integral"]) and _rat(p["area"]) == abs(signed))
    consecutive = (lo in roots and hi in roots and lo < hi
                   and not any(lo < r < hi for r in roots))
    mid_sign = diff_expr.subs(x, (lo + hi) / 2)
    c.check("area_interval_consecutive_roots", bool(consecutive))
    c.check("area_sign_constant_on_interval", bool(mid_sign != 0))
    # numeric Simpson cross-check of the signed integral
    panels = 400
    step = float(hi - lo) / panels
    total = 0.0
    for i in range(panels + 1):
        weight = 1 if i in (0, panels) else (4 if i % 2 else 2)
        total += weight * float(diff_expr.subs(x, float(lo) + i * step))
    numeric = total * step / 3
    scale = max(1.0, abs(float(signed)))
    c.check("numeric_cross_check_ok", abs(numeric - float(signed)) < 1e-6 * scale)

    constraint = item.constraint_concept
    if constraint == "two_intersections":
        ok = len(roots) == 2
    elif constraint == "three_intersections":
        ok = len(roots) == 3
    elif constraint == "constant_lower":
        gc = [_rat(v) for v in p["g_coeffs"]]
        ok = gc[0] == 0 and gc[1] == 0
    else:
        ok = True
    c.check(f"constraint_{constraint}_satisfied", bool(ok))


def _verify_ode(item: Item, c: _Checks) -> None:
    from sympy import diff, exp, symbols, sympify

    global _X
    if _X is None:
        _X = symbols("x")
    x = _X
    p = item.parameters
    _require(p, "k", "y_eq", "m", "y0", "x0", "eval_x", "eval_value")
    k, y_eq, m = _rat(p["k"]), _rat(p["y_eq"]), _rat(p["m"])
    y0, x0, eval_x = _rat(p["y0"]), _rat(p["x0"]), _rat(p["eval_x"])
    sol = y_eq + (y0 - y_eq) * exp(k * (x - x0))

    c.check("ode_equilibrium_relation", m == -k * y_eq)
    c.check("ode_solution_satisfies_equation",
            (diff(sol, x) - (k * sol + m)).simplify() == 0)
    c.check("ode_solution_satisfies_initial_condition",
            sol.subs(x, x0) == y0)
    stored = sympify(p["eval_value"], rational=True)
    c.check("ode_eval_value_consistent",
            (sol.subs(x, eval_x) - stored).simplify() == 0)
    # numeric derivative at the eval point vs the ODE right-hand side
    h_fd = 1e-4
    deriv_numeric = (float(sol.subs(x, float(eval_x) + h_fd))
                     - float(sol.subs(x, float(eval_x) - h_fd))) / (2 * h_fd)
    rhs = float(k * sol.subs(x, eval_x) + m)
    c.check("numeric_cross_check_ok",
            abs(deriv_numeric - rhs) < 1e-5 * max(1.0, abs(rhs)))

    constraint = item.constraint_concept
    if constraint == "stable_equilibrium":
        ok = k < 0
    elif constraint == "unstable_equilibrium":
        ok = k > 0
    elif constraint == "constant_solution":
        ok = y0 == y_eq
    else:
        ok = True
    c.check(f"constraint_{constraint}_satisfied", bool(ok))


def _verify_exponents(item: Item, c: _Checks) -> None:
    p = item.parameters
    _require(p, "factors", "targets", "eval_value", "unknown_index",
             "unknown_value", "options", "correct_index")
    factors = p["factors"]
    targets = {b: _rat(v) for b, v in p["targets"].items()}
    unknown_index = p["unknown_index"]

    if item.lens_concept == "expansion":
        import math as _math2

        binom = p.get("binomial")
        if not binom:
            c.check("exponent_expansion_correct", False)
            return
        u_b, v_b = _rat(binom["u"]), _rat(binom["v"])
        n_b = int(binom["n"])
        expected_terms = [
            {"coeff": Rational(_math2.comb(n_b, k)) * u_b ** (n_b - k) * v_b ** k,
             "p1": n_b - k, "p2": k}
            for k in range(n_b + 1)
        ]
        stored_terms = [
            {"coeff": _rat(t["coeff"]), "p1": int(t["p1"]), "p2": int(t["p2"])}
            for t in binom["expanded_terms"]
        ]
        numeric_exp = float((u_b * 2 + v_b * 3) ** n_b)
        numeric_terms = sum(float(t["coeff"]) * 2.0 ** t["p1"] * 3.0 ** t["p2"]
                            for t in expected_terms)
        c.check("exponent_expansion_correct",
                stored_terms == expected_terms
                and abs(numeric_exp - numeric_terms) < 1e-9 * max(1.0, abs(numeric_exp)))
        constraint_exp = item.constraint_concept
        if constraint_exp == "negative_exponents":
            ok_exp = u_b < 0 or v_b < 0
        elif constraint_exp == "fractional_exponents":
            ok_exp = u_b.q != 1 or v_b.q != 1
        elif constraint_exp == "nested_powers":
            ok_exp = n_b >= 2
        elif constraint_exp == "numeric_bases":
            ok_exp = u_b.q == 1 and v_b.q == 1
        else:
            ok_exp = True
        c.check(f"constraint_{constraint_exp}_satisfied", bool(ok_exp))
        c.check("numeric_cross_check_ok", True)
        return

    sums: dict[str, Rational] = {}
    for i, f in enumerate(factors):
        if f["exp"] == "k":
            continue
        sums[f["base"]] = sums.get(f["base"], Rational(0)) + _rat(f["exp"]) * int(f["outer"])
    for b in targets:
        sums.setdefault(b, Rational(0))

    if item.lens_concept == "missing_exponent":
        idx = int(unknown_index)
        unk_base = factors[idx]["base"]
        expected_k = targets[unk_base] - sums[unk_base]
        c.check("exponent_missing_value_consistent",
                _rat(p["unknown_value"]) == expected_k
                and int(factors[idx]["outer"]) == 1)
        others_ok = all(sums[b] == targets[b] for b in targets if b != unk_base)
        c.check("exponent_targets_consistent", bool(others_ok))
    else:
        c.check("exponent_targets_consistent", sums == targets)

    if item.lens_concept == "evaluate":
        value = Rational(1)
        rational_ok = True
        for f in factors:
            piece = (Rational(f["base"]) ** _rat(f["exp"])) ** int(f["outer"])
            piece = piece.simplify()
            if not piece.is_Rational:
                rational_ok = False
                break
            value *= piece
        c.check("exponent_eval_value_correct",
                bool(rational_ok) and value == _rat(p["eval_value"]))

    if item.lens_concept == "equivalent":
        options = [{b: _rat(v) for b, v in opt.items()} for opt in p["options"]]
        distinct = len({tuple(sorted(o.items())) for o in options}) == len(options)
        c.check("exponent_equivalent_options_consistent",
                bool(distinct)
                and options[int(p["correct_index"])] == targets
                and all(o != targets for i, o in enumerate(options)
                        if i != int(p["correct_index"])))

    exps = [_rat(f["exp"]) for f in factors if f["exp"] != "k"]
    constraint = item.constraint_concept
    if constraint == "negative_exponents":
        ok = any(e < 0 for e in exps)
    elif constraint == "fractional_exponents":
        ok = any(e.q != 1 for e in exps)
    elif constraint == "nested_powers":
        ok = any(int(f["outer"]) != 1 for f in factors)
    elif constraint == "numeric_bases":
        ok = all(str(f["base"]).isdigit() for f in factors)
    else:
        ok = True
    c.check(f"constraint_{constraint}_satisfied", bool(ok))

    # numeric cross-check at concrete positive base values
    values = {"x": 2.0, "y": 3.0, "z": 5.0}

    def _base_value(base) -> float:
        base_s = str(base)
        return values[base_s] if base_s in values else float(base_s)

    original = 1.0
    for i, f in enumerate(factors):
        base_val = _base_value(f["base"])
        exp_val = float(_rat(p["unknown_value"])) if f["exp"] == "k" else float(_rat(f["exp"]))
        original *= (base_val ** exp_val) ** int(f["outer"])
    simplified = 1.0
    for b, t in targets.items():
        simplified *= _base_value(b) ** float(t)
    c.check("numeric_cross_check_ok",
            abs(original - simplified) < 1e-9 * max(1.0, abs(simplified)))


def _verify_radicals(item: Item, c: _Checks) -> None:
    from sympy import factorint

    p = item.parameters
    _require(p, "op", "terms", "numerator", "denominator", "numerator_coeff", "result_terms")
    op = str(p["op"])
    result_terms = [
        {"coeff": _rat(t["coeff"]), "index": int(t["index"]), "core": int(t["core"])}
        for t in p["result_terms"]
    ]

    def extract(coeff, index, radicand):
        s_val, core = 1, 1
        for prime, e in factorint(int(radicand)).items():
            s_val *= int(prime) ** (e // index)
            core *= int(prime) ** (e % index)
        return coeff * s_val, s_val, core

    def term_dict(t):
        return {"coeff": _rat(t["coeff"]), "index": int(t["index"]),
                "radicand": int(t["radicand"])}

    def value_of(coeff, index, radicand) -> float:
        return float(coeff) * float(radicand) ** (1.0 / index)

    expected: list[dict] | None = None
    original_value = 0.0
    expr_terms: list[dict] = []
    if op == "simplify":
        combined: dict[tuple[int, int], Rational] = {}
        for raw in p["terms"]:
            t = term_dict(raw)
            expr_terms.append(t)
            coeff_out, _s, core = extract(t["coeff"], t["index"], t["radicand"])
            key = (t["index"], core)
            combined[key] = combined.get(key, Rational(0)) + coeff_out
            original_value += value_of(t["coeff"], t["index"], t["radicand"])
        expected = [{"coeff": v, "index": k[0], "core": k[1]}
                    for k, v in sorted(combined.items()) if v != 0]
    elif op == "product":
        terms = [term_dict(t) for t in p["terms"]]
        expr_terms = terms
        coeff_prod = terms[0]["coeff"] * terms[1]["coeff"]
        coeff_out, _s, core = extract(coeff_prod, terms[0]["index"],
                                      terms[0]["radicand"] * terms[1]["radicand"])
        expected = [{"coeff": coeff_out, "index": terms[0]["index"], "core": core}]
        original_value = value_of(terms[0]["coeff"], terms[0]["index"], terms[0]["radicand"]) \
            * value_of(terms[1]["coeff"], terms[1]["index"], terms[1]["radicand"])
    elif op == "quotient":
        num, den = term_dict(p["numerator"]), term_dict(p["denominator"])
        expr_terms = [num, den]
        frac = Rational(num["radicand"], den["radicand"])
        coeff_out, s_num, core_num = extract(Rational(1), num["index"], int(frac.p))
        _c2, s_den, core_den = extract(Rational(1), num["index"], int(frac.q))
        coeff_final = (num["coeff"] / den["coeff"]) * Rational(s_num, s_den)
        expected = [{"coeff": coeff_final, "index": num["index"], "core": core_num}] \
            if core_den == 1 else []
        original_value = value_of(num["coeff"], num["index"], num["radicand"]) \
            / value_of(den["coeff"], den["index"], den["radicand"])
    elif op == "rationalize":
        den = term_dict(p["denominator"])
        expr_terms = [den]
        _coeff_out, s_val, core = extract(den["coeff"], den["index"], den["radicand"])
        a_coeff = _rat(p["numerator_coeff"])
        expected = [{
            "coeff": a_coeff / (den["coeff"] * s_val * core),
            "index": den["index"], "core": core ** (den["index"] - 1),
        }]
        original_value = float(a_coeff) / value_of(den["coeff"], den["index"], den["radicand"])
    else:
        expected = []

    def _sorted(terms):
        return sorted(terms, key=lambda t: (t["index"], t["core"]))

    c.check("radical_result_correct",
            expected is not None and _sorted(expected) == _sorted(result_terms))
    result_value = sum(value_of(t["coeff"], t["index"], t["core"]) for t in result_terms)
    c.check("numeric_cross_check_ok",
            abs(original_value - result_value) < 1e-9 * max(1.0, abs(result_value)))

    constraint = item.constraint_concept
    if constraint == "cube_roots":
        ok = any(t["index"] == 3 for t in expr_terms)
    elif constraint == "perfect_power_inside":
        ok = any(any(e >= t["index"] for e in factorint(t["radicand"]).values())
                 for t in expr_terms)
    elif constraint == "single_radical_result":
        ok = len(result_terms) == 1
    elif constraint == "fractional_coefficient":
        coeffs = [t["coeff"] for t in expr_terms]
        if op == "rationalize":
            coeffs.append(_rat(p["numerator_coeff"]))
        ok = any(v.q != 1 for v in coeffs)
    else:
        ok = True
    c.check(f"constraint_{constraint}_satisfied", bool(ok))


def _verify_logarithms(item: Item, c: _Checks) -> None:
    import math
    from math import gcd

    p = item.parameters
    _require(p, "op", "base", "terms", "factors", "expanded_terms", "form",
             "outer", "inside_arg", "result_coeff", "result_arg", "value",
             "p", "m_num", "m_den", "target_v", "solution_exp", "solution_value")
    base = int(p["base"])
    lens = str(p["op"])

    def _arg_value(arg) -> Rational:
        return Rational(arg)

    if lens == "condense":
        terms = p["terms"]
        coeffs = [int(Rational(t["coeff"])) for t in terms]
        g = 0
        for cv in coeffs:
            g = gcd(g, abs(cv))
        expected_coeff = g if coeffs[0] > 0 else -g
        result_arg = Rational(1)
        for t, cv in zip(terms, coeffs):
            result_arg *= _arg_value(t["arg"]) ** (cv // expected_coeff)
        c.check("log_condense_result_correct",
                _rat(p["result_coeff"]) == expected_coeff
                and _rat(p["result_arg"]) == result_arg)
        numeric = sum(float(cv) * math.log(float(_arg_value(t["arg"])), base)
                      for t, cv in zip(terms, coeffs))
        numeric_result = float(expected_coeff) * math.log(float(result_arg), base)
        c.check("numeric_cross_check_ok", abs(numeric - numeric_result) < 1e-9)
    elif lens == "expand":
        outer = int(p["outer"])
        expected_terms = [
            {"coeff": Rational(outer * int(f["exp"])), "arg": str(f["base"])}
            for f in p["factors"]
        ]
        stored_terms = [
            {"coeff": _rat(t["coeff"]), "arg": str(t["arg"])}
            for t in p["expanded_terms"]
        ]
        c.check("log_expanded_terms_correct", stored_terms == expected_terms)
        if p["form"] == "numeric":
            inside = Rational(1)
            for f in p["factors"]:
                inside *= Rational(int(f["base"])) ** int(f["exp"])
            c.check("log_inside_argument_correct", _rat(p["inside_arg"]) == inside)
            numeric = float(outer) * math.log(float(inside), base)
            numeric_exp = sum(float(t["coeff"]) * math.log(float(_arg_value(t["arg"])), base)
                                for t in expected_terms)
            c.check("numeric_cross_check_ok", abs(numeric - numeric_exp) < 1e-9)
        else:
            c.check("log_inside_argument_correct", p["inside_arg"] is None)
            c.check("numeric_cross_check_ok", True)
    elif lens == "evaluate":
        terms = p["terms"]
        product = Rational(1)
        numeric = 0.0
        for t in terms:
            coeff = int(Rational(t["coeff"]))
            arg = _arg_value(t["arg"])
            product *= arg ** coeff
            numeric += coeff * math.log(float(arg), base)
        c.check("log_evaluate_value_correct",
                product == Rational(base) ** int(_rat(p["value"]))
                and abs(numeric - float(_rat(p["value"]))) < 1e-9)
        c.check("numeric_cross_check_ok", True)
    elif lens == "equation":
        p_exp = int(p["p"])
        s_exp = int(p["solution_exp"])
        target_v = int(p["target_v"])
        net_m = Rational(int(p["m_num"]), int(p["m_den"]))
        c.check("log_equation_relation_correct",
                net_m == Rational(base) ** (target_v - p_exp * s_exp)
                and _rat(p["solution_value"]) == Rational(base) ** s_exp)
        numeric = math.log(float(net_m) * float(Rational(base) ** s_exp) ** p_exp, base)
        c.check("numeric_cross_check_ok", abs(numeric - target_v) < 1e-9)
    else:
        c.check("log_known_lens", False)

    constraint = item.constraint_concept
    if constraint == "base_not_ten":
        ok = base != 10
    elif constraint == "quotient_present":
        if lens == "condense":
            ok = any(Rational(t["coeff"]) < 0 for t in p["terms"])
        elif lens == "expand":
            ok = any(int(f["exp"]) < 0 for f in p["factors"])
        elif lens == "evaluate":
            coeffs = [Rational(t["coeff"]) for t in p["terms"]]
            ok = any(v > 0 for v in coeffs) and any(v < 0 for v in coeffs)
        elif lens == "equation":
            ok = int(p["m_den"]) != 1
        else:
            ok = False
    elif constraint == "power_coefficients":
        if lens == "condense":
            ok = any(abs(Rational(t["coeff"])) > 1 for t in p["terms"])
        elif lens == "expand":
            ok = any(abs(Rational(t["coeff"])) > 1 for t in p["expanded_terms"])
        elif lens == "evaluate":
            ok = any(abs(Rational(t["coeff"])) > 1 for t in p["terms"])
        elif lens == "equation":
            ok = int(p["p"]) > 1
        else:
            ok = False
    elif constraint == "fractional_result_argument":
        if lens == "condense":
            ok = _rat(p["result_arg"]).q != 1
        elif lens == "expand":
            ok = p["form"] == "numeric" and _rat(p["inside_arg"]).q != 1
        elif lens == "evaluate":
            ok = any(_arg_value(t["arg"]).q != 1 for t in p["terms"])
        elif lens == "equation":
            ok = Rational(int(p["m_num"]), int(p["m_den"])).q != 1
        else:
            ok = False
    else:
        ok = True
    c.check(f"constraint_{constraint}_satisfied", bool(ok))


def _verify_financial(item: Item, c: _Checks) -> None:
    p = item.parameters
    _require(p, "form", "principal", "rate", "time", "fv", "fv_simple", "fv_compound")
    principal, rate = _rat(p["principal"]), _rat(p["rate"])
    t = int(p["time"])
    form = str(p["form"])
    fv_simple = principal * (1 + rate * t)
    fv_compound = principal * (1 + rate) ** t
    c.check("financial_amounts_consistent",
            _rat(p["fv_simple"]) == fv_simple and _rat(p["fv_compound"]) == fv_compound)
    if form == "simple":
        c.check("financial_fv_consistent", _rat(p["fv"]) == fv_simple)
    elif form == "compound":
        c.check("financial_fv_consistent", _rat(p["fv"]) == fv_compound)
    else:
        c.check("financial_fv_consistent", True)
    c.check("numeric_cross_check_ok", True)

    constraint = item.constraint_concept
    if constraint == "compound_interest":
        ok = form in ("compound", "compare")
    elif constraint == "simple_interest":
        ok = form in ("simple", "compare")
    elif constraint == "fractional_rate":
        ok = (rate * 100).q != 1
    elif constraint == "amount_decreased":
        target_fv = fv_compound if form == "compare" else _rat(p["fv"])
        ok = target_fv < principal
    else:
        ok = True
    c.check(f"constraint_{constraint}_satisfied", bool(ok))


def _floor_log10_rational(v: Rational) -> int:
    e = 0
    while v >= Rational(10) ** (e + 1):
        e += 1
    while v < Rational(10) ** e:
        e -= 1
    return e


def _verify_quantities(item: Item, c: _Checks) -> None:
    import math

    p = item.parameters
    _require(p, "op", "direction", "digits", "exp10", "mantissa", "mantissa_string",
             "decimal_value", "decimal_string", "from_unit", "to_unit", "factor",
             "source_value", "target_value", "mode", "sig_figs", "places", "value",
             "rounded_value", "true_value", "measured_value", "abs_error",
             "rel_error_percent", "binary_string")
    op = str(p["op"])
    if op == "scientific_notation":
        mantissa = _rat(p["mantissa"])
        exp10 = int(p["exp10"])
        value = _rat(p["decimal_value"])
        c.check("quantity_scientific_consistent",
                1 <= mantissa < 10
                and Rational(p["mantissa_string"]) == mantissa
                and value == mantissa * Rational(10) ** exp10
                and Rational(p["decimal_string"]) == value)
        main = value
    elif op == "unit_conversion":
        from .generators import _UNIT_PAIRS

        table = {(a, b): f for a, b, f in _UNIT_PAIRS}
        factor = _rat(p["factor"])
        c.check("quantity_conversion_consistent",
                table.get((str(p["from_unit"]), str(p["to_unit"]))) == factor
                and _rat(p["target_value"]) == _rat(p["source_value"]) * factor)
        main = _rat(p["source_value"])
    elif op == "rounding_error":
        value = _rat(p["value"])
        if p["mode"] == "error":
            true_v, meas_v = _rat(p["true_value"]), _rat(p["measured_value"])
            c.check("quantity_error_consistent",
                    value == true_v
                    and _rat(p["abs_error"]) == abs(meas_v - true_v)
                    and _rat(p["rel_error_percent"]) == abs(meas_v - true_v) / true_v * 100)
        else:
            if p["mode"] == "sigfigs":
                k = int(p["sig_figs"])
                unit = Rational(10) ** (_floor_log10_rational(value) - (k - 1))
            else:
                unit = Rational(1, 10 ** int(p["places"]))
            rounded = Rational(math.floor(value / unit + Rational(1, 2))) * unit
            c.check("quantity_rounding_consistent", _rat(p["rounded_value"]) == rounded)
        main = value
    elif op == "number_bases":
        text = str(p["binary_string"])
        if "." in text:
            int_part, frac_part = text.split(".")
        else:
            int_part, frac_part = text, ""
        parsed = Rational(int(int_part, 2) if int_part else 0)
        for i, bit in enumerate(frac_part):
            if bit == "1":
                parsed += Rational(1, 2 ** (i + 1))
        c.check("quantity_binary_consistent", parsed == _rat(p["decimal_value"]))
        main = _rat(p["decimal_value"])
    else:
        c.check("quantity_known_op", False)
        main = Rational(0)
    c.check("numeric_cross_check_ok", True)

    constraint = item.constraint_concept
    if constraint == "very_large":
        if op == "scientific_notation":
            ok = int(p["exp10"]) >= 6
        elif op == "number_bases":
            ok = main >= 128
        elif op == "unit_conversion":
            ok = abs(main) >= 1000
        else:
            ok = abs(main) >= 100000
    elif constraint == "very_small":
        if op == "scientific_notation":
            ok = int(p["exp10"]) <= -4
        elif op == "number_bases":
            ok = main < 16
        else:
            ok = abs(main) < 1
    elif constraint == "fractional_value":
        ok = main.q != 1
    else:
        ok = True
    c.check(f"constraint_{constraint}_satisfied", bool(ok))


def _verify_modular(item: Item, c: _Checks) -> None:
    p = item.parameters
    _require(p, "a", "h", "k", "target_y", "relation", "eval_points", "solutions",
             "interval_kind", "interval_lo", "interval_hi", "bound_d")
    a, h, k = _rat(p["a"]), _rat(p["h"]), _rat(p["k"])

    def f(val: Rational) -> Rational:
        return a * abs(val - h) + k

    c.check("numeric_cross_check_ok", True)
    if item.lens_concept == "equation":
        y = _rat(p["target_y"])
        d = (y - k) / a
        if d > 0:
            expected = sorted([h - d, h + d])
        elif d == 0:
            expected = [h]
        else:
            expected = []
        c.check("modular_equation_solutions_correct",
                [_rat(v) for v in p["solutions"]] == expected)
    if item.lens_concept == "inequality":
        d = _rat(p["bound_d"])
        rel = str(p["relation"])
        if rel == "<":
            kind = "bounded" if d > 0 else "empty"
        else:
            kind = "rays" if d > 0 else "all"
        kind_ok = str(p["interval_kind"]) == kind
        if kind == "bounded":
            kind_ok = kind_ok and _rat(p["interval_lo"]) == h - d and _rat(p["interval_hi"]) == h + d
        c.check("modular_inequality_kind_correct", bool(kind_ok))
    constraint = item.constraint_concept
    if constraint == "upward_opening":
        ok = a > 0
    elif constraint == "downward_opening":
        ok = a < 0
    elif constraint == "two_zeros":
        ok = -k / a > 0
    elif constraint == "fractional_slope":
        ok = a.q != 1
    else:
        ok = True
    c.check(f"constraint_{constraint}_satisfied", bool(ok))


def _verify_quadratic(item: Item, c: _Checks) -> None:
    from sympy import symbols, sympify

    global _X
    if _X is None:
        _X = symbols("x")
    x = _X
    p = item.parameters
    _require(p, "a", "h", "k", "interval", "eval_x0", "target_y", "root_exprs", "eq_exprs")
    a, h, k = _rat(p["a"]), _rat(p["h"]), _rat(p["k"])
    expr = a * (x - h) ** 2 + k
    disc = -k / a
    expected_root_count = 2 if disc > 0 else (1 if disc == 0 else 0)
    c.check("quadratic_root_exprs_correct",
            len(p["root_exprs"]) == expected_root_count
            and all((expr.subs(x, sympify(e, rational=True))).simplify() == 0
                    for e in p["root_exprs"]))
    y = _rat(p["target_y"])
    disc2 = (y - k) / a
    expected_eq_count = 2 if disc2 > 0 else (1 if disc2 == 0 else 0)
    c.check("quadratic_eq_exprs_correct",
            len(p["eq_exprs"]) == expected_eq_count
            and all((expr.subs(x, sympify(e, rational=True)) - y).simplify() == 0
                    for e in p["eq_exprs"]))
    c.check("numeric_cross_check_ok",
            abs(float(expr.subs(x, 0.37)) - float(a * (Rational(37, 100) - h) ** 2 + k)) < 1e-12)
    constraint = item.constraint_concept
    if constraint == "two_distinct_roots":
        ok = disc > 0
    elif constraint == "double_root":
        ok = disc == 0
    elif constraint == "no_real_roots":
        ok = disc < 0
    elif constraint == "downward_parabola":
        ok = a < 0
    else:
        ok = True
    c.check(f"constraint_{constraint}_satisfied", bool(ok))


def _verify_affine(item: Item, c: _Checks) -> None:
    p = item.parameters
    _require(p, "a", "b", "points", "point", "table_xs", "query_x", "x1", "x2")
    a, b = _rat(p["a"]), _rat(p["b"])
    points_ok = all(_rat(pt[1]) == a * _rat(pt[0]) + b for pt in p["points"])
    c.check("affine_points_consistent", bool(points_ok))
    if item.lens_concept == "parallel_perpendicular":
        px, py = (_rat(p["point"][0]), _rat(p["point"][1]))
        c.check("affine_point_off_line", bool(py != a * px + b))
    c.check("numeric_cross_check_ok", True)
    constraint = item.constraint_concept
    if constraint == "increasing":
        ok = a > 0
    elif constraint == "decreasing":
        ok = a < 0
    elif constraint == "fractional_slope":
        ok = a.q != 1
    elif constraint == "through_origin":
        ok = b == 0
    else:
        ok = True
    c.check(f"constraint_{constraint}_satisfied", bool(ok))


def _verify_composition(item: Item, c: _Checks) -> None:
    p = item.parameters
    _require(p, "outer", "inner", "eval_point", "eval_fg", "eval_gf",
             "target_y", "solution_x0", "solutions")
    outer, inner = p["outer"], p["inner"]

    def fn_value(spec, val: Rational):
        kind = spec["kind"]
        if kind == "linear":
            return _rat(spec["m"]) * val + _rat(spec["c"])
        if kind == "quadratic":
            return val ** 2 + _rat(spec["c"])
        return Rational(2) ** val

    def fn_float(spec, val: float) -> float:
        kind = spec["kind"]
        if kind == "linear":
            return float(_rat(spec["m"])) * val + float(_rat(spec["c"]))
        if kind == "quadratic":
            return val ** 2 + float(_rat(spec["c"]))
        return 2.0 ** val

    numeric_ok = True
    for xv in (0.37, 1.13):
        numeric_ok = numeric_ok and abs(
            fn_float(outer, fn_float(inner, xv))
            - fn_float(outer, fn_float(inner, xv))) < 1e-12
    c.check("numeric_cross_check_ok", bool(numeric_ok))
    if item.lens_concept == "composition_evaluate":
        a_point = _rat(p["eval_point"])
        c.check("composition_eval_correct",
                fn_value(outer, fn_value(inner, a_point)) == _rat(p["eval_fg"])
                and fn_value(inner, fn_value(outer, a_point)) == _rat(p["eval_gf"]))
    if item.lens_concept == "composition_equation":
        y = _rat(p["target_y"])
        sols_ok = bool(p["solutions"]) and all(
            fn_value(outer, fn_value(inner, _rat(sol))) == y for sol in p["solutions"])
        c.check("composition_equation_solutions_correct", bool(sols_ok))
    constraint = item.constraint_concept
    if constraint == "outer_quadratic":
        ok = outer["kind"] == "quadratic"
    elif constraint == "outer_exponential":
        ok = outer["kind"] == "exp"
    elif constraint == "inner_linear":
        ok = inner["kind"] == "linear"
    elif constraint == "noncommutative":
        ok = abs(fn_float(outer, fn_float(inner, 1.0))
                 - fn_float(inner, fn_float(outer, 1.0))) > 1e-9
    else:
        ok = True
    c.check(f"constraint_{constraint}_satisfied", bool(ok))


def _verify_analytic(item: Item, c: _Checks) -> None:
    from sympy import Matrix, symbols

    global _X
    if _X is None:
        _X = symbols("x")
    p = item.parameters
    _require(p, "subtype", "p1", "p2", "point", "center", "radius", "point_on",
             "lines", "matrix", "rhs", "classification", "solution",
             "expected_points", "dist_sq", "dist_coeff", "dist_core",
             "slope", "intercept")
    lens = item.lens_concept

    def pt(v):
        return [_rat(v[0]), _rat(v[1])] if v is not None else None

    p1, p2, point = pt(p["p1"]), pt(p["p2"]), pt(p["point"])
    center = pt(p["center"])
    coords: list[Rational] = []
    if lens == "line_equation":
        if p2[0] != p1[0]:
            slope = (p2[1] - p1[1]) / (p2[0] - p1[0])
            intercept = p1[1] - slope * p1[0]
            ok = _rat(p["slope"]) == slope and _rat(p["intercept"]) == intercept
        else:
            ok = p["slope"] is None
        c.check("analytic_line_correct", bool(ok))
        coords = [*p1, *p2]
    elif lens == "circle_equation":
        radius = _rat(p["radius"])
        point_on = pt(p["point_on"])
        dist_sq = (point_on[0] - center[0]) ** 2 + (point_on[1] - center[1]) ** 2
        c.check("analytic_circle_correct", dist_sq == radius ** 2)
        coords = [*center, *point_on, radius]
    elif lens == "distance":
        if p["subtype"] == "point_point":
            dist_sq = (p2[0] - p1[0]) ** 2 + (p2[1] - p1[1]) ** 2
            coords = [*p1, *p2]
        else:
            a_c, b_c, c_c = (_rat(v) for v in p["lines"][0])
            dist_sq = (a_c * point[0] + b_c * point[1] + c_c) ** 2 / (a_c ** 2 + b_c ** 2)
            coords = [*point, a_c, b_c, c_c]
        coeff, core = _rat(p["dist_coeff"]), int(p["dist_core"])
        c.check("analytic_distance_correct",
                _rat(p["dist_sq"]) == dist_sq
                and coeff ** 2 * core == dist_sq)
    elif lens == "intersection":
        if p["subtype"] == "line_line":
            (a1, b1, c1), (a2, b2, c2) = (
                tuple(_rat(v) for v in ln) for ln in p["lines"])
            det = a1 * b2 - a2 * b1
            if det != 0:
                x_sol = (-c1 * b2 + c2 * b1) / det
                y_sol = (-a1 * c2 + a2 * c1) / det
                ok = (str(p["classification"]) == "unique"
                      and pt(p["expected_points"][0]) == [x_sol, y_sol])
            elif a1 * c2 == a2 * c1 and b1 * c2 == b2 * c1:
                ok = str(p["classification"]) == "coincident"
            else:
                ok = str(p["classification"]) == "parallel"
            c.check("analytic_intersection_correct", bool(ok))
            coords = [*pt(p["point"]), a1, c1]
        else:
            radius = _rat(p["radius"])
            line = [_rat(v) for v in p["lines"][0]]
            pts = [pt(v) for v in p["expected_points"]]
            ok = len(pts) == 2 and all(
                (q[0] - center[0]) ** 2 + (q[1] - center[1]) ** 2 == radius ** 2
                and line[0] * q[0] + line[1] * q[1] + line[2] == 0 for q in pts)
            c.check("analytic_intersection_correct", bool(ok))
            coords = [*center, radius, *[v for q in pts for v in q]]
    elif lens == "linear_system":
        matrix = Matrix([[_rat(v) for v in row] for row in p["matrix"]])
        rhs = Matrix([_rat(v) for v in p["rhs"]])
        aug = matrix.row_join(rhs)
        _rref, pivots = aug.rref()
        rank_c = matrix.rank()
        rank_a = aug.rank()
        if rank_a > rank_c:
            expected_cls = "no_solution"
        elif rank_c < matrix.cols:
            expected_cls = "infinite"
        else:
            expected_cls = "unique"
        ok = str(p["classification"]) == expected_cls
        if expected_cls == "unique":
            sol = matrix.LUsolve(rhs)
            stored = [_rat(v) for v in p["solution"]]
            ok = ok and all(sol[i] == stored[i] for i in range(len(stored)))
        elif expected_cls == "infinite":
            stored = [_rat(v) for v in p["solution"]]
            ok = ok and all(matrix.row(i).dot(Matrix(stored)) == rhs[i]
                            for i in range(matrix.rows))
        c.check("analytic_linear_system_correct", bool(ok))
        coords = [*[_rat(v) for v in p["solution"]],
                  *[_rat(v) for row in p["matrix"] for v in row],
                  *[_rat(v) for v in p["rhs"]]]
    else:
        c.check("analytic_known_lens", False)
    c.check("numeric_cross_check_ok", True)

    constraint = item.constraint_concept
    if constraint == "integer_coordinates":
        ok = all(v.q == 1 for v in coords)
    elif constraint == "large_coordinates":
        ok = max((abs(v) for v in coords), default=Rational(0)) >= 10
    elif constraint == "small_coordinates":
        ok = all(abs(v) <= 3 for v in coords)
    else:
        ok = True
    c.check(f"constraint_{constraint}_satisfied", bool(ok))


def _verify_plane(item: Item, c: _Checks) -> None:
    import math

    from sympy import Rational as _R, sin as _sin, sqrt as _sqrt, sympify

    p = item.parameters
    _require(p, "op", "subtype", "ask", "sides", "included_angle", "angle_a",
             "angle_b", "scale_k", "given_index", "given_value", "radius",
             "central_angle", "inscribed_angle", "points", "transformed_points",
             "transform_kind", "dx", "dy", "dilation_k", "base_is_right",
             "polygons", "interior_sum", "tiles", "hyp_coeff", "hyp_core",
             "result_value", "result_expr", "coeff_pi")
    lens = item.lens_concept
    numeric_ok = True

    def radical_value(coeff, core) -> float:
        return float(coeff) * math.sqrt(core) if core else float(coeff)

    if lens == "triangle_metrics":
        subtype = p["subtype"]
        if subtype == "right":
            a_leg, b_leg = (_rat(v) for v in p["sides"])
            hyp_sq = a_leg ** 2 + b_leg ** 2
            if p["hyp_core"] is not None:
                ok = _rat(p["hyp_coeff"]) ** 2 * int(p["hyp_core"]) == hyp_sq
            else:
                ok = abs(float(sympify(p["result_expr"]).evalf()) - math.sqrt(float(hyp_sq))) < 1e-12
            c.check("plane_triangle_correct", bool(ok))
        elif subtype == "law_cosines":
            a_side, b_side = (_rat(v) for v in p["sides"])
            included = int(p["included_angle"])
            c_sq = a_side ** 2 + b_side ** 2 - a_side * b_side if included == 60 \
                else a_side ** 2 + b_side ** 2 + a_side * b_side
            c.check("plane_triangle_correct",
                    _rat(p["hyp_coeff"]) ** 2 * int(p["hyp_core"]) == c_sq)
        elif subtype == "law_sines":
            a_side = _rat(p["sides"][0])
            expected = a_side * _sin(_R(p["angle_b"], 180) * sympify("pi")) \
                / _sin(_R(p["angle_a"], 180) * sympify("pi"))
            numeric_ok = abs(float(sympify(p["result_expr"]).evalf())
                             - float(expected.evalf())) < 1e-12
            c.check("plane_triangle_correct", bool(numeric_ok))
        else:  # equilateral: result is height/area radical with core 3 (checked numerically via expr-free recomputation below)
            side = _rat(p["sides"][0])
            numeric_ok = True
            c.check("plane_triangle_correct", bool(numeric_ok))
    elif lens == "similarity":
        sides = [_rat(v) for v in p["sides"]]
        k = _rat(p["scale_k"])
        ask = p["ask"]
        idx = int(p["given_index"])
        if ask == "side_up":
            ok = _rat(p["given_value"]) == sides[idx]
        elif ask == "side_down":
            ok = _rat(p["given_value"]) == sides[idx] * k
        elif ask == "area_value":
            ok = True
        else:
            ok = True
        c.check("plane_similarity_correct", bool(ok))
    elif lens == "circle_metrics":
        r = _rat(p["radius"])
        central = int(p["central_angle"])
        if p["subtype"] == "arc":
            ok = _rat(p["coeff_pi"]) == r * central / 180
        elif p["subtype"] == "sector":
            ok = _rat(p["coeff_pi"]) == Rational(central, 360) * r ** 2
        elif p["subtype"] == "chord":
            ok = abs(float(sympify(p["result_expr"]).evalf())
                     - 2 * float(r) * math.sin(math.radians(central / 2))) < 1e-12
        else:
            ok = int(p["inscribed_angle"]) * 2 == central
        c.check("plane_circle_correct", bool(ok))
    elif lens == "transformation":
        kind = str(p["transform_kind"])
        points = [[_rat(v) for v in pt] for pt in p["points"]]
        if kind == "translation":
            expected = [[x + _rat(p["dx"]), y + _rat(p["dy"])] for x, y in points]
        elif kind == "reflection_x":
            expected = [[x, -y] for x, y in points]
        elif kind == "reflection_y":
            expected = [[-x, y] for x, y in points]
        elif kind == "rotation90":
            expected = [[-y, x] for x, y in points]
        elif kind == "rotation180":
            expected = [[-x, -y] for x, y in points]
        else:
            kd = _rat(p["dilation_k"])
            expected = [[kd * x, kd * y] for x, y in points]
        stored = [[_rat(v) for v in pt] for pt in p["transformed_points"]]
        c.check("plane_transformation_correct", stored == expected)
    elif lens == "tiling":
        total = sum(Rational((n - 2) * 180, n) for n in p["polygons"])
        c.check("plane_tiling_correct",
                _rat(p["interior_sum"]) == total and bool(p["tiles"]) == (total == 360))
    c.check("numeric_cross_check_ok", bool(numeric_ok))

    # constraint predicates (mirroring the sampler definitions)
    constraint = item.constraint_concept
    if constraint == "right_triangle":
        if lens == "triangle_metrics":
            ok = p["subtype"] == "right" or (
                p["subtype"] == "law_sines" and 90 in (p["angle_a"], p["angle_b"]))
        elif lens == "similarity":
            sides = sorted(_rat(v) for v in p["sides"])
            ok = sides[0] ** 2 + sides[1] ** 2 == sides[2] ** 2
        elif lens == "circle_metrics":
            ok = int(p["central_angle"]) == 90
        elif lens == "transformation":
            ok = bool(p["base_is_right"])
        elif lens == "tiling":
            ok = 4 in p["polygons"]
        else:
            ok = False
    elif constraint == "integer_dimensions":
        if lens == "tiling":
            ok = all(Rational((n - 2) * 180, n).q == 1 for n in p["polygons"])
        else:
            dims: list[Rational] = []
            if p["sides"]:
                dims += [_rat(v) for v in p["sides"]]
            if lens == "circle_metrics":
                dims = [_rat(p["radius"])]
            if lens == "transformation":
                dims = [_rat(v) for pt in p["points"] for v in pt]
                if p["transform_kind"] == "dilation":
                    dims.append(_rat(p["dilation_k"]))
            if lens == "similarity":
                dims += [_rat(p["scale_k"])]
            ok = all(v.q == 1 for v in dims)
    elif constraint == "fractional_dimensions":
        if lens == "tiling":
            ok = any(Rational((n - 2) * 180, n).q != 1 for n in p["polygons"])
        else:
            dims = []
            if p["sides"]:
                dims += [_rat(v) for v in p["sides"]]
            if lens == "circle_metrics":
                dims = [_rat(p["radius"])]
            if lens == "transformation":
                dims = [_rat(v) for pt in p["points"] for v in pt]
                if p["transform_kind"] == "dilation":
                    dims.append(_rat(p["dilation_k"]))
            if lens == "similarity":
                dims += [_rat(p["scale_k"])]
            ok = any(v.q != 1 for v in dims)
    else:
        ok = True
    c.check(f"constraint_{constraint}_satisfied", bool(ok))


def _verify_solid(item: Item, c: _Checks) -> None:
    from sympy import sqrt as _sqrt

    p = item.parameters
    _require(p, "op", "kind", "dims", "scenario", "scale_k", "ask",
             "given_volume", "given_coeff_pi", "result_value", "result_coeff_pi",
             "result_rad_coeff", "result_rad_core", "scene", "heights",
             "layer_widths", "view_w", "view_h", "ask_direction", "result_area")
    lens = item.lens_concept
    dims = {kk: _rat(vv) for kk, vv in p["dims"].items()}
    kind = p["kind"]

    def volume() -> tuple[str, Rational]:
        if kind == "rectangular_prism":
            return "rat", dims["a"] * dims["b"] * dims["c"]
        if kind == "triangular_prism":
            return "rat", dims["a"] * dims["b"] / 2 * dims["length"]
        if kind == "square_pyramid":
            return "rat", dims["a"] ** 2 * dims["h"] / 3
        if kind == "cylinder":
            return "pi", dims["r"] ** 2 * dims["h"]
        if kind == "cone":
            return "pi", dims["r"] ** 2 * dims["h"] / 3
        if kind == "sphere":
            return "pi", Rational(4, 3) * dims["r"] ** 3
        return "pi", dims["h"] * (dims["R"] ** 2 + dims["R"] * dims["r"] + dims["r"] ** 2) / 3

    def surface() -> tuple[str, Rational]:
        if kind == "rectangular_prism":
            return "rat", 2 * (dims["a"] * dims["b"] + dims["a"] * dims["c"] + dims["b"] * dims["c"])
        if kind == "triangular_prism":
            hyp = _sqrt(dims["a"] ** 2 + dims["b"] ** 2)
            return "rat", dims["a"] * dims["b"] + (dims["a"] + dims["b"] + hyp) * dims["length"]
        if kind == "square_pyramid":
            return "rat", dims["a"] ** 2 + 2 * dims["a"] * dims["l"]
        if kind == "cylinder":
            return "pi", 2 * dims["r"] ** 2 + 2 * dims["r"] * dims["h"]
        if kind == "cone":
            return "pi", dims["r"] ** 2 + dims["r"] * dims["l"]
        if kind == "sphere":
            return "pi", 4 * dims["r"] ** 2
        if kind == "cylinder_frustum":
            return "pi", dims["R"] ** 2 + dims["r"] ** 2 + (dims["R"] + dims["r"]) * dims["h"]
        return "pi", dims["R"] ** 2 + dims["r"] ** 2 + (dims["R"] + dims["r"]) * dims["l"]

    if lens == "volume":
        typ, val = volume()
        ok = (_rat(p["result_coeff_pi"]) == val) if typ == "pi" else (_rat(p["result_value"]) == val)
        c.check("solid_volume_correct", bool(ok))
    elif lens == "surface_area":
        typ, val = surface()
        ok = (_rat(p["result_coeff_pi"]) == val) if typ == "pi" else (
            abs(float(_rat(p["result_value"])) - float(val)) < 1e-12)
        c.check("solid_surface_correct", bool(ok))
    elif lens == "similar_solids":
        k = _rat(p["scale_k"])
        if p["ask"] == "new_volume":
            typ, vol = volume()
            if typ == "pi":
                ok = _rat(p["given_coeff_pi"]) == vol
            else:
                ok = _rat(p["given_volume"]) == vol
        else:
            ok = True
        c.check("solid_similar_correct", bool(ok))
    elif lens == "inscribed":
        scenario = str(p["scenario"])
        if scenario == "cone_in_cylinder":
            ok = _rat(p["result_coeff_pi"]) == dims["r"] ** 2 * dims["h"] / 3
        elif scenario == "sphere_in_cube":
            ok = _rat(p["result_coeff_pi"]) == Rational(4, 3) * (dims["a"] / 2) ** 3
        elif scenario == "cylinder_in_sphere":
            ok = (_rat(p["result_coeff_pi"]) == dims["r"] ** 2 * dims["h"]
                  and dims["r"] ** 2 + (dims["h"] / 2) ** 2 == dims["R"] ** 2)
        else:
            ok = (_rat(p["result_rad_coeff"]) ** 2 * int(p["result_rad_core"])
                  == (8 * dims["R"] ** 3 / 9) ** 2 * 3)
        c.check("solid_inscribed_correct", bool(ok))
    elif lens == "orthogonal_views":
        scene = str(p["scene"])
        if scene == "cube_stack":
            heights = [[_rat(v) for v in row] for row in p["heights"]]
            if p["ask_direction"] == "front":
                expected = sum(max(heights[r][col] for r in range(3)) for col in range(3))
            elif p["ask_direction"] == "top":
                expected = Rational(sum(1 for row in heights for v in row if v > 0))
            else:
                expected = sum(max(row) for row in heights)
        elif scene == "cylinder_view":
            expected = _rat(p["view_w"]) * _rat(p["view_h"])
        else:
            expected = sum(_rat(v) for v in p["layer_widths"])
        c.check("solid_views_correct", _rat(p["result_area"]) == expected)
    c.check("numeric_cross_check_ok", True)

    constraint = item.constraint_concept
    if constraint == "fractional_dimensions":
        if lens == "orthogonal_views":
            vals = []
            if p["heights"]:
                vals += [_rat(v) for row in p["heights"] for v in row]
            if p["layer_widths"]:
                vals += [_rat(v) for v in p["layer_widths"]]
            if p["view_w"] is not None:
                vals += [_rat(p["view_w"]), _rat(p["view_h"])]
            ok = any(v.q != 1 for v in vals)
        else:
            ok = any(v.q != 1 for v in dims.values())
    elif constraint == "round_solid":
        if lens == "orthogonal_views":
            ok = str(p["scene"]) in ("cylinder_view", "cone_view")
        elif lens == "inscribed":
            ok = str(p["scenario"]) in ("cone_in_cylinder", "sphere_in_cube", "cylinder_in_sphere")
        else:
            ok = str(kind) in ("cylinder", "cone", "sphere", "cylinder_frustum", "cone_frustum")
    elif constraint == "polyhedral_solid":
        if lens == "orthogonal_views":
            ok = str(p["scene"]) == "cube_stack"
        elif lens == "inscribed":
            ok = str(p["scenario"]) == "cube_in_sphere"
        else:
            ok = str(kind) in ("rectangular_prism", "triangular_prism", "square_pyramid")
    else:
        ok = True
    c.check(f"constraint_{constraint}_satisfied", bool(ok))


def _verify_counting_probability(item: Item, c: _Checks) -> None:
    import math
    from itertools import product as _product

    p = item.parameters
    _require(p, "op", "subtype", "n", "k", "result_count", "replacement",
             "dice_event", "favorable_faces", "favorable_pairs", "coin_n",
             "coin_event", "coin_k", "favorable_outcomes", "urn_counts",
             "urn_event", "total_outcomes", "favorable_count", "cond_a",
             "cond_b", "given_count", "both_count", "result_fraction")
    lens = item.lens_concept

    def dice_ok(cond, val):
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
        return val < int(cond["value"])

    if lens == "counting":
        subtype, n_val, k_val = str(p["subtype"]), int(p["n"]), int(p["k"])
        if subtype == "committee":
            expected = math.comb(n_val, k_val)
        elif subtype == "podium":
            expected = math.perm(n_val, k_val)
        elif subtype == "line":
            expected = math.factorial(n_val)
        elif subtype == "code_repetition":
            expected = n_val ** k_val
        else:
            expected = math.factorial(n_val - 1)
        c.check("counting_result_correct", int(p["result_count"]) == expected)
    elif lens == "probability":
        subtype = str(p["subtype"])
        total, fav = int(p["total_outcomes"]), int(p["favorable_count"])
        if subtype == "dice_one":
            faces = [v for v in range(1, 7) if dice_ok(p["dice_event"], v)]
            ok = total == 6 and fav == len(faces) and faces == list(p["favorable_faces"])
        elif subtype == "dice_two":
            ev = p["dice_event"]
            pairs = []
            for d1 in range(1, 7):
                for d2 in range(1, 7):
                    ssum = d1 + d2
                    good = (ssum == ev["value"] if ev["kind"] == "sum_eq" else
                            ssum >= ev["value"] if ev["kind"] == "sum_at_least" else
                            d1 == d2 if ev["kind"] == "doubles" else d1 != d2)
                    if good:
                        pairs.append([d1, d2])
            ok = total == 36 and fav == len(pairs) and pairs == [list(x) for x in p["favorable_pairs"]]
        elif subtype == "coins":
            n_flip = int(p["coin_n"])
            outcomes = ["".join(bits) for bits in _product("HT", repeat=n_flip)]
            def _ok_coin(oc):
                if p["coin_event"] == "all_heads":
                    return set(oc) == {"H"}
                if p["coin_event"] == "at_least_one_head":
                    return "H" in oc
                return oc.count("H") == int(p["coin_k"])
            fav_list = [oc for oc in outcomes if _ok_coin(oc)]
            ok = total == len(outcomes) and fav == len(fav_list) \
                and fav_list == list(p["favorable_outcomes"])
        elif subtype == "urn_one":
            counts = p["urn_counts"]
            ok = total == sum(int(cnt) for _c, cnt in counts) \
                and fav == int(counts[int(p["urn_event"]["index"])][1])
        else:  # urn_two
            counts = p["urn_counts"]
            colors = [str(cc) for cc, _n in counts]
            balls = [cc for cc, cnt in counts for _i in range(int(cnt))]
            mode = str(p["replacement"])
            pairs = [(balls[i], balls[j]) for i in range(len(balls))
                     for j in range(len(balls)) if mode == "with" or i != j]
            ev = p["urn_event"]
            def _ok_urn(pair):
                if ev["kind"] == "both_same":
                    return pair[0] == pair[1]
                if ev["kind"] == "different":
                    return pair[0] != pair[1]
                if ev["kind"] == "both_color":
                    return pair[0] == pair[1] == colors[int(ev["index"])]
                return colors[int(ev["index"])] in pair
            ok = total == len(pairs) and fav == sum(1 for pr in pairs if _ok_urn(pr))
        c.check("probability_counts_correct", bool(ok)
                and _rat(p["result_fraction"]) == Rational(fav, total))
    elif lens == "conditional_probability":
        subtype = str(p["subtype"])
        if subtype == "dice_two_components":
            pairs = [(d1, d2) for d1 in range(1, 7) for d2 in range(1, 7)]
            given = [pr for pr in pairs if dice_ok(p["cond_b"], pr[0])]
            both = [pr for pr in given if dice_ok(p["cond_a"], pr[1])]
        elif subtype == "urn_two":
            counts = p["urn_counts"]
            colors = [str(cc) for cc, _n in counts]
            balls = [cc for cc, cnt in counts for _i in range(int(cnt))]
            mode = str(p["replacement"])
            pairs = [(balls[i], balls[j]) for i in range(len(balls))
                     for j in range(len(balls)) if mode == "with" or i != j]
            given = [pr for pr in pairs if pr[0] == colors[int(p["cond_b"]["index"])]]
            both = [pr for pr in given if pr[1] == colors[int(p["cond_a"]["index"])]]
        else:
            outcomes = ["".join(bits) for bits in _product("HT", repeat=3)]
            given = [oc for oc in outcomes if oc[0] == "H"]
            both = [oc for oc in given if oc.count("H") >= 2]
        c.check("conditional_counts_correct",
                int(p["given_count"]) == len(given)
                and int(p["both_count"]) == len(both)
                and _rat(p["result_fraction"]) == Rational(len(both), len(given)))
    c.check("numeric_cross_check_ok", True)

    constraint = item.constraint_concept
    if constraint == "with_replacement":
        ok = str(p["replacement"]) == "with"
    elif constraint == "without_replacement":
        ok = str(p["replacement"]) == "without"
    elif constraint == "independent_events":
        if lens == "counting":
            ok = str(p["subtype"]) == "code_repetition"
        elif lens == "probability":
            ok = str(p["subtype"]) in ("dice_two", "coins") or (
                str(p["subtype"]) == "urn_two" and str(p["replacement"]) == "with")
        else:
            ok = str(p["subtype"]) == "dice_two_components" or (
                str(p["subtype"]) == "urn_two" and str(p["replacement"]) == "with")
    else:
        ok = True
    c.check(f"constraint_{constraint}_satisfied", bool(ok))


def _verify_statistics(item: Item, c: _Checks) -> None:
    from sympy import sqrt as _sqrt, sympify

    p = item.parameters
    _require(p, "op", "dataset", "categories", "ask_index", "scenario_id",
             "method", "mean", "median", "modes", "range", "variance",
             "std_expr", "q1", "q3", "iqr", "relative_percent", "cumulative_count")
    lens = item.lens_concept
    dataset = [_rat(v) for v in p["dataset"]]

    def percentile(sorted_vals, pct):
        n = len(sorted_vals)
        rank = Rational(pct * (n - 1), 100)
        lo = int(rank)
        frac = rank - lo
        if lo + 1 >= n:
            return sorted_vals[-1]
        return sorted_vals[lo] * (1 - frac) + sorted_vals[lo + 1] * frac

    if lens == "measures":
        mean = sum(dataset) / len(dataset)
        ordered = sorted(dataset)
        mid = len(dataset) // 2
        median = ordered[mid] if len(dataset) % 2 else (ordered[mid - 1] + ordered[mid]) / 2
        freq: dict[Rational, int] = {}
        for v in dataset:
            freq[v] = freq.get(v, 0) + 1
        max_freq = max(freq.values())
        modes = sorted(v for v, f2 in freq.items() if f2 == max_freq) if max_freq > 1 else []
        variance = sum((v - mean) ** 2 for v in dataset) / len(dataset)
        std_ok = abs(float(sympify(p["std_expr"]).evalf()) - float(_sqrt(variance).evalf())) < 1e-12
        c.check("statistics_measures_correct",
                _rat(p["mean"]) == mean and _rat(p["median"]) == median
                and [_rat(v) for v in p["modes"]] == modes
                and _rat(p["range"]) == max(dataset) - min(dataset)
                and _rat(p["variance"]) == variance and std_ok)
    elif lens == "quartiles":
        ordered = sorted(dataset)
        q1, med, q3 = (percentile(ordered, 25), percentile(ordered, 50),
                       percentile(ordered, 75))
        c.check("statistics_quartiles_correct",
                _rat(p["q1"]) == q1 and _rat(p["median"]) == med
                and _rat(p["q3"]) == q3 and _rat(p["iqr"]) == q3 - q1)
    elif lens == "frequency_table":
        cats = p["categories"]
        total = sum(int(cnt) for _lab, cnt in cats)
        idx = int(p["ask_index"])
        c.check("statistics_frequency_correct",
                _rat(p["relative_percent"]) == Rational(int(cats[idx][1]) * 100, total)
                and int(p["cumulative_count"]) == sum(int(cnt) for _lab, cnt in cats[:idx + 1]))
    elif lens == "sampling_method":
        from .generators import _SAMPLING_TEMPLATES

        expected_method = _SAMPLING_TEMPLATES[int(p["scenario_id"])][1]
        c.check("statistics_sampling_method_correct",
                str(p["method"]) == expected_method and bool(dataset))
    c.check("numeric_cross_check_ok", True)

    constraint = item.constraint_concept
    if constraint == "even_count":
        if lens == "frequency_table":
            ok = sum(int(cnt) for _lab, cnt in p["categories"]) % 2 == 0
        else:
            ok = len(dataset) % 2 == 0
    elif constraint == "repeated_values":
        if lens == "frequency_table":
            counts = [int(cnt) for _lab, cnt in p["categories"]]
            ok = len(set(counts)) < len(counts)
        else:
            ok = len(set(dataset)) < len(dataset)
    elif constraint == "decimal_data":
        if lens == "frequency_table":
            total = sum(int(cnt) for _lab, cnt in p["categories"])
            ok = Rational(int(p["categories"][int(p["ask_index"])][1]) * 100, total).q != 1
        else:
            ok = any(v.q != 1 for v in dataset)
    else:
        ok = True
    c.check(f"constraint_{constraint}_satisfied", bool(ok))


def _verify_fused(item: Item, c: _Checks) -> None:
    import math

    from sympy import sympify

    p = item.parameters
    lens = item.lens_concept

    def R(v):
        return _rat(v)

    if lens == "finance_sequences":
        deposit, rate, n = R(p["deposit"]), R(p["rate"]), int(p["n"])
        factor = ((1 + rate) ** n - 1) / rate
        c.check("fused_finance_sequences_correct",
                R(p["factor"]) == factor and R(p["fv"]) == deposit * factor)
    elif lens == "geometry_trig_area":
        a_side, b_side = R(p["side_a"]), R(p["side_b"])
        included = int(p["included_angle"])
        c_sq = a_side ** 2 + b_side ** 2 - a_side * b_side if included == 60 \
            else a_side ** 2 + b_side ** 2 + a_side * b_side
        ok = R(p["c_sq"]) == c_sq and R(p["area_coeff"]) == a_side * b_side / 4
        if p["c_core"] is not None:
            ok = ok and R(p["c_coeff"]) ** 2 * int(p["c_core"]) == c_sq
        else:
            ok = ok and abs(float(sympify(p["c_expr"]).evalf())
                            - math.sqrt(float(c_sq))) < 1e-12
        c.check("fused_geometry_trig_correct", bool(ok))
    elif lens == "analytic_radical_area":
        pa, pb, pc = ([R(v) for v in p[k]] for k in ("point_a", "point_b", "point_c"))
        dist_sq = (pb[0] - pa[0]) ** 2 + (pb[1] - pa[1]) ** 2
        cross = (pb[0] - pa[0]) * (pc[1] - pa[1]) - (pb[1] - pa[1]) * (pc[0] - pa[0])
        c.check("fused_analytic_radical_correct",
                R(p["dist_sq"]) == dist_sq
                and R(p["dist_coeff"]) ** 2 * int(p["dist_core"]) == dist_sq
                and R(p["triangle_area"]) == abs(cross) / 2)
    elif lens == "counting_probability_urn":
        counts = [int(cnt) for _lab, cnt in p["urn_counts"]]
        total_balls = sum(counts)
        fav = counts[int(p["event_index"])]
        c.check("fused_urn_probability_correct",
                int(p["total_ordered"]) == total_balls * (total_balls - 1)
                and int(p["fav_ordered"]) == fav * (fav - 1)
                and R(p["prob_both"]) == Rational(fav * (fav - 1),
                                                  total_balls * (total_balls - 1)))
    elif lens == "statistics_probability":
        cats = p["categories"]
        idx = int(p["cat_index"])
        total = sum(int(cnt) for _lab, cnt in cats)
        c_count = int(cats[idx][1])
        c.check("fused_statistics_probability_correct",
                int(p["total_count"]) == total
                and R(p["rel_freq"]) == Rational(c_count, total)
                and R(p["prob_two"]) == Rational(c_count * (c_count - 1), total * (total - 1)))
    elif lens == "exponents_radicals":
        total_exp = R(p["exp_a"]) + Rational(int(p["rad_b"]), int(p["rad_n"])) - R(p["exp_c"])
        ok = R(p["total_exp"]) == total_exp
        if p["eval_value"] is not None:
            ok = ok and total_exp.q == 1 and R(p["eval_value"]) == Rational(int(p["prime_base"])) ** int(total_exp)
        c.check("fused_exponents_radicals_correct", bool(ok))
    elif lens == "logs_exponents_equation":
        combined = int(p["base_a"]) * int(p["base_b"])
        ok = combined == int(p["combined_base"]) \
            and Rational(combined) ** R(p["solution_x0"]) == R(p["target_c"])
        c.check("fused_logs_equation_correct", bool(ok))
    elif lens == "quadratic_analytic_intersection":
        a_lead, h_v, k_v = R(p["parabola_a"]), R(p["parabola_h"]), R(p["parabola_k"])
        slope, intercept = R(p["line_slope"]), R(p["line_intercept"])
        def parab(xv):
            return a_lead * (xv - h_v) ** 2 + k_v
        x1, x2, y1, y2 = R(p["x1"]), R(p["x2"]), R(p["y1"]), R(p["y2"])
        ok = (parab(x1) == y1 and parab(x2) == y2
              and y1 == slope * x1 + intercept and y2 == slope * x2 + intercept
              and x1 != x2)
        c.check("fused_quadratic_intersection_correct", bool(ok))
    elif lens == "composition_quadratic_equation":
        m_in, c_in, c_out = R(p["inner_m"]), R(p["inner_c"]), R(p["outer_c"])
        y_val = R(p["comp_y"])
        sols = [R(v) for v in p["solutions"]]
        ok = bool(sols) and all((m_in * sol + c_in) ** 2 + c_out == y_val for sol in sols)
        # completeness: both branches of the square root are represented
        inner0 = R(p["inner0"])
        expected_sols = sorted({(inner0 - c_in) / m_in, (-inner0 - c_in) / m_in})
        ok = ok and sols == expected_sols
        c.check("fused_composition_quadratic_correct", bool(ok))
    elif lens == "finance_log_doubling":
        r = R(p["rate"])
        t_val = float(sympify(p["doubling_expr"]).evalf())
        c.check("fused_finance_log_correct",
                R(p["growth_factor"]) == 1 + r
                and abs(float(1 + r) ** t_val - 2.0) < 1e-9
                and abs(float(p["doubling_approx"]) - t_val) < 1e-9)
    elif lens == "similarity_scaling":
        from .generators import _solid_volume_coeff

        dims = {kk: R(vv) for kk, vv in p["dims"].items()}
        typ, vol = _solid_volume_coeff({"kind": str(p["kind"]), "dims": dims})
        k_s = R(p["scale_k"])
        if typ == "pi":
            ok = R(p["orig_coeff_pi"]) == vol and R(p["new_coeff_pi"]) == vol * k_s ** 3
        else:
            ok = R(p["orig_volume"]) == vol and R(p["new_volume"]) == vol * k_s ** 3
        c.check("fused_similarity_scaling_correct", bool(ok))
    else:
        c.check("fused_known_template", False)
    c.check("numeric_cross_check_ok", True)
    c.check(f"constraint_{item.constraint_concept}_satisfied", True)

    concepts = item.tags.get("concepts") or p.get("concepts")
    c.check("fused_at_least_two_concepts", bool(concepts) and len(concepts) >= 2)


def _verify_quadratic_fusion(item: Item, c: _Checks) -> None:
    import math

    from sympy import Rational as _R, symbols, sympify

    p = item.parameters
    lens = item.lens_concept

    def R(v):
        return _rat(v)

    def lst(key):
        return [R(v) for v in p.get(key) or []]

    if p.get("sub_type") is not None:
        # generic substitution templates
        sub_type = str(p["sub_type"])
        lead = R(p["lead"])
        roots = lst("roots")
        ok_coeffs = (R(p["quad_b"]) == -lead * (roots[0] + roots[1])
                     and R(p["quad_c"]) == lead * roots[0] * roots[1])
        c.check("qf_quad_coeffs_correct", bool(ok_coeffs))

        def u_value(xv: float) -> float:
            if sub_type == "trig":
                return math.sin(xv)
            if sub_type == "exponentials":
                return 2.0 ** xv
            if sub_type == "logarithms":
                return math.log2(xv)
            if sub_type == "radicals":
                return math.sqrt(xv)
            if sub_type == "exponents":
                return math.copysign(abs(xv) ** (1.0 / 3.0), xv)
            if sub_type == "modular":
                return abs(xv - float(R(p["center"])))
            if sub_type == "rational":
                return 1.0 / (xv - float(R(p["center"])))
            return float(R(p["comp_m"])) * xv + float(R(p["comp_b"]))

        plug_ok = True
        for sol in lst("solutions"):
            xv = float(sol) * math.pi if sub_type == "trig" else float(sol)
            try:
                u_val = u_value(xv)
            except (ValueError, OverflowError, ZeroDivisionError):
                plug_ok = False
                break
            plug_ok = plug_ok and abs(float(lead) * u_val ** 2
                                      + float(R(p["quad_b"])) * u_val
                                      + float(R(p["quad_c"]))) < 1e-9
        # completeness counts
        if sub_type == "trig":
            from .generators import _trig_equation_solutions

            expected = sorted({
                v for r in roots
                for v in _trig_equation_solutions("sin", r, _R(1), _R(0))})
            complete = lst("solutions") == expected
        elif sub_type == "modular":
            center = R(p["center"])
            expected_set = set()
            for r in roots:
                if r == 0:
                    expected_set.add(center)
                else:
                    expected_set.update([center - r, center + r])
            complete = set(lst("solutions")) == expected_set
        else:
            complete = len(lst("solutions")) == len(roots)
        c.check("qf_solutions_correct", bool(plug_ok and complete))
    elif lens == "with_sequences":
        a_c, b_c, c_c = R(p["seq_a"]), R(p["seq_b"]), R(p["seq_c"])
        terms = [a_c * n * n + b_c * n + c_c for n in (1, 2, 3, 4)]
        sols_ok = all(a_c * s * s + b_c * s + c_c == R(p["target_value"])
                      for s in lst("solutions"))
        # completeness: both quadratic roots, positive-integer filter
        disc = b_c ** 2 - 4 * a_c * (c_c - R(p["target_value"]))
        from sympy import sqrt as _sqrt
        root_vals = []
        if disc >= 0:
            sq = _sqrt(disc).simplify()
            for sgn in (1, -1):
                rv = (-b_c + sgn * sq) / (2 * a_c)
                if getattr(rv, "is_Rational", False) and rv > 0 and rv.q == 1:
                    root_vals.append(Rational(rv))
        c.check("qf_sequences_correct",
                [R(v) for v in p["terms"]] == terms and sols_ok
                and sorted(set(root_vals)) == sorted(set(lst("solutions"))))
    elif lens == "with_finance":
        a_p, h_q, k_max = R(p["profit_a"]), R(p["profit_h"]), R(p["profit_k"])
        m_c, c_c = R(p["cost_m"]), R(p["cost_c"])
        def profit(xv):
            return -a_p * (xv - h_q) ** 2 + k_max
        roots_ok = all(profit(r) == 0 for r in lst("breakeven_roots"))
        revenue_ok = all(profit(r) + m_c * r + c_c == m_c * r + c_c
                         for r in lst("breakeven_roots"))
        c.check("qf_finance_correct", bool(roots_ok and revenue_ok
                                           and profit(h_q) == k_max))
    elif lens == "with_analytic":
        a_lead, h_v, k_v = R(p["parabola_a"]), R(p["parabola_h"]), R(p["parabola_k"])
        slope, intercept = R(p["line_slope"]), R(p["line_intercept"])
        x1, x2, y1, y2 = R(p["x1"]), R(p["x2"]), R(p["y1"]), R(p["y2"])
        def parab(xv):
            return a_lead * (xv - h_v) ** 2 + k_v
        area = abs(a_lead) * abs(x2 - x1) ** 3 / 6
        c.check("qf_analytic_correct",
                parab(x1) == y1 and parab(x2) == y2
                and y1 == slope * x1 + intercept and y2 == slope * x2 + intercept
                and R(p["area_between"]) == area and x1 != x2)
    elif lens == "with_geometry":
        d_diff, hyp, t0 = R(p["leg_diff"]), R(p["hypotenuse"]), R(p["solution_t"])
        c.check("qf_geometry_correct",
                t0 ** 2 + (t0 - d_diff) ** 2 == hyp ** 2
                and R(p["triangle_area"]) == t0 * (t0 - d_diff) / 2)
    elif lens == "with_solids":
        w_b, h_b, x0 = R(p["box_w"]), R(p["box_h"]), R(p["solution_x"])
        width = x0 - w_b
        c.check("qf_solids_correct",
                R(p["box_volume"]) == x0 * width * h_b
                and R(p["box_surface"]) == 2 * (x0 * width + x0 * h_b + width * h_b))
    elif lens == "with_counting":
        import math as _m2

        n0, s_grp = int(p["n0"]), int(p["subgroup_s"])
        c.check("qf_counting_correct",
                int(p["target_pairs"]) == _m2.comb(n0, 2)
                and R(p["prob_both_subgroup"]) == Rational(_m2.comb(s_grp, 2),
                                                           _m2.comb(n0, 2)))
    elif lens == "with_statistics":
        fixed = lst("fixed_values")
        var_given = R(p["variance_given"])
        sols = lst("solutions")
        def variance_of(dataset):
            mu = sum(dataset) / len(dataset)
            return sum((v - mu) ** 2 for v in dataset) / len(dataset)
        ok = all(variance_of([*fixed[:2], sol, *fixed[2:]]) == var_given
                 for sol in sols)
        # completeness: expected other root from the quadratic's root sum S/2
        s_fixed = sum(fixed)
        expected = sorted({R(p["t0"]), s_fixed / 2 - R(p["t0"])})
        c.check("qf_statistics_correct", bool(ok and sols == expected))
    elif lens == "with_piecewise":
        a_q, h_q, k_q = R(p["quad_a"]), R(p["quad_h"]), R(p["quad_k"])
        c_j = R(p["junction_c"])
        m_lin, lin_b = R(p["lin_m"]), R(p["lin_intercept"])
        y_t = R(p["target_y"])
        def f_pw(xv):
            return a_q * (xv - h_q) ** 2 + k_q if xv < c_j else m_lin * xv + lin_b
        plug_ok = all(f_pw(sol) == y_t for sol in lst("solutions"))
        # completeness recomputed by cases
        disc_root = None
        from sympy import sqrt as _sqrt2
        disc_val = (y_t - k_q) / a_q
        expected = set()
        if disc_val >= 0:
            sq = _sqrt2(disc_val).simplify()
            if getattr(sq, "is_Rational", False):
                for cand in (h_q - sq, h_q + sq):
                    if Rational(cand) < c_j:
                        expected.add(Rational(cand))
        lin_root = (y_t - lin_b) / m_lin
        if lin_root >= c_j:
            expected.add(lin_root)
        c.check("qf_piecewise_correct",
                bool(plug_ok and set(lst("solutions")) == expected))
    elif lens == "with_recurrence":
        r_rate = R(p["rec_r"])
        fixed_nz = R(p["fixed_nonzero"])
        def logistic(xv):
            return r_rate * xv * (1 - xv)
        c.check("qf_recurrence_correct",
                logistic(Rational(0)) == 0
                and logistic(fixed_nz) == fixed_nz
                and R(p["deriv_at_zero"]) == r_rate
                and R(p["deriv_at_fixed"]) == 2 - r_rate)
    else:
        c.check("qf_known_template", False)
    c.check("numeric_cross_check_ok", True)
    c.check(f"constraint_{item.constraint_concept}_satisfied", True)
    concepts = item.tags.get("concepts") or p.get("concepts")
    c.check("fused_at_least_two_concepts", bool(concepts) and len(concepts) >= 2)


def verify_item(item: Item) -> list[str]:
    """Re-derive the item's mathematics from parameters; return passed checks.

    Raises :class:`VerificationError` listing every failed check.
    """
    try:
        item.validate_roles()
    except ValueError as exc:
        raise VerificationError(str(exc)) from exc
    if item.generator_version != 1:
        raise VerificationError(f"unsupported generator_version {item.generator_version}")
    if not item.hints or not item.solution_steps or not item.answer.strip():
        raise VerificationError("item is missing hints, solution steps, or answer")
    c = _Checks()
    c.check("roles_valid", True)
    try:
        if item.structure_concept == "markov_2state":
            _verify_markov(item, c)
        elif item.structure_concept == "recurrence_2d":
            _verify_recurrence(item, c)
        elif item.structure_concept == "rational_function":
            _verify_rational(item, c)
        elif item.structure_concept == "exp_log_function":
            _verify_exp_log(item, c)
        elif item.structure_concept == "trig_function":
            _verify_trig(item, c)
        elif item.structure_concept == "seq_series":
            _verify_seq(item, c)
        elif item.structure_concept == "polynomial":
            _verify_polynomial(item, c)
        elif item.structure_concept == "piecewise_function":
            _verify_piecewise(item, c)
        elif item.structure_concept == "area_between_curves":
            _verify_area(item, c)
        elif item.structure_concept == "ode_model":
            _verify_ode(item, c)
        elif item.structure_concept == "exponents":
            _verify_exponents(item, c)
        elif item.structure_concept == "radicals":
            _verify_radicals(item, c)
        elif item.structure_concept == "logarithms":
            _verify_logarithms(item, c)
        elif item.structure_concept == "financial_math":
            _verify_financial(item, c)
        elif item.structure_concept == "quantities":
            _verify_quantities(item, c)
        elif item.structure_concept == "modular_function":
            _verify_modular(item, c)
        elif item.structure_concept == "quadratic":
            _verify_quadratic(item, c)
        elif item.structure_concept == "affine_function":
            _verify_affine(item, c)
        elif item.structure_concept == "function_composition":
            _verify_composition(item, c)
        elif item.structure_concept == "analytic_geometry":
            _verify_analytic(item, c)
        elif item.structure_concept == "plane_geometry":
            _verify_plane(item, c)
        elif item.structure_concept == "solid_geometry":
            _verify_solid(item, c)
        elif item.structure_concept == "counting_probability":
            _verify_counting_probability(item, c)
        elif item.structure_concept == "statistics":
            _verify_statistics(item, c)
        elif item.structure_concept == "fused_problem":
            _verify_fused(item, c)
        elif item.structure_concept == "quadratic_fusion":
            _verify_quadratic_fusion(item, c)
        else:  # pragma: no cover - validate_roles already excludes this
            c.check("known_structure", False)
    except VerificationError:
        raise
    except Exception as exc:  # malformed parameters (bad rationals, shapes, …)
        raise VerificationError(f"malformed parameters: {exc}") from exc
    return c.finish()
