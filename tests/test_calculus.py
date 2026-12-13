"""Calculus slice: independent invariant checks per new structure family,
plus tamper detection via redundant parameter representations."""

import math
from dataclasses import replace

import pytest
from sympy import Rational, diff, exp, integrate, symbols, sympify

from theworkbook.generators import generate_item
from theworkbook.oracle import VerificationError, verify_item

X = symbols("x")


def _poly_from_params(p, lead_key, roots_key):
    expr = Rational(p[lead_key])
    for r in p[roots_key]:
        expr *= (X - Rational(r))
    return expr.expand()


# --- polynomials --------------------------------------------------------------

def test_polynomial_derivative_roots_are_exact():
    for seed in range(5, 10):
        item = generate_item(seed, "polynomial", "critical_points", "none")
        p = item.parameters
        fprime = _poly_from_params(p, "deriv_lead", "deriv_roots")
        fexpr = integrate(fprime, X) + Rational(p["const"])
        assert diff(fexpr, X) == fprime
        assert all(fprime.subs(X, Rational(r)) == 0 for r in p["deriv_roots"])
        verify_item(item)


def test_polynomial_optimization_extrema_by_brute_sampling():
    item = generate_item(11, "polynomial", "optimization", "none")
    p = item.parameters
    fprime = _poly_from_params(p, "deriv_lead", "deriv_roots")
    fexpr = integrate(fprime, X) + Rational(p["const"])
    lo, hi = (Rational(v) for v in p["interval"])
    candidates = [lo, hi] + [Rational(r) for r in set(p["deriv_roots"])
                             if lo < Rational(r) < hi]
    values = [fexpr.subs(X, c) for c in candidates]
    # dense numeric sampling must not beat the candidate extrema
    samples = [float(fexpr.subs(X, float(lo) + (float(hi - lo)) * i / 200))
               for i in range(201)]
    assert max(samples) <= float(max(values)) + 1e-9
    assert min(samples) >= float(min(values)) - 1e-9
    verify_item(item)


def test_polynomial_integral_by_numeric_quadrature():
    item = generate_item(12, "polynomial", "integral", "none")
    p = item.parameters
    fprime = _poly_from_params(p, "deriv_lead", "deriv_roots")
    fexpr = integrate(fprime, X) + Rational(p["const"])
    lo, hi = (float(Rational(v)) for v in p["interval"])
    panels = 400
    step = (hi - lo) / panels
    total = 0.0
    for i in range(panels + 1):
        w = 1 if i in (0, panels) else (4 if i % 2 else 2)
        total += w * float(fexpr.subs(X, lo + i * step))
    anti = integrate(fexpr, X)
    exact = float(anti.subs(X, hi) - anti.subs(X, lo))
    assert abs(total * step / 3 - exact) < 1e-6 * max(1.0, abs(exact))


def test_polynomial_tampered_root_rejected():
    item = generate_item(13, "polynomial", "critical_points", "none")
    roots = list(item.parameters["deriv_roots"])
    roots[0] = str(Rational(roots[0]) + 1)
    with pytest.raises(VerificationError):
        verify_item(replace(item, parameters=dict(item.parameters, deriv_roots=roots)))


# --- piecewise ------------------------------------------------------------------

def test_piecewise_limits_by_numeric_approach():
    for seed in range(20, 26):
        item = generate_item(seed, "piecewise_function", "limits", "none")
        p = item.parameters
        c = float(Rational(p["c"]))
        a2, a1, a0 = (float(Rational(v)) for v in p["left_coeffs"])
        left_at = a2 * (c - 1e-7) ** 2 + a1 * (c - 1e-7) + a0
        assert abs(left_at - float(Rational(p["left_limit"]))) < 1e-5
        eps = 1e-7
        right_at = (float(Rational(p["right_a"])) * eps ** 2
                    + float(Rational(p["right_b"])) * eps
                    + float(Rational(p["right_const"])))
        assert abs(right_at - float(Rational(p["right_limit"]))) < 1e-5


def test_piecewise_parameter_continuity_solution():
    item = generate_item(27, "piecewise_function", "parameter_continuity", "none")
    p = item.parameters
    # intended k equals the left limit, and it is stored as right_const
    assert Rational(p["right_const"]) == Rational(p["left_limit"])
    verify_item(item)


def test_piecewise_tampered_coefficient_rejected():
    item = generate_item(28, "piecewise_function", "continuity", "none")
    coeffs = list(item.parameters["left_coeffs"])
    coeffs[2] = str(Rational(coeffs[2]) + 1)
    with pytest.raises(VerificationError):
        verify_item(replace(item, parameters=dict(item.parameters, left_coeffs=coeffs)))


# --- area between curves -----------------------------------------------------------

def test_area_signed_integral_and_intersections():
    item = generate_item(30, "area_between_curves", "area", "none")
    p = item.parameters
    diff_expr = _poly_from_params(p, "diff_lead", "roots")
    lo, hi = (Rational(v) for v in p["interval"])
    anti = integrate(diff_expr, X)
    signed = anti.subs(X, hi) - anti.subs(X, lo)
    assert signed == Rational(p["signed_integral"])
    assert abs(signed) == Rational(p["area"])
    # every root is a genuine intersection (f - g = 0 there)
    assert all(diff_expr.subs(X, Rational(r)) == 0 for r in p["roots"])


def test_area_tampered_root_rejected():
    item = generate_item(31, "area_between_curves", "area", "none")
    roots = list(item.parameters["roots"])
    roots[0] = str(Rational(roots[0]) + 1)
    with pytest.raises(VerificationError):
        verify_item(replace(item, parameters=dict(item.parameters, roots=roots)))


# --- ODE model -----------------------------------------------------------------------

def test_ode_solution_satisfies_equation_and_ic():
    for seed in range(40, 46):
        item = generate_item(seed, "ode_model", "solve", "none")
        p = item.parameters
        k, y_eq, m = Rational(p["k"]), Rational(p["y_eq"]), Rational(p["m"])
        assert m == -k * y_eq
        sol = y_eq + (Rational(p["y0"]) - y_eq) * exp(k * (X - Rational(p["x0"])))
        assert (diff(sol, X) - (k * sol + m)).simplify() == 0
        assert sol.subs(X, Rational(p["x0"])) == Rational(p["y0"])
        stored = sympify(p["eval_value"], rational=True)
        assert (sol.subs(X, Rational(p["eval_x"])) - stored).simplify() == 0


def test_ode_tampered_k_rejected():
    item = generate_item(47, "ode_model", "solve", "none")
    params = dict(item.parameters, k=str(Rational(item.parameters["k"]) + 1))
    with pytest.raises(VerificationError):
        verify_item(replace(item, parameters=params))


# --- calculus lenses on existing structures ------------------------------------------

def test_exp_derivative_matches_central_difference():
    item = generate_item(50, "exp_log_function", "derivative", "none")
    p = item.parameters
    a, b, h, d = (float(Rational(p[k])) for k in ("a", "b", "h", "d"))
    pt = float(Rational(p["eval_points"][0]))
    exact = a * math.log(b) * b ** (pt - h)
    eps = 1e-6
    numeric = ((a * b ** (pt + eps - h) + d) - (a * b ** (pt - eps - h) + d)) / (2 * eps)
    assert abs(numeric - exact) < 1e-5 * max(1.0, abs(exact))


def test_rational_limit_at_hole_matches_sympy_limit():
    from sympy import limit

    item = generate_item(51, "rational_function", "limit_at_hole", "none")
    p = item.parameters
    big_p = _poly_from_params(p, "lead", "num_roots")
    big_q = Rational(1)
    for r in p["den_roots"]:
        big_q *= (X - Rational(r))
    nc = {}
    for r in p["num_roots"]:
        nc[Rational(r)] = nc.get(Rational(r), 0) + 1
    dc = {}
    for r in p["den_roots"]:
        dc[Rational(r)] = dc.get(Rational(r), 0) + 1
    holes = [r for r in dc if nc.get(r, 0) >= dc[r] and nc.get(r, 0) >= 1]
    assert holes
    lim = limit(big_p / big_q, X, holes[0])
    assert lim.is_finite


def test_trig_integral_over_period_equals_midline_times_period():
    item = generate_item(52, "trig_function", "integral", "none")
    p = item.parameters
    b, d = Rational(p["b_freq"]), Rational(p["d"])
    period = 2 * math.pi / float(b)
    # numeric quadrature of the sampled function over one period
    a, phi = float(Rational(p["a"])), float(Rational(p["phi"]))
    fn = math.sin if p["form"] == "sin" else math.cos
    panels = 400
    step = period / panels
    total = 0.0
    for i in range(panels + 1):
        w = 1 if i in (0, panels) else (4 if i % 2 else 2)
        xv = i * step
        total += w * (a * fn(float(b) * xv + phi * math.pi) + float(d))
    assert abs(total * step / 3 - float(d) * period) < 1e-6


# --- registry / replay ---------------------------------------------------------------

@pytest.mark.parametrize("structure,lens", [
    ("polynomial", "optimization"),
    ("piecewise_function", "derivative_at_junction"),
    ("area_between_curves", "area"),
    ("ode_model", "long_term"),
    ("exp_log_function", "integral"),
    ("trig_function", "derivative"),
    ("rational_function", "limit_at_hole"),
])
def test_calculus_replay_is_byte_exact(structure, lens):
    first = generate_item(321, structure, lens, "none", difficulty=2)
    second = generate_item(321, structure, lens, "none", difficulty=2)
    assert first.to_dict() == second.to_dict()


@pytest.mark.parametrize("structure,lens,constraint", [
    ("polynomial", "graph", "none"),
    ("piecewise_function", "integral", "none"),
    ("area_between_curves", "derivative", "none"),
    ("ode_model", "graph", "none"),
    ("polynomial", "integral", "has_hole"),
    ("ode_model", "solve", "alternating"),
])
def test_calculus_invalid_fusions_rejected(structure, lens, constraint):
    with pytest.raises(ValueError):
        generate_item(1, structure, lens, constraint)
