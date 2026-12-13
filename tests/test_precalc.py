"""Pre-calculus slice: independent invariant checks per new structure family,
plus tamper detection via the redundant parameter representations."""

import math
from dataclasses import replace

import pytest
from sympy import Rational, apart, cos, limit, pi, sin, symbols, sympify

from theworkbook.generators import generate_item
from theworkbook.oracle import VerificationError, verify_item

X = symbols("x")


def _poly(lead, roots):
    expr = Rational(lead)
    for r in roots:
        expr *= (X - Rational(r))
    return expr.expand()


def _counts(values):
    out: dict[Rational, int] = {}
    for v in values:
        out[Rational(v)] = out.get(Rational(v), 0) + 1
    return out


# --- rational functions -----------------------------------------------------

def test_rational_hole_is_genuine_0_over_0_withfinite_limit():
    item = generate_item(5, "rational_function", "graph", "has_hole")
    p = item.parameters
    big_p = _poly(p["lead"], p["num_roots"])
    big_q = _poly(1, p["den_roots"])
    nc, dc = _counts(p["num_roots"]), _counts(p["den_roots"])
    holes = [r for r in dc if nc.get(r, 0) >= dc[r] and nc.get(r, 0) >= 1]
    assert holes
    for r in holes:
        assert big_p.subs(X, r) == 0 and big_q.subs(X, r) == 0
        lim = limit(big_p / big_q, X, r)
        assert lim.is_finite and lim.free_symbols == set()


def test_rational_partial_fractions_identity():
    item = generate_item(6, "rational_function", "partial_fractions", "none")
    p = item.parameters
    expr = _poly(p["lead"], p["num_roots"]) / _poly(1, p["den_roots"])
    assert (apart(expr, X) - expr).simplify() == 0


def test_rational_tampered_root_rejected():
    item = generate_item(7, "rational_function", "graph", "none")
    roots = list(item.parameters["num_roots"])
    roots[0] = str(Rational(roots[0]) + 1)
    params = dict(item.parameters, num_roots=roots)
    with pytest.raises(VerificationError):
        verify_item(replace(item, parameters=params))


# --- exponential / logarithmic ----------------------------------------------

def test_exp_inverse_round_trip_independently():
    item = generate_item(8, "exp_log_function", "inverse", "none")
    p = item.parameters
    a, b, h, d = (float(p[k]) for k in ("a", "b", "h", "d"))
    x_test = h + 1.0
    y_test = a * b ** (x_test - h) + d
    x_back = h + math.log((y_test - d) / a) / math.log(b)
    assert abs(x_back - x_test) < 1e-12
    verify_item(item)


def test_exp_tampered_base_rejected():
    item = generate_item(9, "exp_log_function", "equation", "none")
    params = dict(item.parameters, b="5" if item.parameters["b"] != "5" else "7")
    with pytest.raises(VerificationError):
        verify_item(replace(item, parameters=params))


# --- trig ---------------------------------------------------------------------

def test_trig_period_and_eval_values_independently():
    item = generate_item(10, "trig_function", "evaluation", "none")
    p = item.parameters
    a, b, phi, d = (float(Rational(p[k])) for k in ("a", "b_freq", "phi", "d"))
    fn = math.sin if p["form"] == "sin" else math.cos
    period = 2 * math.pi / b
    for xc_str, stored in zip(p["eval_coeffs"], p["eval_values"]):
        xc = float(Rational(xc_str))
        direct = a * fn(b * xc * math.pi + phi * math.pi) + d
        assert abs(float(sympify(stored, rational=True).evalf()) - direct) < 1e-12
        assert abs(fn(b * (xc + period / math.pi) * math.pi + phi * math.pi)
                   - fn(b * xc * math.pi + phi * math.pi)) < 1e-12


def test_trig_equation_solution_count_matches_solveset():
    from sympy import Interval, solveset

    item = generate_item(11, "trig_function", "equation", "none")
    p = item.parameters
    a, b, phi, d = (Rational(p["a"]), Rational(p["b_freq"]),
                    Rational(p["phi"]), Rational(p["d"]))
    fn = sin if p["form"] == "sin" else cos
    expr = a * fn(b * X + phi * pi) + d
    target = sympify(p["target_y"], rational=True)
    solutions = solveset(expr - target, X, domain=Interval(0, 2 * pi))
    inside = item.answer.split("\\{", 1)[1].split("\\}", 1)[0]
    claimed = inside.count(",") + 1 if inside.strip() else 0
    assert claimed == len(solutions) >= 1


def test_trig_tampered_amplitude_rejected():
    for seed in range(20, 40):
        item = generate_item(seed, "trig_function", "evaluation", "none")
        p = item.parameters
        # only useful if some eval point sees a nonzero trig value
        vals = [sympify(v, rational=True) for v in p["eval_values"]]
        ds = [sympify(p["d"], rational=True)]
        if any(v != ds[0] for v in vals):
            params = dict(p, a=str(Rational(p["a"]) + 1))
            with pytest.raises(VerificationError):
                verify_item(replace(item, parameters=params))
            return
    raise AssertionError("no seed produced a tamper-sensitive trig item")


# --- sequences & series -------------------------------------------------------

def _test_term(p, k):
    a1 = Rational(p["a1"])
    if p["kind"] == "arithmetic":
        return a1 + (k - 1) * Rational(p["difference"])
    return a1 * Rational(p["ratio"]) ** (k - 1)


def test_seq_sum_and_eval_against_brute_force():
    for seed in range(50, 58):
        item = generate_item(seed, "seq_series", "sum", "none")
        p = item.parameters
        brute_sum = sum(_test_term(p, k) for k in range(1, p["sum_n"] + 1))
        assert Rational(p["sum_value"]) == brute_sum
        assert Rational(p["eval_value"]) == _test_term(p, p["eval_n"])
        verify_item(item)


def test_seq_tampered_ratio_rejected():
    for seed in range(60, 80):
        item = generate_item(seed, "seq_series", "closed_form", "none")
        if item.parameters["kind"] != "geometric":
            continue
        params = dict(item.parameters)
        params["ratio"] = str(Rational(params["ratio"]) + 1)
        with pytest.raises(VerificationError):
            verify_item(replace(item, parameters=params))
        return
    raise AssertionError("no geometric seed found")


# --- registry / replay --------------------------------------------------------

@pytest.mark.parametrize("structure,lens", [
    ("rational_function", "graph"),
    ("exp_log_function", "inverse"),
    ("trig_function", "equation"),
    ("seq_series", "sum"),
])
def test_precalc_replay_is_byte_exact(structure, lens):
    first = generate_item(123, structure, lens, "none", difficulty=2)
    second = generate_item(123, structure, lens, "none", difficulty=2)
    assert first.to_dict() == second.to_dict()


@pytest.mark.parametrize("structure,lens,constraint", [
    ("rational_function", "graph", "stochastic"),
    ("exp_log_function", "graph", "has_hole"),
    ("trig_function", "recurrence", "none"),
    ("seq_series", "eigen", "none"),
    ("trig_function", "graph", "alternating"),
])
def test_precalc_invalid_fusions_rejected(structure, lens, constraint):
    with pytest.raises(ValueError):
        generate_item(1, structure, lens, constraint)
