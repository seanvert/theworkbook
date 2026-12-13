"""FUVEST-gap slice: independent recomputation from stored parameters."""

import math
from dataclasses import replace

import pytest
from sympy import Poly, Rational, expand, sin, cos, tan, pi, symbols, sympify

from theworkbook.generators import generate_item
from theworkbook.oracle import VerificationError, verify_item

X = symbols("x")


# --- financial / quantities -----------------------------------------------------

def test_financial_amounts_recompute():
    item = generate_item(5, "financial_math", "compare", "none")
    p = item.parameters
    principal, rate, t = Rational(p["principal"]), Rational(p["rate"]), int(p["time"])
    assert Rational(p["fv_simple"]) == principal * (1 + rate * t)
    assert Rational(p["fv_compound"]) == principal * (1 + rate) ** t


def test_financial_tampered_principal_rejected():
    item = generate_item(6, "financial_math", "amount", "none")
    params = dict(item.parameters, principal=str(Rational(item.parameters["principal"]) + 100))
    with pytest.raises(VerificationError):
        verify_item(replace(item, parameters=params))


def test_quantities_scientific_and_units():
    sci = generate_item(7, "quantities", "scientific_notation", "none")
    p = sci.parameters
    mantissa = Rational(p["mantissa"])
    assert 1 <= mantissa < 10
    assert Rational(p["decimal_value"]) == mantissa * Rational(10) ** int(p["exp10"])
    units = generate_item(8, "quantities", "unit_conversion", "none")
    q = units.parameters
    assert Rational(q["target_value"]) == Rational(q["source_value"]) * Rational(q["factor"])


def test_quantities_binary_roundtrip():
    item = generate_item(9, "quantities", "number_bases", "none")
    binary = item.parameters["binary_string"]
    if "." in binary:
        ip, fp = binary.split(".")
    else:
        ip, fp = binary, ""
    value = Rational(int(ip, 2) if ip else 0) + sum(
        Rational(1, 2 ** (i + 1)) for i, b in enumerate(fp) if b == "1")
    assert value == Rational(item.parameters["decimal_value"])


# --- modular / quadratic / affine / composition -------------------------------

def test_modular_equation_solutions_satisfy():
    for seed in range(20, 30):
        item = generate_item(seed, "modular_function", "equation", "none")
        p = item.parameters
        a, h, k = Rational(p["a"]), Rational(p["h"]), Rational(p["k"])
        for sol in p["solutions"]:
            assert a * abs(Rational(sol) - h) + k == Rational(p["target_y"])


def test_quadratic_roots_satisfy_equation():
    item = generate_item(21, "quadratic", "roots", "two_distinct_roots")
    p = item.parameters
    a, h, k = Rational(p["a"]), Rational(p["h"]), Rational(p["k"])
    expr = a * (X - h) ** 2 + k
    assert len(p["root_exprs"]) == 2
    for e in p["root_exprs"]:
        assert expr.subs(X, sympify(e, rational=True)).simplify() == 0


def test_affine_points_on_line_and_parallel_slope():
    item = generate_item(22, "affine_function", "slope_intercept", "none")
    p = item.parameters
    a, b = Rational(p["a"]), Rational(p["b"])
    for x_s, y_s in p["points"]:
        assert Rational(y_s) == a * Rational(x_s) + b


def test_composition_nested_evaluation():
    def ev(spec, val):
        if spec["kind"] == "linear":
            return Rational(spec["m"]) * val + Rational(spec["c"])
        if spec["kind"] == "quadratic":
            return val ** 2 + Rational(spec["c"])
        return Rational(2) ** val

    item = generate_item(23, "function_composition", "composition_evaluate", "none")
    p = item.parameters
    a_point = Rational(p["eval_point"])
    assert ev(p["outer"], ev(p["inner"], a_point)) == Rational(p["eval_fg"])
    assert ev(p["inner"], ev(p["outer"], a_point)) == Rational(p["eval_gf"])


# --- analytic / plane / solid ---------------------------------------------------

def test_analytic_line_and_system_solution():
    line = generate_item(30, "analytic_geometry", "line_equation", "none")
    p = line.parameters
    if p["slope"] is not None:
        slope = (Rational(p["p2"][1]) - Rational(p["p1"][1])) / (
            Rational(p["p2"][0]) - Rational(p["p1"][0]))
        assert Rational(p["slope"]) == slope
    system = generate_item(31, "analytic_geometry", "linear_system", "none")
    q = system.parameters
    if q["classification"] == "unique":
        sol = [Rational(v) for v in q["solution"]]
        for row, rhs in zip(q["matrix"], q["rhs"]):
            assert sum(Rational(row[j]) * sol[j] for j in range(len(sol))) == Rational(rhs)


def test_plane_right_triangle_and_tiling():
    item = None
    for seed in range(32, 60):
        probe = generate_item(seed, "plane_geometry", "triangle_metrics", "right_triangle")
        if probe.parameters["subtype"] == "right":
            item = probe
            break
    assert item is not None
    p = item.parameters
    a_leg, b_leg = (Rational(v) for v in p["sides"])
    assert Rational(p["hyp_coeff"]) ** 2 * int(p["hyp_core"]) == a_leg ** 2 + b_leg ** 2
    tiling = generate_item(33, "plane_geometry", "tiling", "none")
    total = sum(Rational((n - 2) * 180, n) for n in tiling.parameters["polygons"])
    assert Rational(tiling.parameters["interior_sum"]) == total
    assert bool(tiling.parameters["tiles"]) == (total == 360)


def test_solid_cylinder_volume_and_views():
    for seed in range(40, 60):
        item = generate_item(seed, "solid_geometry", "volume", "round_solid")
        if item.parameters["kind"] != "cylinder":
            continue
        d = {k: Rational(v) for k, v in item.parameters["dims"].items()}
        assert Rational(item.parameters["result_coeff_pi"]) == d["r"] ** 2 * d["h"]
        break
    views = generate_item(41, "solid_geometry", "orthogonal_views", "polyhedral_solid")
    q = views.parameters
    heights = [[Rational(v) for v in row] for row in q["heights"]]
    if q["ask_direction"] == "front":
        expected = sum(max(heights[r][c] for r in range(3)) for c in range(3))
    elif q["ask_direction"] == "top":
        expected = Rational(sum(1 for row in heights for v in row if v > 0))
    else:
        expected = sum(max(row) for row in heights)
    assert Rational(q["result_area"]) == expected


# --- counting / probability / statistics -------------------------------------------

def test_counting_committee_and_dice_probability():
    item = generate_item(50, "counting_probability", "counting", "none")
    p = item.parameters
    if p["subtype"] == "committee":
        assert p["result_count"] == math.comb(int(p["n"]), int(p["k"]))
    dice = generate_item(51, "counting_probability", "probability", "none")
    q = dice.parameters
    if q["subtype"] == "dice_two":
        assert q["favorable_count"] == len(q["favorable_pairs"])
        assert Rational(q["result_fraction"]) == Rational(
            q["favorable_count"], q["total_outcomes"])


def test_statistics_measures_recompute():
    item = generate_item(52, "statistics", "measures", "none")
    p = item.parameters
    data = [Rational(v) for v in p["dataset"]]
    mean = sum(data) / len(data)
    assert Rational(p["mean"]) == mean
    variance = sum((v - mean) ** 2 for v in data) / len(data)
    assert Rational(p["variance"]) == variance


def test_trig_tangent_asymptote_blows_up():
    item = generate_item(53, "trig_function", "tangent_graph", "none")
    p = item.parameters
    a, b, phi, d = (Rational(p[k]) for k in ("a", "b_freq", "phi", "d"))
    period_coeff = Rational(1) / b
    asymptotes = sorted({
        (Rational(1, 2) + k - phi) / b for k in range(-4, 5)
        if 0 <= (Rational(1, 2) + k - phi) / b < period_coeff})
    assert asymptotes
    xv = float(asymptotes[0]) * math.pi + 0.001
    value = float(a) * math.tan(float(b) * xv + float(phi) * math.pi) + float(d)
    assert abs(value) > 50


def test_polynomial_division_identity():
    item = generate_item(54, "polynomial", "division", "none")
    # rebuild f from the stored coefficients and check divmod by (x - point)
    from sympy import div as _div
    coeffs = [Rational(c) for c in item.parameters["poly_coeffs"]]
    degree = len(coeffs) - 1
    fexpr = sum(coeffs[i] * X ** (degree - i) for i in range(len(coeffs)))
    point = Rational(item.parameters["point"])
    quotient, remainder = _div(fexpr, X - point, X)
    assert expand(quotient * (X - point) + remainder - fexpr) == 0
    assert remainder == fexpr.subs(X, point)


def test_binomial_expansion_numeric_identity():
    item = generate_item(55, "exponents", "expansion", "none")
    b = item.parameters["binomial"]
    u, v, n = Rational(b["u"]), Rational(b["v"]), int(b["n"])
    lhs = (u * 2 + v * 3) ** n
    rhs = sum(Rational(t["coeff"]) * 2 ** int(t["p1"]) * 3 ** int(t["p2"])
              for t in b["expanded_terms"])
    assert lhs == rhs


# --- tamper / invalid / replay -----------------------------------------------------

def test_solid_tampered_dimension_rejected():
    item = generate_item(60, "solid_geometry", "volume", "none")
    dims = dict(item.parameters["dims"])
    key = next(iter(dims))
    dims[key] = str(Rational(dims[key]) + 1)
    with pytest.raises(VerificationError):
        verify_item(replace(item, parameters=dict(item.parameters, dims=dims)))


def test_statistics_tampered_dataset_rejected():
    item = generate_item(61, "statistics", "measures", "none")
    data = list(item.parameters["dataset"])
    data[0] = str(Rational(data[0]) + 5)
    with pytest.raises(VerificationError):
        verify_item(replace(item, parameters=dict(item.parameters, dataset=data)))


@pytest.mark.parametrize("structure,lens,constraint", [
    ("financial_math", "graph", "none"),
    ("quantities", "integral", "none"),
    ("analytic_geometry", "volume", "none"),
    ("plane_geometry", "probability", "none"),
    ("solid_geometry", "tiling", "none"),
    ("counting_probability", "volume", "none"),
    ("statistics", "derivative", "none"),
    ("modular_function", "integral", "none"),
    ("quadratic", "graph", "none"),
    ("affine_function", "roots", "none"),
    ("function_composition", "graph", "none"),
])
def test_fuvest_invalid_fusions_rejected(structure, lens, constraint):
    with pytest.raises(ValueError):
        generate_item(1, structure, lens, constraint)


@pytest.mark.parametrize("structure,lens", [
    ("financial_math", "compare"), ("quantities", "rounding_error"),
    ("analytic_geometry", "linear_system"), ("plane_geometry", "tiling"),
    ("solid_geometry", "orthogonal_views"), ("counting_probability", "conditional_probability"),
    ("statistics", "quartiles"), ("modular_function", "inequality"),
    ("quadratic", "roots"), ("affine_function", "parallel_perpendicular"),
    ("function_composition", "composition_equation"),
])
def test_fuvest_replay_is_byte_exact(structure, lens):
    first = generate_item(777, structure, lens, "none", difficulty=2)
    second = generate_item(777, structure, lens, "none", difficulty=2)
    assert first.to_dict() == second.to_dict()
