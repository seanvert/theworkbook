"""Fused problems: every item must genuinely combine >= 2 concepts, with
part (b) depending on part (a)'s result.  Checked by independent
recomputation from the stored parameters."""

import math
from dataclasses import replace

import pytest
from sympy import Rational

from theworkbook.generators import FUSED_TEMPLATES, generate_item
from theworkbook.oracle import VerificationError, verify_item


@pytest.mark.parametrize("lens", sorted(FUSED_TEMPLATES))
def test_every_fused_template_verifies_and_tags_two_concepts(lens):
    for difficulty in (1, 2, 3):
        item = generate_item(4242, "fused_problem", lens, "none", difficulty=difficulty)
        assert len(item.tags["concepts"]) >= 2
        assert verify_item(item)


def test_finance_sequences_annuity_formula():
    item = generate_item(10, "fused_problem", "finance_sequences", "none")
    p = item.parameters
    deposit, rate, n = Rational(p["deposit"]), Rational(p["rate"]), int(p["n"])
    assert Rational(p["fv"]) == deposit * (((1 + rate) ** n - 1) / rate)


def test_geometry_trig_area_independent():
    item = generate_item(11, "fused_problem", "geometry_trig_area", "none")
    p = item.parameters
    a_side, b_side = Rational(p["side_a"]), Rational(p["side_b"])
    included = int(p["included_angle"])
    assert Rational(p["c_sq"]) == (
        a_side ** 2 + b_side ** 2 - a_side * b_side if included == 60
        else a_side ** 2 + b_side ** 2 + a_side * b_side)
    # area = (ab/4)*sqrt(3) for both 60 and 120 degrees
    assert Rational(p["area_coeff"]) == a_side * b_side / 4


def test_analytic_area_shoelace():
    item = generate_item(12, "fused_problem", "analytic_radical_area", "none")
    p = item.parameters
    pa = [Rational(v) for v in p["point_a"]]
    pb = [Rational(v) for v in p["point_b"]]
    pc = [Rational(v) for v in p["point_c"]]
    cross = (pb[0] - pa[0]) * (pc[1] - pa[1]) - (pb[1] - pa[1]) * (pc[0] - pa[0])
    assert Rational(p["triangle_area"]) == abs(cross) / 2
    assert Rational(p["dist_sq"]) == (pb[0] - pa[0]) ** 2 + (pb[1] - pa[1]) ** 2


def test_statistics_probability_two_draws():
    item = generate_item(13, "fused_problem", "statistics_probability", "none")
    p = item.parameters
    cats = p["categories"]
    idx = int(p["cat_index"])
    total = sum(int(c) for _l, c in cats)
    c_count = int(cats[idx][1])
    assert Rational(p["rel_freq"]) == Rational(c_count, total)
    assert Rational(p["prob_two"]) == Rational(c_count * (c_count - 1),
                                               total * (total - 1))


def test_composition_quadratic_solutions_plug_back():
    item = generate_item(14, "fused_problem", "composition_quadratic_equation", "none")
    p = item.parameters
    m_in, c_in, c_out = Rational(p["inner_m"]), Rational(p["inner_c"]), Rational(p["outer_c"])
    for sol in p["solutions"]:
        sol_r = Rational(sol)
        assert (m_in * sol_r + c_in) ** 2 + c_out == Rational(p["comp_y"])


def test_finance_log_doubling_numeric():
    item = generate_item(15, "fused_problem", "finance_log_doubling", "none")
    p = item.parameters
    t_val = float(p["doubling_approx"])
    assert abs(float(1 + Rational(p["rate"])) ** t_val - 2.0) < 1e-9


def test_fused_tampered_deposit_rejected():
    item = generate_item(16, "fused_problem", "finance_sequences", "none")
    params = dict(item.parameters,
                  deposit=str(Rational(item.parameters["deposit"]) + 100))
    with pytest.raises(VerificationError):
        verify_item(replace(item, parameters=params))


def test_fused_tampered_point_rejected():
    item = generate_item(17, "fused_problem", "analytic_radical_area", "none")
    pts = [list(map(Rational, item.parameters[k]))
           for k in ("point_a", "point_b", "point_c")]
    pts[1][0] += 1
    params = dict(item.parameters,
                  point_b=[str(pts[1][0]), str(pts[1][1])])
    with pytest.raises(VerificationError):
        verify_item(replace(item, parameters=params))


@pytest.mark.parametrize("lens", sorted(FUSED_TEMPLATES))
def test_fused_replay_is_byte_exact(lens):
    first = generate_item(777, "fused_problem", lens, "none", difficulty=2)
    second = generate_item(777, "fused_problem", lens, "none", difficulty=2)
    assert first.to_dict() == second.to_dict()
    assert "(a)" in first.statement and "(b)" in first.statement
