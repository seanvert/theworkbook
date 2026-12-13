"""Quadratic fusion: every item mixes the quadratic-equation concept with a
second topic, with part (b) depending on part (a)'s quadratic result."""

import json
import math
from dataclasses import replace

import pytest
from sympy import Rational

from theworkbook.cli import main
from theworkbook.generators import generate_item
from theworkbook.ir import STRUCTURE_LENSES
from theworkbook.oracle import VerificationError, verify_item

LENSES = sorted(STRUCTURE_LENSES["quadratic_fusion"])


@pytest.mark.parametrize("lens", LENSES)
def test_every_topic_pairing_generates_verified_fusion(lens):
    item = generate_item(4242, "quadratic_fusion", lens, "none", difficulty=2)
    assert len(item.tags["concepts"]) >= 2
    assert item.tags["concepts"][0] == "quadratic equations" or \
        "quadratic" in item.tags["concepts"][0].lower() or \
        "quadratic" in " ".join(item.tags["concepts"]).lower()
    assert "(a)" in item.statement and "(b)" in item.statement
    verify_item(item)


def test_generic_trig_solutions_satisfy_quadratic_in_sine():
    item = generate_item(10, "quadratic_fusion", "with_trig", "none")
    p = item.parameters
    lead, qb, qc = Rational(p["lead"]), Rational(p["quad_b"]), Rational(p["quad_c"])
    for coeff_s in p["solutions"]:
        u_val = math.sin(float(Rational(coeff_s)) * math.pi)
        assert abs(float(lead) * u_val ** 2 + float(qb) * u_val + float(qc)) < 1e-9


def test_generic_exponential_solutions_plug_back():
    item = generate_item(11, "quadratic_fusion", "with_exponentials", "none")
    p = item.parameters
    lead, qb, qc = Rational(p["lead"]), Rational(p["quad_b"]), Rational(p["quad_c"])
    for sol in p["solutions"]:
        u_val = 2.0 ** float(Rational(sol))
        assert abs(float(lead) * u_val ** 2 + float(qb) * u_val + float(qc)) < 1e-9


def test_sequences_formula_matches_terms():
    item = generate_item(12, "quadratic_fusion", "with_sequences", "none")
    p = item.parameters
    a_c, b_c, c_c = Rational(p["seq_a"]), Rational(p["seq_b"]), Rational(p["seq_c"])
    expected = [a_c * n * n + b_c * n + c_c for n in (1, 2, 3, 4)]
    assert [Rational(v) for v in p["terms"]] == expected
    for sol in p["solutions"]:
        s = Rational(sol)
        assert a_c * s * s + b_c * s + c_c == Rational(p["target_value"])


def test_finance_breakevens_are_profit_roots():
    item = generate_item(13, "quadratic_fusion", "with_finance", "none")
    p = item.parameters
    a_p, h_q, k_max = Rational(p["profit_a"]), Rational(p["profit_h"]), Rational(p["profit_k"])
    for root_s in p["breakeven_roots"]:
        x = Rational(root_s)
        assert -a_p * (x - h_q) ** 2 + k_max == 0


def test_counting_handshake_equation():
    item = generate_item(14, "quadratic_fusion", "with_counting", "none")
    p = item.parameters
    n0 = int(p["n0"])
    assert int(p["target_pairs"]) == math.comb(n0, 2)
    assert Rational(p["prob_both_subgroup"]) == Rational(
        math.comb(int(p["subgroup_s"]), 2), math.comb(n0, 2))


def test_statistics_variance_solutions_plug_back():
    item = generate_item(15, "quadratic_fusion", "with_statistics", "none")
    p = item.parameters
    fixed = [Rational(v) for v in p["fixed_values"]]
    for sol_s in p["solutions"]:
        dataset = [*fixed[:2], Rational(sol_s), *fixed[2:]]
        mean = sum(dataset) / 5
        variance = sum((v - mean) ** 2 for v in dataset) / 5
        assert variance == Rational(p["variance_given"])


def test_recurrence_fixed_points_plug_back():
    item = generate_item(16, "quadratic_fusion", "with_recurrence", "none")
    p = item.parameters
    r_rate = Rational(p["rec_r"])
    for x_star in (Rational(0), Rational(p["fixed_nonzero"])):
        assert r_rate * x_star * (1 - x_star) == x_star


def test_generic_tampered_root_rejected():
    item = generate_item(17, "quadratic_fusion", "with_exponentials", "none")
    roots = list(item.parameters["roots"])
    roots[0] = str(Rational(roots[0]) + 1)
    with pytest.raises(VerificationError):
        verify_item(replace(item, parameters=dict(item.parameters, roots=roots)))


def test_cli_quadratic_fusion_one_per_topic(tmp_path):
    db = str(tmp_path / "qf.db")
    out = tmp_path / "out-qf"
    n_topics = len(LENSES)
    assert main(["--db", db, "gen", "--seed", "42", "--count", str(n_topics),
                 "--structure", "quadratic_fusion",
                 "--out-dir", str(out)]) == 0
    payload = json.loads((out / "items.json").read_text(encoding="utf-8"))
    assert len(payload) == n_topics
    assert {e["lens_concept"] for e in payload} == set(LENSES)
    assert all(len(e["tags"]["concepts"]) >= 2 for e in payload)
    assert (out / "resolutions.md").exists()


def test_quadratic_fusion_invalid_combo_rejected():
    with pytest.raises(ValueError):
        generate_item(1, "quadratic_fusion", "with_trig", "fractional_slope")
    with pytest.raises(ValueError):
        generate_item(1, "quadratic_fusion", "graph", "none")
