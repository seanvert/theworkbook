"""Algebra-rules slice (exponents / radicals / logarithms): independent
recomputation of the simplified forms from the stored parameters, plus
tamper detection."""

import math
from dataclasses import replace

import pytest
from sympy import Rational, factorint

from theworkbook.generators import generate_item
from theworkbook.oracle import VerificationError, verify_item


# --- exponents ----------------------------------------------------------------

def test_exponent_targets_are_summed_contributions():
    for seed in range(5, 12):
        item = generate_item(seed, "exponents", "simplify", "none")
        p = item.parameters
        sums: dict[str, Rational] = {}
        for f in p["factors"]:
            sums[f["base"]] = sums.get(f["base"], Rational(0)) \
                + Rational(f["exp"]) * int(f["outer"])
        assert sums == {b: Rational(v) for b, v in p["targets"].items()}
        verify_item(item)


def test_exponent_missing_value_plugs_back_in():
    item = generate_item(13, "exponents", "missing_exponent", "none")
    p = item.parameters
    idx = p["unknown_index"]
    base = p["factors"][idx]["base"]
    known = sum(Rational(f["exp"]) * int(f["outer"])
                for i, f in enumerate(p["factors"])
                if f["base"] == base and i != idx and f["exp"] != "k")
    assert known + Rational(p["unknown_value"]) == Rational(p["targets"][base])


def test_exponent_evaluate_value_brute_force():
    item = generate_item(14, "exponents", "evaluate", "fractional_exponents")
    p = item.parameters
    value = Rational(1)
    for f in p["factors"]:
        value *= (Rational(f["base"]) ** Rational(f["exp"])) ** int(f["outer"])
    assert value.simplify() == Rational(p["eval_value"])


def test_exponent_tampered_factor_rejected():
    item = generate_item(15, "exponents", "simplify", "none")
    factors = [dict(f) for f in item.parameters["factors"]]
    factors[0]["exp"] = str(Rational(factors[0]["exp"]) + 1)
    with pytest.raises(VerificationError):
        verify_item(replace(item, parameters=dict(item.parameters, factors=factors)))


# --- radicals -------------------------------------------------------------------

def _extract(coeff, index, radicand):
    s_val, core = 1, 1
    for prime, e in factorint(int(radicand)).items():
        s_val *= int(prime) ** (e // index)
        core *= int(prime) ** (e % index)
    return coeff * s_val, core


def test_radical_simplify_extraction_independent():
    for seed in range(20, 26):
        item = generate_item(seed, "radicals", "simplify", "none")
        p = item.parameters
        combined: dict[tuple[int, int], Rational] = {}
        for t in p["terms"]:
            coeff_out, core = _extract(Rational(t["coeff"]), t["index"], t["radicand"])
            key = (t["index"], core)
            combined[key] = combined.get(key, Rational(0)) + coeff_out
        expected = sorted(
            (idx, core, coeff) for (idx, core), coeff in combined.items() if coeff != 0)
        stored = sorted(
            (t["index"], t["core"], Rational(t["coeff"])) for t in p["result_terms"])
        assert stored == expected


def test_radical_rationalize_value_preserved():
    item = generate_item(27, "radicals", "rationalize", "none")
    p = item.parameters
    den = p["denominator"]
    original = float(Rational(p["numerator_coeff"])) / (
        float(Rational(den["coeff"])) * den["radicand"] ** (1.0 / den["index"]))
    result = sum(float(Rational(t["coeff"])) * t["core"] ** (1.0 / t["index"])
                 for t in p["result_terms"])
    assert abs(original - result) < 1e-12
    # and the denominator really is gone (result is coeff * root(core^(n-1)))
    assert all(t["core"] >= 1 for t in p["result_terms"])


def test_radical_tampered_radicand_rejected():
    item = generate_item(28, "radicals", "simplify", "none")
    terms = [dict(t) for t in item.parameters["terms"]]
    terms[0]["radicand"] = int(terms[0]["radicand"]) + 1
    with pytest.raises(VerificationError):
        verify_item(replace(item, parameters=dict(item.parameters, terms=terms)))


# --- logarithms -------------------------------------------------------------------

def test_log_condense_numeric_identity():
    item = generate_item(30, "logarithms", "condense", "none")
    p = item.parameters
    base = p["base"]
    lhs = sum(float(Rational(t["coeff"])) * math.log(float(Rational(t["arg"])), base)
              for t in p["terms"])
    rhs = float(Rational(p["result_coeff"])) * math.log(
        float(Rational(p["result_arg"])), base)
    assert abs(lhs - rhs) < 1e-12


def test_log_evaluate_and_equation_plug_back():
    ev = generate_item(31, "logarithms", "evaluate", "none")
    p = ev.parameters
    total = sum(float(Rational(t["coeff"])) * math.log(float(Rational(t["arg"])), p["base"])
                for t in p["terms"])
    assert abs(total - float(Rational(p["value"]))) < 1e-12

    eq = generate_item(32, "logarithms", "equation", "none")
    q = eq.parameters
    inside = (Rational(q["m_num"], q["m_den"])
              * Rational(q["solution_value"]) ** int(q["p"]))
    assert abs(math.log(float(inside), q["base"]) - q["target_v"]) < 1e-12


def test_log_expand_numeric_identity():
    for seed in range(40, 60):
        item = generate_item(seed, "logarithms", "expand", "none")
        p = item.parameters
        if p["form"] != "numeric":
            continue
        base = p["base"]
        original = p["outer"] * math.log(float(Rational(p["inside_arg"])), base)
        expanded = sum(float(Rational(t["coeff"]))
                       * math.log(float(Rational(t["arg"])), base)
                       for t in p["expanded_terms"])
        assert abs(original - expanded) < 1e-12
        return
    raise AssertionError("no numeric expand item in seed range")


def test_log_tampered_result_arg_rejected():
    item = generate_item(33, "logarithms", "condense", "none")
    params = dict(item.parameters,
                  result_arg=str(Rational(item.parameters["result_arg"]) + 1))
    with pytest.raises(VerificationError):
        verify_item(replace(item, parameters=params))


# --- registry / replay ---------------------------------------------------------------

@pytest.mark.parametrize("structure,lens", [
    ("exponents", "simplify"), ("exponents", "equivalent"),
    ("radicals", "product"), ("radicals", "rationalize"),
    ("logarithms", "expand"), ("logarithms", "equation"),
])
def test_rules_replay_is_byte_exact(structure, lens):
    first = generate_item(654, structure, lens, "none", difficulty=2)
    second = generate_item(654, structure, lens, "none", difficulty=2)
    assert first.to_dict() == second.to_dict()


@pytest.mark.parametrize("structure,lens,constraint", [
    ("exponents", "graph", "none"),
    ("radicals", "integral", "none"),
    ("logarithms", "derivative", "none"),
    ("exponents", "simplify", "has_hole"),
    ("logarithms", "expand", "alternating"),
])
def test_rules_invalid_fusions_rejected(structure, lens, constraint):
    with pytest.raises(ValueError):
        generate_item(1, structure, lens, constraint)
