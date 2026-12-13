"""Generator property tests: every role assignment works, replay is exact,
invalid fusions are rejected loudly instead of degrading into drills."""

import json
from dataclasses import replace

import pytest
from sympy import Matrix, Rational

from theworkbook.generators import generate_item
from theworkbook.ir import Item, all_combos
from theworkbook.oracle import verify_item


@pytest.mark.parametrize("index,combo", list(enumerate(all_combos())))
def test_every_combo_generates_a_verified_item(index, combo):
    structure, lens, constraint = combo
    item = generate_item(1000 + index, structure, lens, constraint, difficulty=2)
    checks = verify_item(item)
    assert checks == list(item.checks)
    assert f"constraint_{constraint}_satisfied" in checks
    assert item.hints and item.solution_steps and item.answer
    assert item.id.startswith(f"{structure}/{lens}/{constraint}/")


def test_replay_is_byte_exact():
    for args in [
        (42, "markov_2state", "eigen", "stochastic"),
        (43, "markov_2state", "recurrence", "invertible"),
        (44, "recurrence_2d", "geometric", "convergent"),
        (45, "recurrence_2d", "closed_form", "non_negative"),
    ]:
        first = generate_item(*args, difficulty=2)
        second = generate_item(*args, difficulty=2)
        assert first.to_dict() == second.to_dict()
        assert first.to_json() == second.to_json()


def test_ir_round_trips_through_json():
    item = generate_item(7, "recurrence_2d", "eigen", "none", difficulty=3)
    restored = Item.from_dict(json.loads(item.to_json()))
    assert restored == item


def test_parameters_are_exact_rationals_or_ints():
    for structure, lens in [("markov_2state", "closed_form"),
                            ("recurrence_2d", "closed_form")]:
        item = generate_item(11, structure, lens, "none", difficulty=2)
        json.dumps(item.parameters)  # must be JSON-serialisable
        for value in item.parameters.values():
            if isinstance(value, list):
                flat = [x for row in value for x in (row if isinstance(row, list) else [row])]
                assert all(isinstance(x, (str, int)) and not isinstance(x, float) for x in flat)
            else:
                assert isinstance(value, (str, int))


def test_markov_invariants_hold_independently():
    item = generate_item(21, "markov_2state", "linear_system", "stochastic")
    p = Matrix([[Rational(v) for v in row] for row in item.parameters["P"]])
    a, b = Rational(item.parameters["a"]), Rational(item.parameters["b"])
    pi = Matrix([[b / (a + b), a / (a + b)]])
    assert p == Matrix([[1 - a, a], [b, 1 - b]])
    assert pi * p == pi and sum(pi) == 1


def test_recurrence_closed_form_matches_matrix_power_independently():
    item = generate_item(22, "recurrence_2d", "closed_form", "none")
    a_mat = Matrix([[Rational(v) for v in row] for row in item.parameters["A"]])
    x0 = Matrix([Rational(v) for v in item.parameters["x0"]])
    lam1, lam2 = (Rational(v) for v in item.parameters["eigenvalues"])
    v1, v2 = (Matrix([Rational(x) for x in v]) for v in item.parameters["eigenvectors"])
    c1, c2 = item.parameters["coeffs"]
    n = item.parameters["n_steps"]
    assert a_mat * v1 == lam1 * v1 and a_mat * v2 == lam2 * v2
    assert (a_mat ** n) * x0 == c1 * lam1 ** n * v1 + c2 * lam2 ** n * v2


def test_omitted_lens_varies_across_seeds():
    lenses = {
        generate_item(seed, "markov_2state", None, "stochastic").lens_concept
        for seed in range(24)
    }
    assert len(lenses) >= 3  # role-swap, not one canned reflex


@pytest.mark.parametrize("structure,lens,constraint", [
    ("markov_2state", "geometric", "stochastic"),   # geometric lens is recurrence-only
    ("recurrence_2d", "recurrence", "none"),        # hitting-time lens is Markov-only
    ("recurrence_2d", "eigen", "stochastic"),       # stochastic constraint is Markov-only
    ("markov_2state", "eigen", "bogus_constraint"),
    ("nope", "eigen", "none"),
])
def test_invalid_fusions_are_rejected(structure, lens, constraint):
    with pytest.raises(ValueError):
        generate_item(1, structure, lens, constraint)


def test_invalid_difficulty_rejected():
    with pytest.raises(ValueError):
        generate_item(1, "markov_2state", "eigen", "none", difficulty=4)


def test_closed_form_excludes_zero_eigenvalues():
    # 0**n at n=0 would make "valid for all n >= 0" formulas ambiguous (QA find)
    for seed in range(30):
        m = generate_item(seed, "markov_2state", "closed_form", "none")
        assert Rational(m.parameters["a"]) + Rational(m.parameters["b"]) != 1
        r = generate_item(seed, "recurrence_2d", "closed_form", "none")
        assert all(Rational(v) != 0 for v in r.parameters["eigenvalues"])


def test_negative_coefficients_render_without_plus_minus():
    found = False
    for seed in range(40):
        item = generate_item(seed, "recurrence_2d", "closed_form", "none")
        if item.parameters["coeffs"][1] < 0:
            found = True
            assert "+ -" not in item.answer
            assert all("+ -" not in s for s in item.solution_steps)
            break
    assert found


def test_item_post_init_rejects_invalid_role_assignment():
    item = generate_item(3, "markov_2state", "eigen", "none")
    with pytest.raises(ValueError):
        replace(item, lens_concept="geometric")
