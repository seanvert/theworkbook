"""Oracle tamper-resistance, SQLite history, and weighted selection."""

from dataclasses import replace

import pytest
from sympy import Rational

from theworkbook.generators import generate_item
from theworkbook.oracle import VerificationError, verify_item
from theworkbook.selection import build_set
from theworkbook.store import WorkbookStore


def _tampered(item, **param_changes):
    params = dict(item.parameters)
    params.update(param_changes)
    return replace(item, parameters=params)


def test_oracle_rejects_tampered_markov_matrix():
    item = generate_item(5, "markov_2state", "linear_system", "none")
    bad = _tampered(item, b="1/7")  # P no longer matches a, b
    with pytest.raises(VerificationError):
        verify_item(bad)


def test_oracle_rejects_tampered_recurrence_matrix():
    item = generate_item(6, "recurrence_2d", "eigen", "none")
    rows = [list(r) for r in item.parameters["A"]]
    rows[0][0] = str(Rational(rows[0][0]) + 1)
    bad = _tampered(item, A=rows)
    with pytest.raises(VerificationError):
        verify_item(bad)


def test_oracle_rejects_violated_constraint_markov():
    # find an item whose a + b == 1 (det P == 0), then claim "invertible"
    candidate = None
    for seed in range(60):
        probe = generate_item(seed, "markov_2state", "eigen", "none")
        if Rational(probe.parameters["a"]) + Rational(probe.parameters["b"]) == 1:
            candidate = probe
            break
    assert candidate is not None
    with pytest.raises(VerificationError, match="invertible"):
        verify_item(replace(candidate, constraint_concept="invertible"))


def test_oracle_rejects_violated_constraint_recurrence():
    candidate = None
    for seed in range(60):
        probe = generate_item(seed, "recurrence_2d", "eigen", "none")
        if any(abs(Rational(v)) >= 1 for v in probe.parameters["eigenvalues"]):
            candidate = probe
            break
    assert candidate is not None
    with pytest.raises(VerificationError, match="convergent"):
        verify_item(replace(candidate, constraint_concept="convergent"))


@pytest.fixture()
def store(tmp_path):
    with WorkbookStore(tmp_path / "test.db") as s:
        yield s


def test_store_round_trip_and_duplicate_guard(store):
    item = generate_item(31, "markov_2state", "eigen", "stochastic")
    assert store.add_item(item) is True
    assert store.add_item(item) is False  # same id: ignored, not duplicated
    assert store.item_count() == 1
    assert store.get_item(item.id) == item
    assert store.get_item("missing/id") is None


def test_record_attempt_validation(store):
    item = generate_item(32, "recurrence_2d", "geometric", "none")
    store.add_item(item)
    with pytest.raises(ValueError):
        store.record_attempt(item.id, "solved", error_type="execution")
    with pytest.raises(ValueError):
        store.record_attempt(item.id, "maybe")
    with pytest.raises(ValueError):
        store.record_attempt(item.id, "wrong", error_type="bogus")
    with pytest.raises(KeyError):
        store.record_attempt("recurrence_2d/eigen/none/999999", "wrong")
    attempt_id = store.record_attempt(item.id, "wrong", "cue_selection", seconds=42)
    assert attempt_id >= 1
    assert store.attempts_for(item.id)[0]["error_type"] == "cue_selection"


def test_weights_shift_toward_weak_pairings(store):
    weak = generate_item(41, "markov_2state", "eigen", "stochastic")
    strong = generate_item(42, "recurrence_2d", "geometric", "none")
    store.add_item(weak)
    store.add_item(strong)
    weights = store.combo_weights()
    weak_combo = (weak.structure_concept, weak.lens_concept, weak.constraint_concept)
    strong_combo = (strong.structure_concept, strong.lens_concept, strong.constraint_concept)
    assert weights[weak_combo] == 1.5  # unseen bonus before any attempt

    store.record_attempt(weak.id, "wrong", "cue_selection")
    store.record_attempt(weak.id, "wrong", "cue_selection")
    store.record_attempt(strong.id, "solved")
    store.record_attempt(strong.id, "solved")

    weights = store.combo_weights()
    # 1 + 2*(1.0 wrong + 0.5 cue bonus) = 4.0 ; 1 - 2*0.15 = 0.7
    assert weights[weak_combo] == pytest.approx(4.0)
    assert weights[strong_combo] == pytest.approx(0.7)
    assert weights[weak_combo] > weights[strong_combo]


def test_build_set_is_seeded_distinct_and_persisted(tmp_path):
    with WorkbookStore(tmp_path / "a.db") as store_a, \
            WorkbookStore(tmp_path / "b.db") as store_b:
        items_a = build_set(store_a, master_seed=99, count=5, difficulty=2)
        items_b = build_set(store_b, master_seed=99, count=5, difficulty=2)
        assert [i.id for i in items_a] == [i.id for i in items_b]  # replayable
        combos = {(i.structure_concept, i.lens_concept, i.constraint_concept) for i in items_a}
        assert len(combos) == 5  # sampled without replacement
        assert store_a.item_count() == 5
        for item in items_a:
            verify_item(item)


def test_build_set_prefers_weak_pairings(tmp_path):
    with WorkbookStore(tmp_path / "c.db") as store:
        weak = generate_item(51, "markov_2state", "eigen", "stochastic")
        store.add_item(weak)
        for _ in range(6):
            store.record_attempt(weak.id, "wrong", "cue_selection")
        items = build_set(store, master_seed=1234, count=10, difficulty=1)
        combos = [(i.structure_concept, i.lens_concept, i.constraint_concept) for i in items]
        assert combos[0] == ("markov_2state", "eigen", "stochastic") or \
            ("markov_2state", "eigen", "stochastic") in combos[:3]
