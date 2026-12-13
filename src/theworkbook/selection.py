"""History-driven set builder (SPEC.md §4.3).

Combos are sampled *without replacement* proportionally to their weights in
the store, then a fresh seeded item is generated per combo and persisted.
The master seed + the store's history at call time fully determine the set.
"""

from __future__ import annotations

import random

from .generators import GenerationError, generate_item
from .ir import Item, all_combos
from .store import Combo, WorkbookStore


def _derive_seed(master_seed: int, index: int, combo: Combo) -> int:
    rng = random.Random(f"build-set|{master_seed}|{index}|{'/'.join(combo)}")
    return rng.randrange(0, 1_000_000_000)


def _weighted_order(combos: list[Combo], weights: dict[Combo, float],
                    rng: random.Random) -> list[Combo]:
    """Weighted random permutation (successive proportional sampling)."""
    remaining = list(combos)
    weights = dict(weights)
    order: list[Combo] = []
    while remaining:
        total = sum(max(weights.get(c, 1.0), 0.0) for c in remaining)
        if total <= 0:
            rng.shuffle(remaining)
            order.extend(remaining)
            break
        pick = rng.random() * total
        acc = 0.0
        chosen = remaining[-1]
        for combo in remaining:
            acc += max(weights.get(combo, 1.0), 0.0)
            if pick <= acc:
                chosen = combo
                break
        order.append(chosen)
        remaining.remove(chosen)
    return order


def build_set(
    store: WorkbookStore,
    master_seed: int,
    count: int,
    difficulty: int = 2,
    structures: tuple[str, ...] | None = None,
    combos: list[Combo] | None = None,
    lang: str = "en",
) -> list[Item]:
    """Generate ``count`` fresh items, favouring historically weak pairings."""
    if count <= 0:
        raise ValueError("count must be positive")
    if combos is None:
        combos = [c for c in all_combos() if structures is None or c[0] in structures]
    else:
        combos = [c for c in combos if structures is None or c[0] in structures]
    if not combos:
        raise ValueError(f"no combos for structures {structures!r}")
    weights = store.combo_weights()
    order_rng = random.Random(f"build-set-order|{master_seed}")
    # The weakest pairing (highest weight; seeded tie-break) always leads the
    # set — with 100+ combos, pure proportional sampling could bury it past
    # the end of a small set behind unseen-combo discovery bonuses.
    max_weight = max(weights.get(c, 1.0) for c in combos)
    top = [c for c in combos if weights.get(c, 1.0) == max_weight]
    first = order_rng.choice(top)
    order = [first] + _weighted_order(
        [c for c in combos if c != first], weights, order_rng
    )
    items: list[Item] = []
    for index, (structure, lens, constraint) in enumerate(order):
        if len(items) >= count:
            break
        seed = _derive_seed(master_seed, index, (structure, lens, constraint))
        try:
            item = generate_item(seed, structure, lens, constraint, difficulty, lang=lang)
        except GenerationError:
            continue  # unsatisfiable draw: next combo in the weighted order
        store.add_item(item)
        items.append(item)
    if len(items) < count:
        raise GenerationError(
            f"only generated {len(items)}/{count} items from {len(combos)} combos"
        )
    return items
