"""Every eval of the registry has exactly one category, from the fixed set."""

from __future__ import annotations

from qr_llm_evals.cards import load_cards
from qr_llm_evals.cards.eval_groups import GROUP_OF, GROUPS


def test_every_registry_card_has_exactly_one_known_category() -> None:
    # A dict holds one value per key, so "exactly one" is: the keys are the registry's ids.
    assert sorted(GROUP_OF) == sorted(load_cards())
    assert set(GROUP_OF.values()) <= set(GROUPS)


def test_every_category_holds_an_eval() -> None:
    assert set(GROUP_OF.values()) == set(GROUPS)
