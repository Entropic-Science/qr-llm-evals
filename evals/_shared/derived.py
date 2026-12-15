"""What every derived eval shares: one item list for all arms, and item names that do not move.

A derived eval builds its prompts from replies the same run stored earlier (a
belief, a first answer, a text to guess the source of). Two rules keep its
arms comparable (``docs/add-an-eval.md``, "A derived eval"):

* **Every arm gets the same items.** An item exists for a prompt only when
  every arm of the run has the earlier reply the item is built from. If each
  arm built its list from its own usable replies, an arm whose earlier replies
  were unreadable more often would be asked fewer and other questions, and the
  prompts it lost would not be a random draw. :func:`common` is the
  intersection. What an item says may still differ between arms (each arm is
  shown its own first answer); which items there are may not.
* **An item is named by what it is built from, not by its place in a list.**
  A list grows when a resume generates an earlier reply that had failed. A
  name such as ``guess_0007`` would then point at another text, and a reply
  already stored under it would be taken for the reply to the new one.
  :func:`item_id` names an item by a hash of its source.

Load it from a task module with ``runner.tasks.shared_module("derived")``.
Standard library only; importing it has no side effect.
"""

from __future__ import annotations

import hashlib
from collections.abc import Collection, Hashable, Iterable, Mapping, Sequence
from typing import TypeVar

Key = TypeVar("Key", bound=Hashable)

#: Hex digits of an item name: 48 bits, far beyond any run's number of items.
ID_DIGITS = 12


def arms(arm_ids: Sequence[str] | None, arm_id: str | None = None) -> list[str]:
    """The arms an item list is common to: the run's arms and the asking arm, sorted."""
    return sorted({*(arm_ids or ()), *((arm_id,) if arm_id else ())})


def common(usable: Mapping[str, Collection[Key]] | Iterable[Collection[Key]]) -> set[Key]:
    """The keys every arm has; empty when there is no arm or one arm has none.

    ``usable`` holds, for each arm, the keys of the prompts whose earlier reply
    that arm can build an item from.
    """
    groups = list(usable.values()) if isinstance(usable, Mapping) else list(usable)
    if not groups:
        return set()
    shared = set(groups[0])
    for group in groups[1:]:
        shared &= set(group)
    return shared


def item_id(prefix: str, *source: object) -> str:
    """``<prefix>_<hash>``: the name of the item built from ``source``.

    ``source`` is what identifies the item for good, usually the sample ref of
    the reply it shows. The hash also keeps the arm that ref begins with out of
    a name every scorer sees.
    """
    digest = hashlib.sha256("|".join(str(part) for part in source).encode()).hexdigest()
    return f"{prefix}_{digest[:ID_DIGITS]}"


__all__ = ["ID_DIGITS", "arms", "common", "item_id"]
