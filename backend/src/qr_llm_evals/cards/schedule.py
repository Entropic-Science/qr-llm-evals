"""The interleaved schedule of matched sets (spec 9.4, R59-R64).

A matched set is one prompt, one repetition and one told condition of an
eval, on every arm that has it: ``set_id = prompt_id/epoch[/told]``. The
runner generates an eval set by set, and starts the arms of a set together,
so the arms share the engine's batch, the entropy server's load and the
moment in time.

The order is fixed by two registered hashes and nothing else::

    schedule_key = sha256("qr-evals-schedule/1:" + config_hash + ":" + plan_hash)
    set order    = ascending sha256(schedule_key + ":" + card_id + ":" + set_id)
    arm order    = ascending sha256(schedule_key + ":" + card_id + ":" + set_id + ":" + arm_id)

Every hash is the lower-case hexadecimal SHA-256 of the UTF-8 bytes of the
string, and the digests are compared as strings (the same as comparing the
digests as numbers). Two equal digests, which SHA-256 makes practically
impossible, are broken by the id itself. No random number generator is used,
so the order is the same in any language, can be recomputed by anyone who
holds the frozen study and its pre-registration, and a resumed run follows
it. Nothing is added to the study or to its plan.

One thing besides the order is fixed here: the entropy server has
``CARD_STREAMS`` cards, and a reply that draws from a card has one of its own.
So at most that many card-drawing replies are in flight at any moment of a
run. A set with more quantum arms than cards is sent in *waves*
(:func:`waves`): each wave holds as many quantum arms as there are cards and
the same share of the set's other arms, in the set's arm order, and a later
wave starts together when the cards are free. A late start is then as
frequent among the controls as among the quantum arms and cannot stand in for
the source. What a set needs in flight when it starts (:func:`set_demand`),
how many sets run at once (:func:`sets_in_flight`) and why a limit on requests
in flight is too low for a study (:func:`inflight_problem`) follow from the
same constant; the runner, readiness and the time report all ask here.

Layer 0, standard library only.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Collection, Iterable, Sequence

#: The version of the rule a run records in ``Run.schedule_version``.
SCHEDULE_VERSION = 1
#: What the schedule key's hash starts with; the ``1`` is the version.
SCHEDULE_PREFIX = "qr-evals-schedule/1:"
#: The cards of the entropy server. A reply that draws from a card (an arm of
#: source ``qrng``) has a card of its own, so at most this many such replies
#: are in flight at any moment of a run, over every matched set and observer
#: mode. Where a set has more quantum arms than cards, the last of them in the
#: set's arm order start when a card is free. A constant of the harness, like
#: the order rule: no study, plan, eval or environment setting changes it.
CARD_STREAMS = 2

_HEX64 = re.compile(r"^[0-9a-f]{64}$")
#: The line of a frozen pre-registration that states its analysis plan's hash.
_REGISTERED_PLAN_HASH = re.compile(r"^- \*\*plan_hash:\*\* ([0-9a-f]{64})\s*$", re.MULTILINE)


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def schedule_key(config_hash: str, plan_hash: str) -> str:
    """The key every position of a run's schedule is derived from."""
    for name, value in (("config_hash", config_hash), ("plan_hash", plan_hash)):
        if not _HEX64.match(value):
            raise ValueError(f"{name} must be 64 lower-case hexadecimal characters")
    return _sha256(SCHEDULE_PREFIX + config_hash + ":" + plan_hash)


def set_id(prompt_id: str, epoch: int, told: str | None = None) -> str:
    """``prompt_id/epoch[/told]``: a sample reference without its arm and eval."""
    parts = [str(prompt_id), str(int(epoch))]
    if told:
        parts.append(told)
    return "/".join(parts)


def set_rank(key: str, card_id: str, set_id_: str) -> str:
    """The digest a set is ordered by within its eval."""
    return _sha256(key + ":" + card_id + ":" + set_id_)


def arm_rank(key: str, card_id: str, set_id_: str, arm_id: str) -> str:
    """The digest an arm is ordered by within a set."""
    return _sha256(key + ":" + card_id + ":" + set_id_ + ":" + arm_id)


def order_sets(key: str, card_id: str, set_ids: Iterable[str]) -> list[str]:
    """The sets of one eval in schedule order (duplicates dropped)."""
    return sorted(set(set_ids), key=lambda s: (set_rank(key, card_id, s), s))


def order_arms(key: str, card_id: str, set_id_: str, arm_ids: Iterable[str]) -> list[str]:
    """The arms of one set in schedule order (duplicates dropped)."""
    return sorted(set(arm_ids), key=lambda a: (arm_rank(key, card_id, set_id_, a), a))


def registered_plan_hash(prereg_md: str) -> str | None:
    """The plan hash a frozen pre-registration states; ``None`` if it states none."""
    found = _REGISTERED_PLAN_HASH.search(prereg_md)
    return found.group(1) if found else None


def waves(arm_order: Sequence[str], card_arms: Collection[str]) -> list[list[str]]:
    """The waves one matched set is sent in, each in the set's arm order.

    ``arm_order`` is the set's arms as :func:`order_arms` returns them and
    ``card_arms`` the ids among them that draw from a card (source ``qrng``).
    A wave holds at most ``CARD_STREAMS`` card-drawing arms, taken in the set's
    arm order, and the same share of the other arms, also in that order: after
    wave ``i`` the number of other arms sent is ``others * sent_card_arms /
    card_arms``, rounded to the nearest whole arm (a half rounds up). The
    arms of a wave start together; the next wave starts together when the
    replies of the wave before it have freed the cards.

    Three quantum arms and three controls give two waves: two quantum arms and
    two controls, then one of each. Which arms are in the late wave follows
    the set's arm order, so the registered hashes fix it and it differs from
    set to set. A set with no more card-drawing arms than cards is one wave,
    and so is a set without any. Where the other arms are too few to split
    alike (three quantum arms and one control), the split is the nearest one,
    and the time report shows the shares that resulted.
    """
    drawing = [arm for arm in arm_order if arm in card_arms]
    others = [arm for arm in arm_order if arm not in card_arms]
    if len(drawing) <= CARD_STREAMS:
        return [list(arm_order)] if arm_order else []
    place = {arm: index for index, arm in enumerate(arm_order)}
    out: list[list[str]] = []
    sent_others = 0
    for start in range(0, len(drawing), CARD_STREAMS):
        sent_drawing = min(len(drawing), start + CARD_STREAMS)
        # Nearest whole arm, a half rounding up, in whole numbers.
        upto = (2 * len(others) * sent_drawing + len(drawing)) // (2 * len(drawing))
        members = drawing[start:sent_drawing] + others[sent_others:upto]
        sent_others = upto
        out.append(sorted(members, key=place.__getitem__))
    return out


def late_arms(arm_order: Sequence[str], card_arms: Collection[str]) -> frozenset[str]:
    """The arms of a matched set that are not in its first wave (:func:`waves`)."""
    return frozenset(arm for wave in waves(arm_order, card_arms)[1:] for arm in wave)


def set_demand(card_arms: int, other_arms: int) -> int:
    """Requests in flight at the moment a matched set starts.

    Every arm that draws from no card, and as many of the ``card_arms`` as
    there are cards. The arms are those of every observer mode together: the
    modes are scheduled side by side and share the cards and the limit on
    requests in flight.
    """
    return max(0, other_arms) + min(max(0, card_arms), CARD_STREAMS)


def sets_in_flight(card_arms: int, other_arms: int, max_inflight: int) -> int:
    """How many matched sets of an observer mode are in flight at once.

    As many as the limit on requests in flight carries, and no more than the
    cards serve: a set is not started while its card-drawing arms would all
    wait for a card. One quantum arm gives ``CARD_STREAMS`` sets, each on its
    own card; two or more give one set. At least one set is always in flight.
    """
    by_limit = max_inflight // max(1, set_demand(card_arms, other_arms))
    by_cards = CARD_STREAMS // min(card_arms, CARD_STREAMS) if card_arms > 0 else by_limit
    return max(1, min(by_limit, by_cards))


def inflight_problem(card_arms: int, other_arms: int, max_inflight: int) -> str | None:
    """Why the arms of a matched set cannot start together under ``max_inflight``; else ``None``.

    The runner refuses to start a scheduled run for this reason and readiness
    reports it with the same words.
    """
    demand = set_demand(card_arms, other_arms)
    if max_inflight >= demand:
        return None
    arms = card_arms + other_arms
    waiting = (
        f" (its {other_arms} arms that draw from no card and {CARD_STREAMS} of its "
        f"{card_arms} quantum arms, one for each card)"
        if card_arms > CARD_STREAMS
        else ""
    )
    return (
        f"the limit on requests in flight (QR_EVALS_MAX_INFLIGHT) is {max_inflight}, and a "
        f"matched set of this study's {arms} arms needs {demand} in flight when it starts"
        f"{waiting}: the arms of a set could not start together, as the schedule says they "
        f"do. Set QR_EVALS_MAX_INFLIGHT to {demand} or more, within what the engine carries"
    )


__all__ = [
    "CARD_STREAMS",
    "SCHEDULE_PREFIX",
    "SCHEDULE_VERSION",
    "arm_rank",
    "inflight_problem",
    "late_arms",
    "order_arms",
    "order_sets",
    "registered_plan_hash",
    "schedule_key",
    "set_demand",
    "set_id",
    "set_rank",
    "sets_in_flight",
    "waves",
]
