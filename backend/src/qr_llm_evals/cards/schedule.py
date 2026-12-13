"""The interleaved schedule of matched sets (spec 9.4, R59-R64).

A matched set is one prompt, one repetition and one told condition of an
eval, on every arm that has it: ``set_id = prompt_id/epoch[/told]``. The
runner generates an eval set by set, in an order this module fixes, and sends
the arms of a set under one of two rules (``Run.schedule_version``).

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
run, under either rule.

**The pair rule** (``PAIR_RULE``, version 2: every run of a study with a
``conditioning`` block that starts now, :func:`version_for`). A set is cut
into *parts* (:func:`parts`): each part is one quantum arm and the same share
of the set's other arms, in the set's arm order, which is one control where a
set has as many controls as quantum arms. The parts of an eval form one line,
set after set, and the next part is sent as soon as a card is free for its
quantum arm and the limit on requests in flight has room for all its replies,
whether or not the parts sent before it have ended. The arms of a part start
together. So the cards do not wait for the longest reply of a set, a control
starts with a quantum arm at every start, and a late start is as frequent
among the controls as among the quantum arms.

**Sets and waves** (``SET_RULE``, version 1: a run that started under it, and
every run of a study without a ``conditioning`` block). A set is sent whole
and the next set starts when every reply of it has ended. A set with more
quantum arms than cards is sent in *waves* (:func:`waves`): each wave holds
as many quantum arms as there are cards and the same share of the set's
other arms, and a later wave starts together when the cards are free.

What a run needs of the limit on requests in flight (:func:`start_demand`,
:func:`inflight_problem`, :func:`inflight_advice`), how many sets of version 1
run at once (:func:`sets_in_flight`) and how many streams a study keeps in
flight (:func:`streams_in_flight`) follow from the same constant; the runner,
readiness, the time report and the cost planner all ask here.

Layer 0, standard library only.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Collection, Iterable, Sequence

#: ``Run.schedule_version`` of a run that is sent set by set, a set in waves.
SET_RULE = 1
#: ``Run.schedule_version`` of a run that is sent part by part (the pair rule).
PAIR_RULE = 2
#: The newest rule: what a study with a ``conditioning`` block starts under.
SCHEDULE_VERSION = PAIR_RULE
#: What the schedule key's hash starts with. The ``1`` is the version of the
#: order rule (the three hashes above), which has not changed: the rules of
#: ``Run.schedule_version`` differ in when a reply is sent, not in the order.
SCHEDULE_PREFIX = "qr-evals-schedule/1:"
#: The cards of the entropy server. A reply that draws from a card (an arm of
#: source ``qrng``) has a card of its own, so at most this many such replies
#: are in flight at any moment of a run, over every matched set and observer
#: mode. A quantum arm that finds no card free starts when one is. A constant
#: of the harness, like the order rule: no study, plan, eval or environment
#: setting changes it.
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
    parts_ = [str(prompt_id), str(int(epoch))]
    if told:
        parts_.append(told)
    return "/".join(parts_)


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


def version_for(registers_entropy: bool) -> int:
    """The rule a run starts under: ``Run.schedule_version`` of its first start.

    A study with a ``conditioning`` block (``registers_entropy``) starts under
    the pair rule. Any other study starts under sets and waves, as it always
    did, so its dispatch and what its pre-registration says stay as they are.
    A run keeps the rule it started under when it is resumed.
    """
    return PAIR_RULE if registers_entropy else SET_RULE


def _cut(arm_order: Sequence[str], card_arms: Collection[str], per_group: int) -> list[list[str]]:
    """``arm_order`` in groups of at most ``per_group`` card-drawing arms, each in that order.

    The card-drawing arms are taken in the set's arm order, and so are the
    others: after a group the number of other arms sent is ``others *
    sent_card_arms / card_arms``, rounded to the nearest whole arm (a half
    rounds up). A set without a card-drawing arm is one group.
    """
    drawing = [arm for arm in arm_order if arm in card_arms]
    others = [arm for arm in arm_order if arm not in card_arms]
    if not drawing:
        return [list(arm_order)] if arm_order else []
    place = {arm: index for index, arm in enumerate(arm_order)}
    out: list[list[str]] = []
    sent_others = 0
    for start in range(0, len(drawing), per_group):
        sent_drawing = min(len(drawing), start + per_group)
        # Nearest whole arm, a half rounding up, in whole numbers.
        upto = (2 * len(others) * sent_drawing + len(drawing)) // (2 * len(drawing))
        members = drawing[start:sent_drawing] + others[sent_others:upto]
        sent_others = upto
        out.append(sorted(members, key=place.__getitem__))
    return out


def parts(arm_order: Sequence[str], card_arms: Collection[str]) -> list[list[str]]:
    """The parts one matched set is sent in under the pair rule, each in the set's arm order.

    ``arm_order`` is the set's arms as :func:`order_arms` returns them and
    ``card_arms`` the ids among them that draw from a card (source ``qrng``).
    A part holds one card-drawing arm and the same share of the other arms,
    both taken in the set's arm order: after part ``i`` the number of other
    arms sent is ``others * i / card_arms``, rounded to the nearest whole arm
    (a half rounds up). The arms of a part start together, and a part is sent
    as soon as a card and the limit on requests in flight allow, whatever
    became of the parts before it.

    Three quantum arms and three controls give three parts of one quantum arm
    and one control. Which control starts with which quantum arm, and which
    part is first, follows the set's arm order, so the registered hashes fix
    it and it differs from set to set. One quantum arm takes every other arm
    with it, and so a set of one and one is one part. Where the other arms
    are fewer than the quantum arms (three and one), some quantum arms start
    alone: the one control starts with the middle quantum arm. A set without
    a card-drawing arm is one part.

    Give it every arm that has the set, also the ones whose reply is already
    stored: a resumed run cuts a set as its first sitting did and then leaves
    out what is done.
    """
    return _cut(arm_order, card_arms, 1)


def waves(arm_order: Sequence[str], card_arms: Collection[str]) -> list[list[str]]:
    """The waves one matched set is sent in under sets and waves, each in the set's arm order.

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
    return _cut(arm_order, card_arms, CARD_STREAMS)


def split(
    arm_order: Sequence[str], card_arms: Collection[str], version: int = SET_RULE
) -> list[list[str]]:
    """The groups whose arms start together under ``version``: :func:`waves` or :func:`parts`."""
    if version == SET_RULE:
        return waves(arm_order, card_arms)
    if version == PAIR_RULE:
        return parts(arm_order, card_arms)
    raise ValueError(f"unknown schedule version {version!r}")


def late_arms(
    arm_order: Sequence[str], card_arms: Collection[str], version: int = SET_RULE
) -> frozenset[str]:
    """The arms of a matched set that do not start with its first reply.

    Those outside the first wave under sets and waves, and those outside the
    first part under the pair rule (:func:`split`).
    """
    return frozenset(arm for group in split(arm_order, card_arms, version)[1:] for arm in group)


def part_demand(card_arms: int, other_arms: int) -> int:
    """Requests in flight the largest part of a matched set needs (:func:`parts`)."""
    card_arms, other_arms = max(0, card_arms), max(0, other_arms)
    if card_arms == 0:
        return other_arms
    largest = sent = 0
    for index in range(1, card_arms + 1):
        upto = (2 * other_arms * index + card_arms) // (2 * card_arms)
        largest = max(largest, upto - sent)
        sent = upto
    return 1 + largest


def set_demand(card_arms: int, other_arms: int) -> int:
    """Requests in flight at the moment a matched set starts under sets and waves.

    Every arm that draws from no card, and as many of the ``card_arms`` as
    there are cards. The arms are those of every observer mode together: the
    modes are scheduled side by side and share the cards and the limit on
    requests in flight.
    """
    return max(0, other_arms) + min(max(0, card_arms), CARD_STREAMS)


def sets_in_flight(card_arms: int, other_arms: int, max_inflight: int) -> int:
    """How many matched sets of an observer mode are in flight at once under sets and waves.

    As many as the limit on requests in flight carries, and no more than the
    cards serve: a set is not started while its card-drawing arms would all
    wait for a card. One quantum arm gives ``CARD_STREAMS`` sets, each on its
    own card; two or more give one set. At least one set is always in flight.
    """
    by_limit = max_inflight // max(1, set_demand(card_arms, other_arms))
    by_cards = CARD_STREAMS // min(card_arms, CARD_STREAMS) if card_arms > 0 else by_limit
    return max(1, min(by_limit, by_cards))


def start_demand(card_arms: int, other_arms: int, version: int = SET_RULE) -> int:
    """Requests in flight that must be free for the arms that start together to go out.

    The first wave of a set under sets and waves (:func:`set_demand`), the
    largest part under the pair rule (:func:`part_demand`).
    """
    if version == PAIR_RULE:
        return part_demand(card_arms, other_arms)
    return set_demand(card_arms, other_arms)


def inflight_problem(
    card_arms: int, other_arms: int, max_inflight: int, version: int = SET_RULE
) -> str | None:
    """Why the arms that start together cannot do so under ``max_inflight``; else ``None``.

    The runner refuses to start a scheduled run for this reason and readiness
    reports it with the same words.
    """
    demand = start_demand(card_arms, other_arms, version)
    if max_inflight >= demand:
        return None
    arms = card_arms + other_arms
    if version == PAIR_RULE:
        return (
            f"the limit on requests in flight (QR_EVALS_MAX_INFLIGHT) is {max_inflight}, and "
            f"the largest part of a matched set of this study's {arms} arms needs {demand} in "
            "flight (a quantum arm and the arms that start with it): the arms of a part could "
            "not start together, as the schedule says they do. Set QR_EVALS_MAX_INFLIGHT to "
            f"{CARD_STREAMS * demand} or more, within what the engine carries"
        )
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


def inflight_advice(card_arms: int, other_arms: int, max_inflight: int) -> str | None:
    """Why a run under the pair rule is slower than it could be under ``max_inflight``; else ``None``.

    Such a run is valid: every part goes out together. But a limit that
    carries fewer parts than there are cards leaves a card idle. Readiness
    reports the sentence as a warning; nothing is refused for it.
    """
    demand = part_demand(card_arms, other_arms)
    if card_arms <= 0 or max_inflight < demand or max_inflight >= CARD_STREAMS * demand:
        return None
    carried = max_inflight // demand
    return (
        f"the limit on requests in flight (QR_EVALS_MAX_INFLIGHT) is {max_inflight}, which "
        f"carries {carried} of a study's parts at a time (a part of a matched set of this "
        f"study needs {demand} in flight), so {CARD_STREAMS - carried} of the entropy "
        f"server's {CARD_STREAMS} cards stands idle: the run is valid and slower than it "
        f"could be. Set QR_EVALS_MAX_INFLIGHT to {CARD_STREAMS * demand} or more to keep "
        "every card busy, and above that to let a control that outlasts its quantum arm run "
        "on without holding the next part back, within what the engine carries"
    )


def streams_in_flight(
    card_arms: int, other_arms: int, max_inflight: int, version: int = SET_RULE
) -> float:
    """Requests a study keeps in flight on average while it generates: for planning a run's time.

    Under the pair rule the cards are kept busy: as many parts are in flight
    as there are cards, where the limit carries them, and a part is a quantum
    arm and its share of the other arms. Under sets and waves a set with more
    quantum arms than cards is one set at a time and a wave lasts about one
    reply, so the average is the arms of a set over its waves; any other
    study keeps :func:`sets_in_flight` whole sets in flight. Arms without a
    quantum arm among them keep as many whole sets in flight as the limit
    carries, under either rule. An estimate for replies of even length; the
    caller asks :func:`inflight_problem` first.
    """
    card_arms, other_arms = max(0, card_arms), max(0, other_arms)
    arms = card_arms + other_arms
    if arms == 0:
        return 0.0
    if version == PAIR_RULE and card_arms > 0:
        carried = max_inflight // part_demand(card_arms, other_arms)
        return max(1, min(CARD_STREAMS, carried)) * arms / card_arms
    if version != PAIR_RULE and card_arms > CARD_STREAMS:
        return arms / -(-card_arms // CARD_STREAMS)
    return float(sets_in_flight(card_arms, other_arms, max_inflight) * arms)


__all__ = [
    "CARD_STREAMS",
    "PAIR_RULE",
    "SCHEDULE_PREFIX",
    "SCHEDULE_VERSION",
    "SET_RULE",
    "arm_rank",
    "inflight_advice",
    "inflight_problem",
    "late_arms",
    "order_arms",
    "order_sets",
    "part_demand",
    "parts",
    "registered_plan_hash",
    "schedule_key",
    "set_demand",
    "set_id",
    "set_rank",
    "sets_in_flight",
    "split",
    "start_demand",
    "streams_in_flight",
    "version_for",
    "waves",
]
