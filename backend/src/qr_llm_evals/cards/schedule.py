"""The registered order of a run's samples, and the two lines it is sent in (spec 9.4, R59-R64).

A matched set is one prompt, one repetition and one told condition of an
eval, on every arm that has it: ``set_id = prompt_id/epoch[/told]``. It is the
unit of the analysis: the registered tests compare the arms within it. It is
not a unit of time. The runner does not start the arms of a set together and
no reply waits for a reply of another arm.

What the runner does (version 2 of the rule, ``SCHEDULE_VERSION``). A run has
two lines of samples:

* the **quantum line**: the samples of the arms that draw from a card of the
  entropy server (source ``qrng`` on the qr-server);
* the **pseudo-random line**: the samples of every other arm that generates.

The supervised arms of a source, whose samples wait for an observer's
session, stand in a line of their own by the same rule, so that they hold
back no other arm; their requests count against the streams of their source.

A line holds the evals in the run's order. Within an eval it holds the
matched sets in the registered order, and within a set the line's arms in
the registered arm order: prompt 1 of every arm of that source, then prompt 2
of every arm, and so on. So no arm runs ahead of the other arms of its
source.

Of the limit on requests in flight (``QR_EVALS_MAX_INFLIGHT``) at most half,
rounded down, are streams of the quantum line (:func:`quantum_streams`); the
others are streams of the pseudo-random line (:func:`line_streams`). A stream
that becomes free takes the next sample of its own line and never one of the
other line. Nothing else couples the lines: no reply waits for a reply of the
other source, and a line does not wait for the other line to finish a prompt
or an eval. A study with no quantum arm has one line and may use every
stream for it; quantum replies never have more than half. So a prompt's
replies on two arms are not held together in time: the two lines run at
their own speeds and may reach the same prompt hours apart, which the
pre-registration states as a limit. The time report of an analysis
(``analysis/schedule_report.py``) shows how far apart they started. Replies of quantum arms share the entropy server's cards; the
server gives a new reply the card with the fewest active replies and keeps
the reply there.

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
it. Nothing is added to the study or to its plan. The arm order is the order
of a line's arms within a set, and the order in which the judge phase takes
the replies of a set.

The versions of the rule (``Run.schedule_version``). The ``1`` in the key's
prefix names the order, which is the same in both:

* **1**: an eval was generated set by set. The arms of a set were started
  together, a set with more quantum arms than the entropy server has cards
  was sent in waves, and a set had ended before the next took its place. At
  most two replies of quantum arms were in flight, each on a card of its own.
* **2**: the two lines, as described above.

A run that recorded version 1 is not resumed under version 2: its replies so
far were sent by the earlier rule, and its pre-registration states that rule
(:func:`version_refusal`). It is started again as a new run.

Layer 0, standard library only.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable

#: The version of the rule a run records in ``Run.schedule_version``.
SCHEDULE_VERSION = 2
#: What the schedule key's hash starts with. The ``1`` names the order rule,
#: which version 2 of the dispatch did not change.
SCHEDULE_PREFIX = "qr-evals-schedule/1:"
#: The two lines of a run, in the order they are named everywhere.
QUANTUM_LINE = "quantum"
PSEUDO_RANDOM_LINE = "pseudo_random"
LINES = (QUANTUM_LINE, PSEUDO_RANDOM_LINE)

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
    """The arms of one set in schedule order (duplicates dropped).

    The order of a line's arms within a set, and the judge phase's order.
    """
    return sorted(set(arm_ids), key=lambda a: (arm_rank(key, card_id, set_id_, a), a))


def registered_plan_hash(prereg_md: str) -> str | None:
    """The plan hash a frozen pre-registration states; ``None`` if it states none."""
    found = _REGISTERED_PLAN_HASH.search(prereg_md)
    return found.group(1) if found else None


def line_of(*, draws_from_card: bool) -> str:
    """The line an arm's samples stand in: :data:`QUANTUM_LINE` or :data:`PSEUDO_RANDOM_LINE`.

    The caller says whether the arm draws from a card of the entropy server
    (source ``qrng`` on the qr-server, ``cards/arm_roles.QUANTUM_SOURCE``).
    """
    return QUANTUM_LINE if draws_from_card else PSEUDO_RANDOM_LINE


def line_key(
    key: str | None, card_index: int, card_id: str, set_id_: str, arm_id: str, fallback: int = 0
) -> tuple[int, str, str, str, str]:
    """What a sample is sorted by within its line.

    The evals in the run's order (``card_index``), the sets of an eval by
    :func:`set_rank`, the arms of a set by :func:`arm_rank`. With ``key``
    ``None`` (a run started before the schedule) the sets keep the order of
    the plan, given as ``fallback``, and the arms the order of their ids.
    """
    if key is None:
        return (card_index, f"{fallback:012d}", set_id_, arm_id, arm_id)
    return (
        card_index,
        set_rank(key, card_id, set_id_),
        set_id_,
        arm_rank(key, card_id, set_id_, arm_id),
        arm_id,
    )


def quantum_streams(max_inflight: int) -> int:
    """The most replies of quantum arms in flight under ``max_inflight``: half, rounded down."""
    return max(0, max_inflight) // 2


def line_streams(quantum_arms: int, other_arms: int, max_inflight: int) -> dict[str, int]:
    """How many streams each line has under ``max_inflight``.

    The quantum line has :func:`quantum_streams`, whatever else the study
    has: quantum replies never have more than half of the limit. The
    pseudo-random line has the others, which is every stream when the study
    has no quantum arm. A line without an arm has none. Three quantum arms
    and three controls under a limit of 12 have 6 and 6; one and one under
    16 have 8 and 8; under 5 the lines have 2 and 3.
    """
    limit = max(0, max_inflight)
    quantum = quantum_streams(limit) if quantum_arms > 0 else 0
    return {
        QUANTUM_LINE: quantum,
        PSEUDO_RANDOM_LINE: limit - quantum if other_arms > 0 else 0,
    }


def version_refusal(recorded: int) -> str:
    """Why a run that recorded schedule version ``recorded`` is not resumed, as a sentence."""
    return (
        f"This run started under version {recorded} of the schedule, and this harness sends "
        f"replies under version {SCHEDULE_VERSION} (a quantum line and a pseudo-random line). "
        "Its replies so far were sent by the earlier rule, which its pre-registration states, "
        "so the rest cannot be sent under the same rule: start the study again as a new run."
    )


def inflight_problem(quantum_arms: int, other_arms: int, max_inflight: int) -> str | None:
    """Why ``max_inflight`` does not carry a run of these arms; else ``None``.

    A line needs at least one stream. The quantum line has half of the
    limit, rounded down, so a study with a quantum arm needs a limit of 2 or
    more; then the pseudo-random line has a stream as well. A study without
    a quantum arm runs under any limit. The runner refuses to start a run
    for this reason and readiness reports it with the same words.
    """
    streams = line_streams(quantum_arms, other_arms, max_inflight)
    if quantum_arms <= 0 or streams[QUANTUM_LINE] >= 1:
        return None
    return (
        f"the limit on requests in flight (QR_EVALS_MAX_INFLIGHT) is {max_inflight}, and at "
        "most half of it, rounded down, are streams of the quantum arms: this study has "
        f"{quantum_arms} quantum arm{'s' if quantum_arms != 1 else ''} and would have no stream "
        "for them. Set QR_EVALS_MAX_INFLIGHT to 2 or more, within what the engine carries"
    )


__all__ = [
    "LINES",
    "PSEUDO_RANDOM_LINE",
    "QUANTUM_LINE",
    "SCHEDULE_PREFIX",
    "SCHEDULE_VERSION",
    "arm_rank",
    "inflight_problem",
    "line_key",
    "line_of",
    "line_streams",
    "order_arms",
    "order_sets",
    "quantum_streams",
    "registered_plan_hash",
    "schedule_key",
    "set_id",
    "set_rank",
    "version_refusal",
]
