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

Layer 0, standard library only.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable

#: The version of the rule a run records in ``Run.schedule_version``.
SCHEDULE_VERSION = 1
#: What the schedule key's hash starts with; the ``1`` is the version.
SCHEDULE_PREFIX = "qr-evals-schedule/1:"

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


__all__ = [
    "SCHEDULE_PREFIX",
    "SCHEDULE_VERSION",
    "arm_rank",
    "order_arms",
    "order_sets",
    "registered_plan_hash",
    "schedule_key",
    "set_id",
    "set_rank",
]
