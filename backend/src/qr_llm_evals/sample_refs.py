"""The sample reference, the key every stored record of a reply is joined by.

A root module: it imports nothing of the harness, so every layer may import it
(``backend/tests/test_layering.py``).

A reference is ``<arm_id>/<card_id>/<prompt_id>/<epoch>[/<told>]``.
:func:`parse_sample_ref` is the strict reader and refuses anything else.
:func:`arm_of` and :func:`cell_of` read the leading parts of a reference
without judging the rest; they are for code that counts whatever a run folder
holds (the health summary) and must not fail on a record it cannot place.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class SampleRefParts:
    """``<arm_id>/<card_id>/<prompt_id>/<epoch>[/<told>]`` split into its parts."""

    arm_id: str
    card_id: str
    prompt_id: str
    epoch: int
    told_condition: str | None = None

    @property
    def prompt_key(self) -> str:
        """The arm-independent pairing key (``card/prompt[/told]``) used within-prompt."""
        key = f"{self.card_id}/{self.prompt_id}"
        return f"{key}/{self.told_condition}" if self.told_condition else key


def parse_sample_ref(sample_ref: str) -> SampleRefParts:
    """Split a join key; raises ``ValueError`` for anything that is not one."""
    parts = sample_ref.split("/")
    if len(parts) not in (4, 5) or not all(parts):
        raise ValueError(
            f"sample_ref {sample_ref!r} must be '<arm>/<card>/<prompt>/<epoch>[/<told>]'"
        )
    try:
        epoch = int(parts[3])
    except ValueError as err:
        raise ValueError(f"sample_ref {sample_ref!r}: epoch {parts[3]!r} is not an int") from err
    if epoch < 0:
        raise ValueError(f"sample_ref {sample_ref!r}: epoch must be >= 0")
    return SampleRefParts(
        parts[0], parts[1], parts[2], epoch, parts[4] if len(parts) == 5 else None
    )


def prompt_key(sample_ref: str) -> str:
    return parse_sample_ref(sample_ref).prompt_key


def arm_of(sample_ref: str) -> str:
    """The arm a reference names: its first part, whatever follows."""
    return sample_ref.split("/", 1)[0]


def cell_of(sample_ref: str) -> tuple[str, str] | None:
    """``(arm_id, card_id)`` of a reference with at least four parts, else ``None``."""
    parts = sample_ref.split("/")
    return (parts[0], parts[1]) if len(parts) >= 4 and parts[0] and parts[1] else None


__all__ = ["SampleRefParts", "arm_of", "cell_of", "parse_sample_ref", "prompt_key"]
