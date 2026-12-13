"""Helpers around :class:`Tier0Record`: the join key, grouping, the stored rows (spec §2.6).

Everything here is pure data plumbing shared by :mod:`~qr_llm_evals.tier0.acquire`
(which *builds* records) and :mod:`~qr_llm_evals.tier0.endpoints` (which
*consumes* them). A helper that reads many records takes them as a list or as a
:class:`~qr_llm_evals.tier0.table.TokenTable`, and reads the columns of a table
without building its records. Layer 1: imports nothing above ``models``.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, overload

import numpy as np

from qr_llm_evals.tier0.schema import Tier0Record
from qr_llm_evals.tier0.table import SAMPLE, TokenTable

#: vLLM ``--return-tokens-as-token-ids`` renders every token as ``token_id:<int>``.
TOKEN_ID_PREFIX = "token_id:"  # nosec B105 - a wire-format prefix, not a credential
#: Synthetic ids derived from token *text* live in ``[2**30, 2**31)`` so they can never
#: collide with a real vocabulary index (vocabularies are far below 2**30).
_SYNTHETIC_ID_BASE = 1 << 30
_SYNTHETIC_ID_SPAN = 1 << 30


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


def token_id_from_api_token(token: str) -> int:
    """A stable non-negative id for a token the API returned as text.

    With vLLM's ``--return-tokens-as-token-ids`` the text is ``token_id:<int>``
    and the real vocabulary index is recovered. Otherwise the id is a
    deterministic hash of the UTF-8 text placed above any real vocabulary
    index; only *equality* of ids is ever used on the degraded path (Hamming
    kernel, repetition rate), so a collision-resistant hash is sufficient.
    """
    if token.startswith(TOKEN_ID_PREFIX):
        suffix = token[len(TOKEN_ID_PREFIX) :]
        if suffix.isdigit():
            return int(suffix)
    digest = hashlib.sha256(token.encode("utf-8")).digest()
    return _SYNTHETIC_ID_BASE + int.from_bytes(digest[:4], "big") % _SYNTHETIC_ID_SPAN


def entropy_nats(probs: Sequence[float]) -> float:
    """Shannon entropy (nats) of a probability vector, renormalised to sum to 1."""
    total = float(sum(p for p in probs if p > 0))
    if total <= 0:
        return 0.0
    h = 0.0
    for p in probs:
        if p > 0:
            q = p / total
            h -= q * math.log(q)
    return max(h, 0.0)


def group_by_sample(records: Iterable[Tier0Record]) -> dict[str, list[Tier0Record]]:
    """Records per ``sample_ref``, each list sorted by ``token_index``; insertion-ordered keys."""
    out: dict[str, list[Tier0Record]] = {}
    for rec in records:
        out.setdefault(rec.sample_ref, []).append(rec)
    for seq in out.values():
        seq.sort(key=lambda r: r.token_index)
    return out


#: The told cell kept by :func:`independent_streams` (present on every told/actual card).
INDEPENDENT_TOLD_CELL = "told_nothing"


def keeps_told_cell(sample_ref: str) -> bool:
    """Whether :func:`independent_streams` keeps the sample: no told cell, or ``told_nothing``."""
    told = parse_sample_ref(sample_ref).told_condition
    return told is None or told == INDEPENDENT_TOLD_CELL


# A table is also a sequence of records; the first signature is the one that holds for it.
@overload
def independent_streams(records: TokenTable) -> TokenTable: ...  # type: ignore[overload-overlap]
@overload
def independent_streams(records: Iterable[Tier0Record]) -> list[Tier0Record]: ...
def independent_streams(
    records: TokenTable | Iterable[Tier0Record],
) -> TokenTable | list[Tier0Record]:
    """Drop the told/actual duplicates that share one seeded entropy stream.

    The three told cells of one ``(card, prompt, epoch)`` share a ``qr_seed``:
    the told note is not in the pairing key (``models/seeds.py``), by design, so
    the told contrast runs on common random numbers. On a seeded arm their
    ``u``-streams are therefore identical, and their tokens and PIT residuals are
    dependent, which makes stream-level tests that treat tokens or samples as
    independent anti-conservative. Those tests keep records without a told cell
    plus the ``told_nothing`` cell, on every arm alike so arms stay comparable.
    Input order is preserved. A table with nothing to drop is returned as it is.

    In a study with a ``conditioning`` block the told cell is part of the seed
    (``models.envelope.request_seed``), so the cells are separate draws there
    and the thinning is only cautious: it keeps a third of the told replies
    where all of them could be read.
    """
    if isinstance(records, TokenTable):
        dropped = [
            code for code, label in enumerate(records.labels(SAMPLE)) if not keeps_told_cell(label)
        ]
        if not dropped:
            return records
        return records.select(~np.isin(records.column(SAMPLE), dropped))
    keep: dict[str, bool] = {}
    out: list[Tier0Record] = []
    for rec in records:
        ok = keep.get(rec.sample_ref)
        if ok is None:
            ok = keep[rec.sample_ref] = keeps_told_cell(rec.sample_ref)
        if ok:
            out.append(rec)
    return out


def token_sequences(records: TokenTable | Iterable[Tier0Record]) -> dict[str, list[int]]:
    """``sample_ref -> [token_id, …]`` in generation order."""
    if isinstance(records, TokenTable):
        table, refs, bounds = records.grouped()
        ids = table.column("token_id")
        return {ref: ids[bounds[i] : bounds[i + 1]].tolist() for i, ref in enumerate(refs)}
    return {ref: [r.token_id for r in seq] for ref, seq in group_by_sample(records).items()}


@dataclass(frozen=True, slots=True)
class ChoiceEntropySummary:
    """The tokens of a group that carry ``choice_entropy``, and their mean in nats."""

    n_tokens: int
    mean_nats: float

    @property
    def effective_choices(self) -> float:
        """``exp`` of the mean: the effective number of choices (contract-notes decision 2)."""
        return math.exp(self.mean_nats)


def choice_entropy_summary(
    records: TokenTable | Iterable[Tier0Record],
) -> ChoiceEntropySummary | None:
    """Mean ``choice_entropy`` of the records that carry it; ``None`` when none does.

    A record without the field (an older log, the API path) is not counted:
    nothing is assumed for it.
    """
    if isinstance(records, TokenTable):
        column = records.column("choice_entropy")
        carried = np.ascontiguousarray(column[~np.isnan(column)])
        if not carried.size:
            return None
        # The exactly rounded sum, as for a list of records, without a list of the values.
        total = math.fsum(carried.data)
        return ChoiceEntropySummary(n_tokens=int(carried.size), mean_nats=total / carried.size)
    values = [r.choice_entropy for r in records if r.choice_entropy is not None]
    if not values:
        return None
    return ChoiceEntropySummary(n_tokens=len(values), mean_nats=math.fsum(values) / len(values))


def selection_entropy(record: Tier0Record) -> float | None:
    """Entropy in nats of the distribution the token was drawn from, after truncation.

    ``choice_entropy`` where the record has it. An archived record written
    before that field holds the same quantity as ``entropy_post``. ``None``
    when the record has neither (the API path): nothing is computed here.
    """
    if record.choice_entropy is not None:
        return record.choice_entropy
    return record.entropy_post


def records_from_rows(rows: Iterable[Mapping[str, Any]]) -> list[Tier0Record]:
    return [Tier0Record.model_validate(dict(row)) for row in rows]


def records_to_rows(records: Iterable[Tier0Record]) -> list[dict[str, Any]]:
    """The rows ``store.append_tier0`` writes: a field without a value has no key.

    Most fields of a record are optional and most records use few of them (a
    reference field only on a raw draw, the source name only on token 0). The
    token records are nearly all the bytes of a run, so a ``null`` per unused
    field and token is not written.
    """
    return [r.model_dump(mode="json", exclude_none=True) for r in records]


__all__ = [
    "INDEPENDENT_TOLD_CELL",
    "ChoiceEntropySummary",
    "TOKEN_ID_PREFIX",
    "SampleRefParts",
    "choice_entropy_summary",
    "entropy_nats",
    "group_by_sample",
    "independent_streams",
    "keeps_told_cell",
    "parse_sample_ref",
    "prompt_key",
    "records_from_rows",
    "records_to_rows",
    "selection_entropy",
    "token_id_from_api_token",
    "token_sequences",
]
