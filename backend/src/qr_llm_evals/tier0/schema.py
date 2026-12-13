"""``Tier0Record`` — one sampled token as the sampler saw it (spec §4.4, §2.6).

The record is the union of what the two acquisition paths can provide. From
the engine's token log (``tier0_source == "engine_log"``) every field the
log carries is present, including the uniform ``u`` and the CDF interval it
fell in (``tier0/acquire.py`` says what a reader of the log has to know); from vLLM
``logprobs``/``top_logprobs`` (``api_logprobs``) only the ``*_raw`` /
``top_entries`` fields are, and the endpoints that need ``u`` (T0-a) are
reported *unavailable* rather than approximated. Optional fields are therefore
the norm; the availability matrix in ``tier0/endpoints.py`` decides what each
endpoint may consume.

Records inherit ``session_id`` / ``window`` from their generation via
``sample_ref`` so supervised-mode endpoints (T4-l) can select by window.
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Window = Literal["supervised", "break", "unsupervised"]
SampleRef = Annotated[str, Field(min_length=1, max_length=512)]
#: ``[token_id, probability]`` pairs of the top-k candidates after sampling transforms.
TopEntry = tuple[int, float]


class Tier0Record(BaseModel):
    """One token record: a line of ``tier0.jsonl.zst`` (``tier0.jsonl`` in an older run)."""

    model_config = ConfigDict(extra="forbid")

    sample_ref: SampleRef
    token_index: int = Field(ge=0)
    token_id: int = Field(ge=0)
    logprob: float = Field(le=0, description="Raw model log-probability of the chosen token.")
    rank_raw: int = Field(ge=0, description="Rank of the chosen token in the raw distribution.")
    p_post: float | None = Field(default=None, ge=0, le=1)
    rank_post: int | None = Field(default=None, ge=0)
    n_candidates: int | None = Field(default=None, ge=1)
    # Nothing writes this field. The engine's token log never carried the value
    # it was meant for, so a record built from one never had it; it stays in the
    # schema because the archived legacy bundles hold it and must still load.
    # The entropy after truncation of a new record is ``choice_entropy``.
    entropy_post: float | None = Field(
        default=None,
        ge=0,
        description="Entropy after truncation, on archived records only; see choice_entropy.",
    )
    entropy_raw_top20: float = Field(ge=0)
    temperature: float | None = Field(default=None, ge=0)
    min_p: float | None = Field(default=None, ge=0, le=1)
    u: float | None = Field(default=None, ge=0, le=1, description="The uniform consumed.")
    cdf_lo: float | None = Field(default=None, ge=0, le=1)
    cdf_hi: float | None = Field(default=None, ge=0, le=1)
    top_entries: list[TopEntry] | None = None
    # From the engine's token log: the wall-clock time the token's sampling
    # began, in nanoseconds since the epoch. On the API path: the time the
    # reply finished, the same on all its records. (A token log of layout 1
    # held a monotonic counter here; such a log is no longer read.)
    timestamp_ns: int = Field(ge=0)
    session_id: str | None = None
    window: Window = "unsupervised"
    # Nothing writes this field any more. A token log of layout 1 named the
    # source on its first token's row only, so records built from one have it on
    # token 0 and nowhere else. The source is a fact of the request: the reader
    # compares the log's header with what the request asked for
    # (``tier0.acquire.LogExpectation``), and ``is_fallback`` is on every record.
    # The field stays because stored records hold it and must still load.
    entropy_source_used: str | None = Field(
        default=None,
        description=(
            "On records written before December 2026 only, and there on a sample's first "
            "token only: the engine's name of the entropy source."
        ),
    )
    is_fallback: bool | None = None
    # What the entropy server reported for the token's draw (spec 5.6, 9.5). All
    # optional: absent on records written before them, on the API path, on a
    # fallback token, and, for the reference fields, on every draw that was not
    # a raw read of a source with a characterised card or control.
    entropy_device: str | None = Field(
        default=None, max_length=128, description="The card or control that served the draw."
    )
    conditioning: str | None = Field(
        default=None,
        max_length=128,
        description="Canonical string of the conditioning applied (conditioned draws only).",
    )
    keying: str | None = Field(
        default=None,
        max_length=16,
        description="How a control keyed its bytes: seed, reply, nonce.",
    )
    sample_mean: float | None = Field(
        default=None, ge=0, le=255, description="Mean of the draw's bytes, the amplifier's input."
    )
    ref_kind: str | None = Field(default=None, max_length=16, description="Reference asked.")
    ref_applied: str | None = Field(
        default=None, max_length=16, description="Reference that drove u (cold start: frozen)."
    )
    ref_mean: float | None = None
    ref_se: float | None = Field(default=None, ge=0)
    z_frozen: float | None = None
    z_sliding: float | None = None
    ref_fingerprint: str | None = Field(
        default=None, max_length=128, description="SHA-256 of the serving source's fingerprint."
    )
    ref_window: int | None = Field(default=None, ge=0, description="The server's window W.")
    ref_fill: int | None = Field(default=None, ge=0, description="Draws in the window.")
    # The effective choice entropy of the token (contract-notes decision 2):
    # ``-sum q ln q`` in nats of the final distribution the draw selected from,
    # after temperature, truncation and renormalisation; ``exp`` of it is the
    # effective number of choices. Absent on records written before qr-sampler
    # logged it and on the API path.
    choice_entropy: float | None = Field(
        default=None,
        ge=0,
        description="Entropy in nats of the distribution the draw selected from.",
    )

    @model_validator(mode="after")
    def _check_interval(self) -> Tier0Record:
        if (self.cdf_lo is None) != (self.cdf_hi is None):
            raise ValueError("cdf_lo and cdf_hi must be given together")
        if self.cdf_lo is not None and self.cdf_hi is not None and self.cdf_lo > self.cdf_hi:
            raise ValueError("cdf_lo must be <= cdf_hi")
        return self


__all__ = ["SampleRef", "Tier0Record", "TopEntry", "Window"]
