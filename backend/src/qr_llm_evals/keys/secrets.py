"""In-memory BYO secrets scoped to one run (spec D-14, §2.4, §5.2 "Secrets").

A :class:`SecretBag` holds the provider/judge keys a host typed into the launch
form. Guarantees (AGENTS.md invariant 3):

* **Never persisted.** The bag is not JSON-serialisable (``json.dumps`` raises
  ``TypeError``), has no pydantic schema, and ``run.json`` only ever stores
  :meth:`SecretBag.keys_present` booleans.
* **Never logged.** ``repr``/``str`` show only the *names* present; every value
  is registered with :mod:`qr_llm_evals.logging_utils` so :class:`SecretFilter`
  scrubs it from any log line or traceback that mentions it by accident.
* **Scoped to a run.** :meth:`SecretBag.clear` unregisters the values; a backend
  restart loses the bag, which is exactly why a restarted run is ``needs_keys``.
  :meth:`SecretBag.redact` cleans a text with this run's keys and the known
  key shapes, and with nothing another run holds.

The provider names are the launch-body keys (``provider_keys: {openai?,
anthropic?, custom?}``). :func:`clean_provider_keys` is the one rule for what
a request may hand over: those slots only, each value of a bounded length.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping

from qr_llm_evals.logging_utils import (
    MIN_SECRET_LENGTH,
    REDACTED,
    SecretFilter,
    redact,
    redact_shapes,
    register_secret,
    unregister_secret,
)

#: The provider slots a request may fill (spec §2.4): one per kind of external target.
KNOWN_PROVIDERS: tuple[str, ...] = ("openai", "anthropic", "custom")
#: The longest key a request may hand over. Provider keys are a few hundred characters at most.
MAX_SECRET_LENGTH = 512


def clean_provider_keys(provider_keys: Mapping[str, str | None]) -> dict[str, str]:
    """The keys of a request, checked: ``{slot: key}`` for every slot that was filled.

    A slot left empty (``None`` or blank) is dropped. Raises ``ValueError``
    for a slot that is not one of :data:`KNOWN_PROVIDERS` and for a key
    shorter than :data:`~qr_llm_evals.logging_utils.MIN_SECRET_LENGTH` or
    longer than :data:`MAX_SECRET_LENGTH`. The bounds are what keeps the
    redaction honest: a shorter value would not be scrubbed from the log at
    all, and without the other two a request could fill the process with
    strings that are then blanked out of every log line. The message never
    quotes a value.
    """
    cleaned: dict[str, str] = {}
    for name, value in provider_keys.items():
        if name not in KNOWN_PROVIDERS:
            raise ValueError(
                f"unknown provider key slot; the slots are {', '.join(KNOWN_PROVIDERS)}"
            )
        key = value.strip() if isinstance(value, str) else ""
        if not key:
            continue
        if not MIN_SECRET_LENGTH <= len(key) <= MAX_SECRET_LENGTH:
            raise ValueError(
                f"the {name} key must have {MIN_SECRET_LENGTH} to {MAX_SECRET_LENGTH} characters"
            )
        cleaned[name] = key
    return cleaned


class SecretBag:
    """Mutable, non-serialisable mapping ``provider -> secret`` for one run."""

    __slots__ = ("_values",)

    def __init__(self, secrets: Mapping[str, str | None] | None = None) -> None:
        self._values: dict[str, str] = {}
        if secrets:
            for name, value in secrets.items():
                if value:
                    self.set(name, value)

    # ── mutation ──────────────────────────────────────────────────────────

    def set(self, name: str, value: str) -> None:
        """Store ``value`` under ``name`` and register it for log redaction."""
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"secret {name!r} must be a non-empty string")
        old = self._values.get(name)
        if old == value:
            return  # held once already: the registry counts holders
        if old is not None:
            unregister_secret(old)
        self._values[name] = value
        register_secret(value)

    def remove(self, name: str) -> None:
        value = self._values.pop(name, None)
        if value is not None:
            unregister_secret(value)

    def clear(self) -> None:
        """Forget every secret (run ended); values are unregistered from the filter."""
        for value in self._values.values():
            unregister_secret(value)
        self._values.clear()

    # ── read ──────────────────────────────────────────────────────────────

    def get(self, name: str) -> str | None:
        return self._values.get(name)

    def require(self, name: str) -> str:
        value = self._values.get(name)
        if value is None:
            raise KeyError(f"no {name!r} key in this run's secret bag")
        return value

    def __contains__(self, name: object) -> bool:
        return name in self._values

    def __len__(self) -> int:
        return len(self._values)

    def __iter__(self) -> Iterator[str]:
        """Iterates *names* only; values are never enumerable."""
        return iter(sorted(self._values))

    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._values))

    def keys_present(self) -> dict[str, bool]:
        """``{provider: bool}`` — the only form of the bag that may leave the process."""
        present = {name: name in self._values for name in KNOWN_PROVIDERS}
        for name in self._values:
            present.setdefault(name, True)
        return present

    def redact(self, text: str) -> str:
        """``text`` without this bag's values and without anything shaped like a key.

        Every text that came from outside the harness (an upstream error body,
        an exception message, a judge reply) passes through this before it is
        stored in the run folder or sent as an event. Only this run's keys are
        taken out, with the known key shapes: the process-wide registry holds
        what every other run registered, and a string another launch handed
        over must not blank out words of this run's records.
        """
        for value in sorted(self._values.values(), key=len, reverse=True):
            if len(value) >= MIN_SECRET_LENGTH and value in text:
                text = text.replace(value, REDACTED)
        return redact_shapes(text)

    # ── never leak ────────────────────────────────────────────────────────

    def __repr__(self) -> str:
        return f"SecretBag(names={self.names()!r}, values={REDACTED})"

    __str__ = __repr__

    def __eq__(self, other: object) -> bool:
        return self is other

    def __hash__(self) -> int:
        return id(self)

    def __reduce__(self) -> str:
        raise TypeError("SecretBag is never pickled or serialised")

    def __getstate__(self) -> None:
        raise TypeError("SecretBag is never pickled or serialised")


__all__ = [
    "KNOWN_PROVIDERS",
    "MAX_SECRET_LENGTH",
    "SecretBag",
    "SecretFilter",
    "clean_provider_keys",
    "redact",
]
