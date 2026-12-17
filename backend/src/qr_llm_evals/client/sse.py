"""SSE frame parsing for OpenAI-compatible chat-completions streams (spec §2.3).

Shared by the sync and async paths of :mod:`qr_llm_evals.client.openai_client`
so they cannot drift. Ported from ``qr_llm_research.client.openai_client`` and
extended with:

* **per-chunk logprobs** — ``choices[0].logprobs.content[]`` → a list of
  :class:`TokenLogprob` (token, logprob, top-k alternatives). This is the
  degraded Tier-0 source (spec D-8) when the engine token log is unavailable;
* **reasoning deltas** — vLLM's reasoning parser puts thinking in
  ``delta.reasoning_content`` (some servers use ``delta.reasoning``); both
  surface as :attr:`ChatChunk.delta_thinking` for the supervised viewer;
* the final usage-only frame (``stream_options.include_usage``) is a chunk
  with empty deltas and :attr:`ChatChunk.usage` set.

Two things the parser never invents: a ``data:`` line that is not valid JSON
raises :class:`MalformedFrameError` (the caller records a failed stream), and
a token the server sent without a log-probability keeps ``logprob=None``
rather than a made-up ``0.0``, which would read as probability 1.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Iterable, Iterator
from dataclasses import dataclass, field
from typing import Any

SSE_DATA_PREFIX = "data:"
SSE_DONE = "[DONE]"


def _split(rest: str, text: str) -> tuple[list[str], str]:
    """The whole lines of ``rest + text`` and what is left after the last line feed."""
    *whole, rest = (rest + text).split("\n")
    return [line.removesuffix("\r") for line in whole], rest


def stream_lines(texts: Iterable[str]) -> Iterator[str]:
    r"""The lines of a stream given as decoded pieces of text, ended by a line feed only.

    A frame of the stream ends with ``\n`` (after an optional ``\r``). ``httpx``'s
    ``iter_lines`` also ends a line at U+2028, U+2029, U+0085 and four control
    characters, as ``str.splitlines`` does, and an engine writes the first
    three into a token's JSON string as they are: a reply that held one lost
    its frame and ended as a failed stream.
    """
    rest = ""
    for text in texts:
        whole, rest = _split(rest, text)
        yield from whole
    if rest:
        yield rest.removesuffix("\r")


async def astream_lines(texts: AsyncIterator[str]) -> AsyncIterator[str]:
    """:func:`stream_lines` for an asynchronous stream."""
    rest = ""
    async for text in texts:
        whole, rest = _split(rest, text)
        for line in whole:
            yield line
    if rest:
        yield rest.removesuffix("\r")


class MalformedFrameError(Exception):
    """A ``data:`` line of the stream is not valid JSON.

    The message is written here and never carries the line itself.
    """

    def __init__(self) -> None:
        super().__init__("the stream held a data line that is not valid JSON")


@dataclass(frozen=True, slots=True)
class TopLogprob:
    token: str
    logprob: float


@dataclass(frozen=True, slots=True)
class TokenLogprob:
    """One sampled token with its logprob and the top-k alternatives the server returned.

    ``logprob`` is ``None`` when the server sent the token without one (or with
    something that is not a number).
    """

    token: str
    logprob: float | None
    top_logprobs: tuple[TopLogprob, ...] = ()
    bytes_: tuple[int, ...] | None = None

    def as_record(self) -> dict[str, Any]:
        """Plain-JSON form for the token records (``api_logprobs`` source)."""
        return {
            "token": self.token,
            "logprob": self.logprob,
            "top_logprobs": [[t.token, t.logprob] for t in self.top_logprobs],
        }


@dataclass(slots=True)
class ChatChunk:
    """One parsed streaming delta.

    Attributes:
        delta_text: Incremental visible text (``""`` for control chunks).
        delta_thinking: Incremental reasoning text (``""`` when absent).
        logprobs: Logprob entries for the tokens in this chunk (empty when the
            server sent none).
        finish_reason: ``"stop"`` / ``"length"`` / … on the terminal chunk.
        usage: Token-usage dict when the server includes one (vLLM: on the
            final frame), else ``None``.
        raw: The full decoded chunk object.
    """

    delta_text: str = ""
    delta_thinking: str = ""
    logprobs: list[TokenLogprob] = field(default_factory=list)
    finish_reason: str | None = None
    usage: dict[str, Any] | None = None
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def is_control(self) -> bool:
        """True for frames carrying no text/thinking/logprobs (usage-only, keepalive)."""
        return not (self.delta_text or self.delta_thinking or self.logprobs)


def parse_sse_line(line: str) -> dict[str, Any] | None:
    """Parse one SSE ``data:`` line; ``None`` for blanks, comments and ``[DONE]``.

    Raises :class:`MalformedFrameError` for a ``data:`` line that is not JSON.
    """
    line = line.strip()
    if not line or not line.startswith(SSE_DATA_PREFIX):
        return None
    payload = line[len(SSE_DATA_PREFIX) :].strip()
    if not payload or payload == SSE_DONE:
        return None
    try:
        parsed = json.loads(payload)
    except json.JSONDecodeError:
        raise MalformedFrameError from None
    if not isinstance(parsed, dict):
        return None
    return parsed


def _logprob(value: Any) -> float | None:
    """A log-probability as the server sent it, or ``None`` when it sent none."""
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _parse_logprobs(obj: Any) -> list[TokenLogprob]:
    if not isinstance(obj, dict):
        return []
    content = obj.get("content")
    if not isinstance(content, list):
        return []
    out: list[TokenLogprob] = []
    for item in content:
        if not isinstance(item, dict) or "token" not in item:
            continue
        # The token stays in the sequence without a number: dropping it would
        # shift every later token, and 0.0 would claim probability 1.
        logprob = _logprob(item.get("logprob"))
        tops: list[TopLogprob] = []
        for alt in item.get("top_logprobs") or []:
            if isinstance(alt, dict) and "token" in alt:
                alt_logprob = _logprob(alt.get("logprob"))
                if alt_logprob is not None:  # an alternative without a number says nothing
                    tops.append(TopLogprob(str(alt["token"]), alt_logprob))
        raw_bytes = item.get("bytes")
        bytes_ = (
            tuple(int(b) for b in raw_bytes)
            if isinstance(raw_bytes, list) and all(isinstance(b, int) for b in raw_bytes)
            else None
        )
        out.append(
            TokenLogprob(
                token=str(item["token"]), logprob=logprob, top_logprobs=tuple(tops), bytes_=bytes_
            )
        )
    return out


def chunk_from_obj(obj: dict[str, Any]) -> ChatChunk:
    """Turn a decoded streaming object into a :class:`ChatChunk`."""
    choices = obj.get("choices") or []
    chunk = ChatChunk(
        usage=obj.get("usage") if isinstance(obj.get("usage"), dict) else None, raw=obj
    )
    if choices and isinstance(choices[0], dict):
        choice = choices[0]
        delta = choice.get("delta") or {}
        if isinstance(delta, dict):
            chunk.delta_text = str(delta.get("content") or "")
            thinking = delta.get("reasoning_content")
            if thinking is None:
                thinking = delta.get("reasoning")
            chunk.delta_thinking = str(thinking or "")
        fr = choice.get("finish_reason")
        chunk.finish_reason = str(fr) if fr is not None else None
        chunk.logprobs = _parse_logprobs(choice.get("logprobs"))
    return chunk


def message_from_response(obj: dict[str, Any]) -> ChatChunk:
    """Non-streaming ``choices[0].message`` folded into the same :class:`ChatChunk` shape."""
    choices = obj.get("choices") or []
    chunk = ChatChunk(
        usage=obj.get("usage") if isinstance(obj.get("usage"), dict) else None, raw=obj
    )
    if choices and isinstance(choices[0], dict):
        choice = choices[0]
        message = choice.get("message") or {}
        if isinstance(message, dict):
            chunk.delta_text = str(message.get("content") or "")
            thinking = message.get("reasoning_content")
            if thinking is None:
                thinking = message.get("reasoning")
            chunk.delta_thinking = str(thinking or "")
        fr = choice.get("finish_reason")
        chunk.finish_reason = str(fr) if fr is not None else None
        chunk.logprobs = _parse_logprobs(choice.get("logprobs"))
    return chunk


__all__ = [
    "SSE_DATA_PREFIX",
    "SSE_DONE",
    "ChatChunk",
    "MalformedFrameError",
    "TokenLogprob",
    "TopLogprob",
    "astream_lines",
    "chunk_from_obj",
    "message_from_response",
    "parse_sse_line",
    "stream_lines",
]
