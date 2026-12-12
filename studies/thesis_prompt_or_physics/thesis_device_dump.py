#!/usr/bin/env python
"""Dump bytes from the entropy server for the device check ("Prompt or Physics?" thesis).

``thesis_device_check.py --bytes`` characterises a card from a file of its output. This
script writes that file. It asks the entropy server (Qbert0G) for bytes with the same
``GetEntropy`` call qr-sampler makes for every token, in requests of the study's draw size
(``conditioning.draw_bytes`` of ``--study``, 4,800 bytes by default) and with the same
conditioning as the study's quantum arm, so the dump is what the sampler would have been
given.

By default the bytes are AES-conditioned the way the study file asks for them: the
request carries ``qr-conditioning: aes128`` with the key and the bits discarded
(``qr-conditioning-key``, ``qr-conditioning-discard-bits``); the server cuts its raw read
into 16-byte blocks, encrypts each on its own with AES-128 under that key and serves the
bytes it keeps of each result (the first 48 bits at the default 80 discarded), so every
4,800 bytes served cost 12,800 raw ones. The server names what it applied in the reply's
initial metadata (``qr-conditioning-applied``, the canonical string
``aes128;<key>;<discard_bits>``), and the dump stops at once if that is not the string
asked for.

``--raw`` dumps the card's own bytes instead. A raw request names a reference
(``--reference``, default the study's ``conditioning.reference``, else ``ideal``): the
server reports the reference it applied and the frozen and sliding values of each draw,
the dump stops when a ``frozen`` or ``sliding`` reference is not applied (a ``sliding``
request answered with ``frozen`` is the cold start and is accepted), and each request's
reference fields are kept in ``<out>.reference.jsonl``, so the device check computes ``u``
against the reference the draw had.

``--card`` pins one card (``dragonfly-0`` or ``dragonfly-1``), so each card is checked on
its own: the request names the card, and a reply served by any other source stops the
dump. A pin needs the key to be bound to the server's pool of cards. Every request is sent
as ``research`` traffic, which yields to the chat. One file holds one kind of bytes from
one card: ``<out>.conditioning`` and ``<out>.card`` record which, and a dump refuses to
continue a file with another.

Run it on the box, with an interpreter that has ``grpcio`` (the engine's environment
does), while no study is generating: a card serves one request at a time, so a dump and a
run would slow each other down.

    sudo /opt/vllm-venv/bin/python studies/thesis_prompt_or_physics/thesis_device_dump.py \\
        --card dragonfly-0 --out /var/lib/qr-llm-evals/device/dragonfly-0-aes.bin --bytes 2000000000
    python studies/thesis_prompt_or_physics/thesis_device_check.py --card dragonfly-0 \\
        --bytes /var/lib/qr-llm-evals/device/dragonfly-0-aes.bin --out dragonfly-0-aes.json

The card's own bytes go to a file of their own, with ``--raw`` and another ``--out``.

The server address and the API key are read from the engine's environment file
(``--env-file``, default ``/etc/qr-server/qr-server.env``: ``QR_GRPC_SERVER_ADDRESS`` and
``QR_GRPC_API_KEY``). The key is never printed and never written to the output. Reading
that file is why the example uses ``sudo``.

The dump can be interrupted and continued: bytes are appended, and a second run with the
same ``--out`` carries on to ``--bytes``. When the target is reached the script writes
``<out>.json`` with the hash of the file (SHA-256), the request size, the card,
the conditioning, the reference, the number of requests, the raw bytes they cost and the device ids the
server named. Two gigabytes are about 417,000 requests: about 5.3 GB of raw reads when
AES-conditioned, 2 GB when raw; the server's default daily allowance is 100 GiB.

This is the one place where the study talks to the entropy server directly. The harness
itself never does (``infra/ENV_REFERENCE.md``); this is an operator tool outside the
``qr_llm_evals`` package.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
import time
from collections.abc import Callable, Iterable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

HERE = Path(__file__).resolve().parent
DEFAULT_STUDY = HERE / "study.yaml"
DEFAULT_ENV_FILE = Path("/etc/qr-server/qr-server.env")
DEFAULT_ADDRESS = "unix:///run/qbert0g/qbert0g.sock"
METHOD = "/qr_entropy.EntropyService/GetEntropy"
KEY_HEADER = "api-key"
#: What qr-sampler draws per token in a study with the conditioning block, unless the study
#: names another draw size (thesis_device_check.SAMPLE_COUNT).
REQUEST_BYTES = 4_800
DEFAULT_TOTAL = 2_000_000_000
MAX_RETRIES = 5

#: The entropy server's conditioning contract (qr-sampler
#: ``config/conditioning.py``): request metadata asks for a conditioning, and
#: the reply's initial metadata names the one applied, as a canonical string.
MODE_HEADER = "qr-conditioning"
KEY_HEADER_AES = "qr-conditioning-key"
DISCARD_BITS_HEADER = "qr-conditioning-discard-bits"
APPLIED_HEADER = "qr-conditioning-applied"
RAW = "raw"
#: The conditioning of the study's quantum arm (``study.yaml``, ``conditioning``;
#: ``test_thesis_tools.py`` holds the two equal).
AES = "aes128;00000000000000000000000000000000;80"
#: Bytes of one AES block.
AES_BLOCK_BYTES = 16
#: References a raw request may name; "" asks for none.
REFERENCES = ("ideal", "frozen", "sliding")
#: Every request of the dump is research traffic: an interactive request goes first.
REQUEST_CLASS = "research"

#: ``fetch(n) -> (payload, device_id)`` or ``(payload, device_id, reference fields)``
Fetch = Callable[[int], tuple[Any, ...]]


class NotConfirmed(Exception):
    """The entropy server did not confirm what the dump asked for (spec 2.4)."""


#: The name the conditioning check had first; a missing echo is one case of ``NotConfirmed``.
ConditioningNotApplied = NotConfirmed


def conditioning_of(study: Mapping[str, Any]) -> tuple[str, int]:
    """``(canonical string, draw size)`` of a study file's conditioning block.

    A study without the block reads raw bytes in draws of 10,000.
    """
    block = study.get("conditioning")
    if not block:
        return RAW, 10_000
    draw = int(block.get("draw_bytes") or REQUEST_BYTES)
    if block.get("mode", "aes128") == RAW:
        return RAW, draw
    key = str(block.get("key") or "0" * 32).lower()
    return f"aes128;{key};{int(block.get('discard_bits', 80))}", draw


def reference_problem(asked: str, applied: str) -> str | None:
    """Why a reply's reference is not what a raw request asked for, or None (spec 2.4)."""
    if asked not in ("frozen", "sliding"):
        return None
    if not applied:
        return f"the entropy server applied no reference ({asked!r} was asked)"
    if applied not in ("frozen", "sliding") or (asked == "frozen" and applied != "frozen"):
        return f"the entropy server applied {applied!r}, not {asked!r}"
    return None  # sliding asked and frozen applied: the cold start


def conditioning_metadata(conditioning: str) -> tuple[tuple[str, str], ...]:
    """gRPC metadata asking for ``conditioning`` (a canonical string); none for raw.

    A raw request carries no conditioning keys, so it is the request qr-sampler
    sends for a raw arm, byte for byte.
    """
    if conditioning == RAW:
        return ()
    mode, key, discard_bits = conditioning.split(";")
    return (
        (MODE_HEADER, mode),
        (KEY_HEADER_AES, key),
        (DISCARD_BITS_HEADER, discard_bits),
    )


def raw_bytes_per_request(conditioning: str, request_bytes: int) -> int:
    """Raw bytes the server reads to serve one request (qr-sampler ``raw_bytes_needed``)."""
    if conditioning == RAW:
        return request_bytes
    _mode, _key, discard_bits = conditioning.split(";")
    kept = AES_BLOCK_BYTES - int(discard_bits) // 8
    return -(-request_bytes // kept) * AES_BLOCK_BYTES


def applied_conditioning(
    initial_metadata: Iterable[tuple[str, str | bytes]] | None,
) -> str | None:
    """The conditioning the server says it applied, from a reply's initial metadata."""
    for key, value in initial_metadata or ():
        if key == APPLIED_HEADER:
            return value.decode() if isinstance(value, bytes) else str(value)
    return None


# ── the two protobuf messages, by hand (no generated code needed) ────────────


def _varint(value: int) -> bytes:
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        if value:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return bytes(out)


def _string_field(number: int, value: str) -> bytes:
    data = value.encode("utf-8")
    return bytes([(number << 3) | 2]) + _varint(len(data)) + data if data else b""


def encode_request(
    n: int, *, request_class: str = "", reference: str = "", device: str = ""
) -> bytes:
    """``EntropyRequest``: ``bytes_needed`` (field 1, varint), and the draw context's
    ``request_class`` (7), ``reference`` (8) and ``device`` (9) when given (spec 2.3).

    With none of them the request is the one an older client sends, byte for byte.
    """
    return (
        b"\x08"
        + _varint(n)
        + _string_field(7, request_class)
        + _string_field(8, reference)
        + _string_field(9, device)
    )


def _read_varint(raw: bytes, pos: int) -> tuple[int, int]:
    value = shift = 0
    while True:
        byte = raw[pos]
        pos += 1
        value |= (byte & 0x7F) << shift
        if not byte & 0x80:
            return value, pos
        shift += 7


#: ``EntropyResponse`` fields of the reference (spec 2.3): number → (name, kind).
REFERENCE_FIELDS: dict[int, tuple[str, str]] = {
    7: ("ref_applied", "string"),
    8: ("ref_stat", "double"),
    9: ("ref_mean", "double"),
    10: ("ref_se", "double"),
    11: ("z_frozen", "double"),
    12: ("z_sliding", "double"),
    13: ("has_sliding", "bool"),
    14: ("ref_fingerprint_sha256", "string"),
    15: ("ref_window_draws", "varint"),
    16: ("ref_window_fill", "varint"),
    17: ("ref_window_bytes", "varint"),
}


def decode_fields(raw: bytes) -> dict[int, Any]:
    """Every field of a reply: varints as int, length-delimited as bytes, 64-bit as bytes."""
    fields: dict[int, Any] = {}
    pos = 0
    while pos < len(raw):
        tag, pos = _read_varint(raw, pos)
        field, wire = tag >> 3, tag & 7
        if wire == 0:
            fields[field], pos = _read_varint(raw, pos)
        elif wire == 2:
            length, pos = _read_varint(raw, pos)
            fields[field] = raw[pos : pos + length]
            pos += length
        elif wire == 1:
            fields[field] = raw[pos : pos + 8]
            pos += 8
        elif wire == 5:
            pos += 4
        else:
            raise ValueError(f"unexpected wire type {wire} in the server's reply")
    return fields


def decode_reply(raw: bytes) -> tuple[bytes, str]:
    """``EntropyResponse`` → (``data`` field 1, ``device_id`` field 4)."""
    fields = decode_fields(raw)
    data = fields.get(1, b"")
    device = fields.get(4, b"")
    return bytes(data), bytes(device).decode("utf-8", "replace")


def decode_reference(raw: bytes) -> dict[str, Any]:
    """The reference fields of a reply (7 to 17), with proto3's defaults for absent ones."""
    fields = decode_fields(raw)
    out: dict[str, Any] = {}
    for number, (name, kind) in REFERENCE_FIELDS.items():
        value = fields.get(number)
        if kind == "string":
            out[name] = bytes(value or b"").decode("utf-8", "replace")
        elif kind == "double":
            out[name] = struct.unpack("<d", value)[0] if value is not None else 0.0
        elif kind == "bool":
            out[name] = bool(value)
        else:
            out[name] = int(value or 0)
    return out


# ── configuration ────────────────────────────────────────────────────────────


def read_env_file(path: Path) -> dict[str, str]:
    """``KEY=value`` lines of a systemd environment file (comments and blanks skipped)."""
    values: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        values[key.strip()] = value.strip().strip("\"'")
    return values


def grpc_fetch(
    address: str,
    api_key: str,
    timeout_s: float,
    conditioning: str = RAW,
    *,
    card: str = "",
    reference: str = "",
) -> Fetch:
    try:
        import grpc
    except ImportError as err:  # pragma: no cover - depends on the interpreter used
        raise SystemExit(
            "error: this interpreter has no grpcio; run the script with the engine's "
            "environment, for example /opt/vllm-venv/bin/python"
        ) from err
    channel = grpc.insecure_channel(
        address,
        options=[("grpc.max_receive_message_length", 16 * 1024 * 1024)],
    )
    unary = channel.unary_unary(METHOD, request_serializer=None, response_deserializer=None)
    metadata = ((KEY_HEADER, api_key), *conditioning_metadata(conditioning))

    request = {"request_class": REQUEST_CLASS, "reference": reference, "device": card}

    def fetch(n: int) -> tuple[bytes, str, dict[str, Any]]:  # pragma: no cover - live server
        reply, call = unary.with_call(
            encode_request(n, **request), metadata=metadata, timeout=timeout_s
        )
        if conditioning != RAW:
            applied = applied_conditioning(call.initial_metadata())
            if applied != conditioning:
                # A server that does not know the mode serves nothing or raw bytes;
                # taking them as conditioned would change the dump.
                raise NotConfirmed(
                    f"the entropy server did not apply {conditioning!r} (it reported "
                    f"{applied!r}); refusing the bytes"
                )
        data, device = decode_reply(reply)
        fields = decode_reference(reply) if conditioning == RAW else {}
        problem = reference_problem(reference, fields.get("ref_applied", ""))
        if problem:
            raise NotConfirmed(problem + "; refusing the bytes")
        return data, device, fields

    return fetch


# ── the dump ─────────────────────────────────────────────────────────────────


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def dump(
    fetch: Fetch,
    out: Path,
    total: int,
    *,
    request_bytes: int = REQUEST_BYTES,
    conditioning: str = RAW,
    card: str = "",
    reference: str = "",
    sleep: Callable[[float], None] = time.sleep,
    progress: Callable[[str], None] = print,
) -> dict[str, object]:
    """Append whole requests to ``out`` until it holds ``total`` bytes; returns the summary.

    ``conditioning`` is the canonical string ``fetch`` was built to ask for, ``card`` the
    card it pins ("" lets the server choose) and ``reference`` the reference a raw request
    names. The conditioning and the card are recorded in ``<out>.conditioning`` and
    ``<out>.card`` before the first byte is written, and a file holding bytes of another
    kind or card is not continued. A file without the conditioning record was written
    before conditioning existed, so it holds raw bytes; one without the card record was
    written before cards were pinned. A reply served by a source other than the pinned card
    stops the dump. A fetch that returns reference fields has them appended, one line per
    request, to ``<out>.reference.jsonl``.
    """
    if total % request_bytes:
        raise SystemExit(f"error: --bytes must be a multiple of the request size ({request_bytes})")
    out.parent.mkdir(parents=True, exist_ok=True)
    have = out.stat().st_size if out.exists() else 0
    if have % request_bytes:
        raise SystemExit(
            f"error: {out} holds {have} bytes, which is not a whole number of {request_bytes}-byte "
            "requests; it was not written by this script with this request size"
        )
    if have > total:
        raise SystemExit(f"error: {out} already holds {have} bytes, more than --bytes {total}")
    record = out.with_name(out.name + ".conditioning")
    card_record = out.with_name(out.name + ".card")
    references = out.with_name(out.name + ".reference.jsonl")
    if have:
        written = record.read_text(encoding="utf-8").strip() if record.exists() else RAW
        if written != conditioning:
            raise SystemExit(
                f"error: {out} holds bytes read as {written!r}, not {conditioning!r}; "
                "continue it with the same conditioning, or write to another --out"
            )
        written_card = (
            card_record.read_text(encoding="utf-8").strip() if card_record.exists() else ""
        )
        if written_card != card:
            raise SystemExit(
                f"error: {out} holds bytes of card {written_card or 'chosen by the server'!r}, "
                f"not {card or 'chosen by the server'!r}; write each card to its own --out"
            )
        progress(f"continuing {out} at {have:,} of {total:,} bytes")
    elif references.exists():
        references.unlink()  # left from a dump whose bytes are gone; it would not line up
    record.write_text(conditioning + "\n", encoding="utf-8", newline="\n")
    card_record.write_text(card + "\n", encoding="utf-8", newline="\n")
    started = datetime.now(UTC)
    devices: set[str] = set()
    requests = 0
    last_report = time.monotonic()
    with out.open("ab") as fh:
        while have < total:
            for attempt in range(MAX_RETRIES + 1):
                try:
                    data, device, *rest = fetch(request_bytes)
                    break
                except NotConfirmed as err:  # not a transient failure: no retry
                    fh.flush()
                    raise SystemExit(f"error: {err}; {have:,} bytes are saved") from err
                except Exception as err:  # grpc.RpcError or a transport error
                    if attempt == MAX_RETRIES:
                        fh.flush()
                        raise SystemExit(
                            f"error: the entropy server failed {MAX_RETRIES + 1} times in a row "
                            f"({type(err).__name__}); {have:,} bytes are saved, run again to continue"
                        ) from err
                    sleep(min(30.0, 2.0**attempt))
            if len(data) != request_bytes:
                raise SystemExit(
                    f"error: asked for {request_bytes} bytes, the server sent {len(data)}; "
                    "nothing from this reply was written"
                )
            if card and device != card:
                fh.flush()
                raise SystemExit(
                    f"error: the reply was served by {device or 'an unnamed source'!r}, not the "
                    f"pinned card {card!r}; nothing from this reply was written, "
                    f"{have:,} bytes are saved"
                )
            fh.write(data)
            fields = rest[0] if rest else None
            if fields:
                with references.open("a", encoding="utf-8", newline="\n") as ref_fh:
                    ref_fh.write(json.dumps(fields, sort_keys=True) + "\n")
            have += request_bytes
            requests += 1
            if device:
                devices.add(device)
            now = time.monotonic()
            if now - last_report >= 30.0:
                progress(f"  {have:,} of {total:,} bytes ({100.0 * have / total:.1f}%)")
                last_report = now
    summary: dict[str, object] = {
        "file": out.name,
        "bytes": have,
        "sha256": file_sha256(out),
        "request_bytes": request_bytes,
        "conditioning": conditioning,
        "card": card or None,
        "reference": reference or None,
        "request_class": REQUEST_CLASS,
        "requests_this_run": requests,
        "raw_bytes_read_this_run": requests * raw_bytes_per_request(conditioning, request_bytes),
        "device_ids_this_run": sorted(devices),
        "started_at": started.isoformat(),
        "finished_at": datetime.now(UTC).isoformat(),
        "method": METHOD,
    }
    out.with_name(out.name + ".json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    progress(f"done: {have:,} bytes, sha256 {summary['sha256']}")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--out", type=Path, required=True, help="file to append the bytes to")
    parser.add_argument("--bytes", type=int, default=DEFAULT_TOTAL, help="total size to reach")
    parser.add_argument(
        "--study",
        type=Path,
        default=DEFAULT_STUDY,
        help="study file whose conditioning and draw size the dump asks for (default study.yaml)",
    )
    parser.add_argument(
        "--request-bytes",
        type=int,
        help="bytes per request (default: the study's draw size); keep the default",
    )
    parser.add_argument(
        "--card",
        default="",
        help="pin one card (for example dragonfly-0), so each card is dumped on its own",
    )
    parser.add_argument(
        "--raw",
        action="store_true",
        help="dump the card's own bytes instead of the AES-conditioned bytes the quantum arm reads",
    )
    parser.add_argument(
        "--reference",
        choices=REFERENCES,
        help="reference a raw request names (default: the study's, else ideal); raw only",
    )
    parser.add_argument("--env-file", type=Path, default=DEFAULT_ENV_FILE)
    parser.add_argument("--address", help="server address (default: from the environment file)")
    parser.add_argument("--timeout", type=float, default=30.0, help="seconds per request")
    args = parser.parse_args(argv)
    study = yaml.safe_load(args.study.read_text(encoding="utf-8")) or {}
    aes, draw = conditioning_of(study)
    conditioning = RAW if args.raw else aes
    request_bytes = args.request_bytes or draw
    if args.bytes <= 0 or request_bytes <= 0:
        raise SystemExit("error: --bytes and --request-bytes must be positive")
    if conditioning != RAW and args.reference:
        raise SystemExit("error: --reference applies to raw draws only (add --raw)")
    reference = ""
    if conditioning == RAW:
        reference = args.reference or (study.get("conditioning") or {}).get("reference") or "ideal"
    try:
        env = read_env_file(args.env_file)
    except OSError as err:
        raise SystemExit(f"error: cannot read {args.env_file}: {err.strerror}") from err
    api_key = env.get("QR_GRPC_API_KEY", "")
    if not api_key or api_key.startswith("CHANGEME"):
        raise SystemExit(f"error: {args.env_file} has no QR_GRPC_API_KEY")
    address = args.address or env.get("QR_GRPC_SERVER_ADDRESS") or DEFAULT_ADDRESS
    print(
        f"entropy server: {address}; request size {request_bytes:,} bytes; "
        f"conditioning {conditioning}; card {args.card or 'chosen by the server'}"
        + (f"; reference {reference}" if reference else "")
    )
    dump(
        grpc_fetch(
            address, api_key, args.timeout, conditioning, card=args.card, reference=reference
        ),
        args.out,
        args.bytes,
        request_bytes=request_bytes,
        conditioning=conditioning,
        card=args.card,
        reference=reference,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
