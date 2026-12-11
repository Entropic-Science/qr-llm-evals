#!/usr/bin/env python
"""Dump bytes from the entropy server for the device check ("Prompt or Physics?" thesis).

``thesis_device_check.py --bytes`` characterises the quantum device from a file
of its output. This script writes that file. It asks the entropy server
(Qbert0G) for bytes with the same ``GetEntropy`` call qr-sampler makes for
every token, in requests of the same size (10,000 bytes) and with the same
conditioning as the study's quantum arm, so the dump is what the sampler would
have been given.

By default the bytes are AES-conditioned the way ``study.yaml`` asks for
them: the server cuts its raw read into 16-byte blocks, encrypts each on its
own with AES-128 under the public zero key and serves the first 6 bytes (48
bits) of each result, so every 10,000 bytes served cost 26,672 raw ones. The server confirms what it applied in the reply's initial
metadata (``qr-conditioning-applied``), and the dump stops at once if it does
not. ``--raw`` dumps the device's own bytes instead, which characterises the
device rather than what the study samples from. One file holds one kind:
``<out>.conditioning`` records which, and a dump refuses to continue a file
with the other.

Run it on the box, with an interpreter that has ``grpcio`` (the engine's
environment does), while no study is generating: the device serves one request
at a time, so a dump and a run would slow each other down.

    sudo /opt/vllm-venv/bin/python studies/thesis_prompt_or_physics/thesis_device_dump.py \\
        --out /var/lib/qr-llm-evals/device/device.bin --bytes 2000000000
    python studies/thesis_prompt_or_physics/thesis_device_check.py \\
        --bytes /var/lib/qr-llm-evals/device/device.bin --out device_check.json

The device's own bytes go to a file of their own, with ``--raw`` and another
``--out`` (for example ``device-raw.bin``).

The server address and the API key are read from the engine's environment
file (``--env-file``, default ``/etc/qr-server/qr-server.env``:
``QR_GRPC_SERVER_ADDRESS`` and ``QR_GRPC_API_KEY``). The key is never printed
and never written to the output. Reading that file is why the example uses
``sudo``.

The dump can be interrupted and continued: bytes are appended, and a second
run with the same ``--out`` carries on to ``--bytes``. When the target is
reached the script writes ``<out>.json`` with the SHA-256 of the file, the
request size, the conditioning, the number of requests, the raw bytes they
cost and the device ids the server named. Two gigabytes are 200,000 requests:
about 5.3 GB of raw reads when AES-conditioned, 2 GB when raw; the server's default daily
allowance is 100 GiB.

This is the one place where the study talks to the entropy server directly.
The harness itself never does (``infra/ENV_REFERENCE.md``); this is an
operator tool outside the ``qr_llm_evals`` package.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections.abc import Callable, Iterable
from datetime import UTC, datetime
from pathlib import Path

DEFAULT_ENV_FILE = Path("/etc/qr-server/qr-server.env")
DEFAULT_ADDRESS = "unix:///run/qbert0g/qbert0g.sock"
METHOD = "/qr_entropy.EntropyService/GetEntropy"
KEY_HEADER = "api-key"
#: What qr-sampler draws per token (thesis_device_check.SAMPLE_COUNT).
REQUEST_BYTES = 10_000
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

#: ``fetch(n) -> (payload, device_id)``
Fetch = Callable[[int], tuple[bytes, str]]


class ConditioningNotApplied(Exception):
    """The entropy server did not confirm the conditioning the dump asked for."""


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


def encode_request(n: int) -> bytes:
    """``EntropyRequest{bytes_needed = n}``: field 1, varint."""
    return b"\x08" + _varint(n)


def _read_varint(raw: bytes, pos: int) -> tuple[int, int]:
    value = shift = 0
    while True:
        byte = raw[pos]
        pos += 1
        value |= (byte & 0x7F) << shift
        if not byte & 0x80:
            return value, pos
        shift += 7


def decode_reply(raw: bytes) -> tuple[bytes, str]:
    """``EntropyResponse`` → (``data`` field 1, ``device_id`` field 4)."""
    data = b""
    device = ""
    pos = 0
    while pos < len(raw):
        tag, pos = _read_varint(raw, pos)
        field, wire = tag >> 3, tag & 7
        if wire == 0:
            _, pos = _read_varint(raw, pos)
        elif wire == 2:
            length, pos = _read_varint(raw, pos)
            chunk = raw[pos : pos + length]
            pos += length
            if field == 1:
                data = chunk
            elif field == 4:
                device = chunk.decode("utf-8", "replace")
        elif wire == 1:
            pos += 8
        elif wire == 5:
            pos += 4
        else:
            raise ValueError(f"unexpected wire type {wire} in the server's reply")
    return data, device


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


def grpc_fetch(address: str, api_key: str, timeout_s: float, conditioning: str = RAW) -> Fetch:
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

    def fetch(n: int) -> tuple[bytes, str]:  # pragma: no cover - needs a live server
        reply, call = unary.with_call(encode_request(n), metadata=metadata, timeout=timeout_s)
        if conditioning != RAW:
            applied = applied_conditioning(call.initial_metadata())
            if applied != conditioning:
                # A server that predates conditioning ignores the request and
                # serves raw bytes; taking them as conditioned would change the dump.
                raise ConditioningNotApplied(
                    f"the entropy server did not apply {conditioning!r} (it reported "
                    f"{applied!r}); refusing the bytes"
                )
        return decode_reply(reply)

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
    sleep: Callable[[float], None] = time.sleep,
    progress: Callable[[str], None] = print,
) -> dict[str, object]:
    """Append whole requests to ``out`` until it holds ``total`` bytes; returns the summary.

    ``conditioning`` is the canonical string ``fetch`` was built to ask for.
    It is recorded in ``<out>.conditioning`` before the first byte is written,
    and a file holding bytes of another kind is not continued. A file without
    the record was written before conditioning existed, so it holds raw bytes.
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
    if have:
        written = record.read_text(encoding="utf-8").strip() if record.exists() else RAW
        if written != conditioning:
            raise SystemExit(
                f"error: {out} holds bytes read as {written!r}, not {conditioning!r}; "
                "continue it with the same conditioning, or write to another --out"
            )
        progress(f"continuing {out} at {have:,} of {total:,} bytes")
    record.write_text(conditioning + "\n", encoding="utf-8", newline="\n")
    started = datetime.now(UTC)
    devices: set[str] = set()
    requests = 0
    last_report = time.monotonic()
    with out.open("ab") as fh:
        while have < total:
            for attempt in range(MAX_RETRIES + 1):
                try:
                    data, device = fetch(request_bytes)
                    break
                except ConditioningNotApplied as err:  # not a transient failure: no retry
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
            fh.write(data)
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
        "--request-bytes",
        type=int,
        default=REQUEST_BYTES,
        help="bytes per request; keep the default, it is what the sampler draws per token",
    )
    parser.add_argument(
        "--raw",
        action="store_true",
        help="dump the device's own bytes instead of the AES-conditioned bytes the quantum arm reads",
    )
    parser.add_argument("--env-file", type=Path, default=DEFAULT_ENV_FILE)
    parser.add_argument("--address", help="server address (default: from the environment file)")
    parser.add_argument("--timeout", type=float, default=30.0, help="seconds per request")
    args = parser.parse_args(argv)
    if args.bytes <= 0 or args.request_bytes <= 0:
        raise SystemExit("error: --bytes and --request-bytes must be positive")
    try:
        env = read_env_file(args.env_file)
    except OSError as err:
        raise SystemExit(f"error: cannot read {args.env_file}: {err.strerror}") from err
    api_key = env.get("QR_GRPC_API_KEY", "")
    if not api_key or api_key.startswith("CHANGEME"):
        raise SystemExit(f"error: {args.env_file} has no QR_GRPC_API_KEY")
    address = args.address or env.get("QR_GRPC_SERVER_ADDRESS") or DEFAULT_ADDRESS
    conditioning = RAW if args.raw else AES
    print(
        f"entropy server: {address}; request size {args.request_bytes:,} bytes; "
        f"conditioning {conditioning}"
    )
    dump(
        grpc_fetch(address, api_key, args.timeout, conditioning),
        args.out,
        args.bytes,
        request_bytes=args.request_bytes,
        conditioning=conditioning,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
