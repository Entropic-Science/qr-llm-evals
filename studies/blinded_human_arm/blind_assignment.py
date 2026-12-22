#!/usr/bin/env python3
"""Blind assignment and blinding-integrity audit for the human-arm study.

Three commands:

- ``generate`` — build the counterbalanced session→arm schedule. Emits a
  private ``schedule.jsonl`` (never shown to participants), a ``commitment
  .json`` whose HMAC-SHA256 digest is published in the pre-registration, and a
  private key file. The commitment binds the schedule before recruitment
  opens, so an arm cannot be re-labelled after the fact.
- ``verify`` — re-open the commitment with the key and check the schedule is
  byte-identical to what was committed.
- ``audit`` — compare the schedule against a served-session log (one JSON
  object per line with ``session_id``, ``served_arm`` and ``entropy_source``
  read from the qr-sampler entropy status / token log, per CHAT_SURFACE.md)
  and fail on any mismatch, reuse or drift. This is the human-arm analogue of
  the entropy-lane integrity card: the blinding is an audited fact.

Stdlib only; run ``--selftest`` for a synthetic end-to-end check. Layer 0.
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import secrets
import sys
from pathlib import Path
from typing import Any

ARMS = ("qrng", "prng")
#: Per-session PRNG control seeds are drawn fresh (unlike the harness's
#: same-route controls, a fixed seed would make every PRNG session with the
#: same prompt byte-identical, which a comparing participant could exploit);
#: the arm still differs only in the source of the bytes.
CONTROL_SEED_RANGE = (1, 2**31)


def _canonical(schedule: list[dict[str, Any]]) -> bytes:
    return "\n".join(
        json.dumps(row, sort_keys=True, separators=(",", ":")) for row in schedule
    ).encode("utf-8")


def _digest(key: bytes, payload: bytes) -> str:
    return hmac.new(key, payload, hashlib.sha256).hexdigest()


def generate(n_sessions: int, block: int = 4) -> tuple[bytes, list[dict[str, Any]]]:
    """Alternating-block randomization: each block of ``block`` sessions holds
    an equal mix of arms, order shuffled per block. ``n_sessions`` must be a
    multiple of ``2 * block`` divided evenly by arm count; keep it simple and
    require a multiple of ``block`` with even arms."""
    if n_sessions <= 0 or n_sessions % block != 0:
        raise SystemExit(f"n_sessions must be a positive multiple of {block}")
    key = secrets.token_bytes(32)
    master = secrets.token_hex(16)
    rng = secrets.SystemRandom()
    schedule: list[dict[str, Any]] = []
    for block_start in range(0, n_sessions, block):
        mix = [ARMS[i % len(ARMS)] for i in range(block)]
        rng.shuffle(mix)
        for offset, arm in enumerate(mix):
            session_id = f"s{block_start + offset + 1:04d}"
            row: dict[str, Any] = {
                "session_id": session_id,
                "arm": arm,
                "master": master,
            }
            if arm == "prng":
                row["control_seed"] = rng.randrange(*CONTROL_SEED_RANGE)
            schedule.append(row)
    return key, schedule


def write_outputs(outdir: Path, key: bytes, schedule: list[dict[str, Any]]) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    payload = _canonical(schedule)
    (outdir / "schedule.jsonl").write_text(
        payload.decode("utf-8") + "\n", encoding="utf-8"
    )
    commitment = {
        "algorithm": "HMAC-SHA256",
        "digest": _digest(key, payload),
        "n_sessions": len(schedule),
        "arms": list(ARMS),
        "note": "publish this file; reveal the key only at analysis time",
    }
    (outdir / "commitment.json").write_text(
        json.dumps(commitment, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (outdir / "commitment.key").write_bytes(key)
    print(
        f"wrote schedule ({len(schedule)} sessions), commitment "
        f"{commitment['digest'][:16]}… and key to {outdir}"
    )


def verify(outdir: Path) -> None:
    key = (outdir / "commitment.key").read_bytes()
    commitment = json.loads((outdir / "commitment.json").read_text(encoding="utf-8"))
    schedule = [
        json.loads(line)
        for line in (outdir / "schedule.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    digest = _digest(key, _canonical(schedule))
    if not hmac.compare_digest(digest, commitment["digest"]):
        raise SystemExit("AUDIT FAIL: schedule does not match the published commitment")
    print(f"AUDIT OK: schedule matches commitment {digest[:16]}…")


def audit(outdir: Path, served_log: Path) -> None:
    schedule = {
        json.loads(line)["session_id"]: json.loads(line)
        for line in (outdir / "schedule.jsonl").read_text(encoding="utf-8").splitlines()
    }
    problems: list[str] = []
    seen: set[str] = set()
    for line in served_log.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        sid = row["session_id"]
        planned = schedule.get(sid)
        if planned is None:
            problems.append(f"{sid}: served session not in the schedule")
            continue
        if sid in seen:
            problems.append(f"{sid}: session served twice (assignment reuse)")
        seen.add(sid)
        if row.get("served_arm") != planned["arm"]:
            problems.append(
                f"{sid}: served {row.get('served_arm')!r}, scheduled {planned['arm']!r}"
            )
        if row.get("entropy_source") is None:
            problems.append(f"{sid}: no entropy_source recorded (unauditable arm)")
    missing = set(schedule) - seen
    if missing:
        print(f"note: {len(missing)} scheduled sessions not yet served")
    if problems:
        for p in problems:
            print(f"AUDIT FAIL: {p}")
        raise SystemExit(1)
    print(f"AUDIT OK: {len(seen)} served sessions, blinding integrity held")


def selftest() -> None:
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        out = Path(td)
        key, schedule = generate(12)
        write_outputs(out, key, schedule)
        verify(out)
        # a faithful served log
        served = []
        for row in schedule:
            entry = {"session_id": row["session_id"], "served_arm": row["arm"]}
            entry["entropy_source"] = (
                "mobius-qrng" if row["arm"] == "qrng" else f"prng-seed-{row['control_seed']}"
            )
            served.append(entry)
        log = out / "served.jsonl"
        log.write_text(
            "\n".join(json.dumps(e) for e in served) + "\n", encoding="utf-8"
        )
        audit(out, log)
        # tamper: one relabelled arm must be caught
        planned = schedule[0]["arm"]
        served[0]["served_arm"] = "prng" if planned == "qrng" else "qrng"
        log.write_text(
            "\n".join(json.dumps(e) for e in served) + "\n", encoding="utf-8"
        )
        try:
            audit(out, log)
        except SystemExit as exc:
            assert exc.code == 1
            print("SELFTEST OK: relabelling is detected")
            return
        raise SystemExit("SELFTEST FAIL: relabelling went undetected")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--selftest", action="store_true")
    sub = parser.add_subparsers(dest="cmd")
    gen = sub.add_parser("generate")
    gen.add_argument("--sessions", type=int, required=True)
    gen.add_argument("--block", type=int, default=4)
    gen.add_argument("--outdir", type=Path, required=True)
    ver = sub.add_parser("verify")
    ver.add_argument("--outdir", type=Path, required=True)
    aud = sub.add_parser("audit")
    aud.add_argument("--outdir", type=Path, required=True)
    aud.add_argument("--served-log", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.selftest:
        selftest()
        return
    if args.cmd == "generate":
        key, schedule = generate(args.sessions, args.block)
        write_outputs(args.outdir, key, schedule)
    elif args.cmd == "verify":
        verify(args.outdir)
    elif args.cmd == "audit":
        audit(args.outdir, args.served_log)
    else:
        parser.print_help()
        raise SystemExit(2)


if __name__ == "__main__":
    main()
