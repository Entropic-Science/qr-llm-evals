#!/usr/bin/env python3
"""Blind assignment and blinding-integrity audit for the human-arm study.

Three commands:

- ``generate`` — build the within-participant crossover schedule. Each
  participant gets exactly one QRNG and one PRNG session (periods 1 and 2);
  the QRNG→PRNG and PRNG→QRNG orders are counterbalanced exactly and assigned
  to participants at random. Rows record ``participant`` and ``period`` so the
  crossover is auditable, not just hoped for. Emits a private
  ``schedule.jsonl`` (never shown to participants), a ``commitment.json``
  whose HMAC-SHA256 digest is published in the pre-registration, and a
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


def generate(n_pairs: int) -> tuple[bytes, list[dict[str, Any]]]:
    """Within-participant crossover: one QRNG + one PRNG session per
    participant, orders counterbalanced exactly (differ by <=1 when
    ``n_pairs`` is odd) and assigned to participants at random.

    A plain per-block shuffle does NOT guarantee the registered crossover:
    a block like ``qrng, qrng, prng, prng`` would give one participant two
    sessions of the same arm. Here the participant/period structure is
    enforced by construction and recorded in the schedule.
    """
    if not isinstance(n_pairs, int) or n_pairs <= 0:
        raise SystemExit("--pairs must be a positive integer")
    key = secrets.token_bytes(32)
    master = secrets.token_hex(16)
    rng = secrets.SystemRandom()
    orders: list[list[str]] = [["qrng", "prng"]] * (n_pairs // 2) + [["prng", "qrng"]] * (
        n_pairs - n_pairs // 2
    )
    rng.shuffle(orders)
    schedule: list[dict[str, Any]] = []
    for p_idx, order in enumerate(orders):
        participant = f"p{p_idx + 1:04d}"
        for period, arm in enumerate(order, start=1):
            row: dict[str, Any] = {
                "session_id": f"s{p_idx * 2 + period:04d}",
                "arm": arm,
                "participant": participant,
                "period": period,
                "master": master,
            }
            if arm == "prng":
                row["control_seed"] = rng.randrange(*CONTROL_SEED_RANGE)
            schedule.append(row)
    return key, schedule


def write_outputs(outdir: Path, key: bytes, schedule: list[dict[str, Any]]) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    payload = _canonical(schedule)
    (outdir / "schedule.jsonl").write_text(payload.decode("utf-8") + "\n", encoding="utf-8")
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
        for field in ("participant", "period"):
            if field in row and row[field] != planned[field]:
                problems.append(f"{sid}: {field} {row[field]!r}, scheduled {planned[field]!r}")
        src = row.get("entropy_source")
        if not src:
            problems.append(f"{sid}: no entropy_source recorded (unauditable arm)")
        elif planned["arm"] == "prng":
            expected = f"prng-seed-{planned.get('control_seed')}"
            if src != expected:
                problems.append(
                    f"{sid}: PRNG arm served from {src!r}, scheduled control "
                    f"seed was {planned.get('control_seed')!r} (source drift)"
                )
        else:
            if str(src).startswith("prng"):
                problems.append(
                    f"{sid}: QRNG arm served from {src!r} — a PRNG source "
                    "cannot satisfy the QRNG arm (source drift)"
                )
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

    def write_log(log: Path, rows: list[dict[str, Any]]) -> None:
        log.write_text("\n".join(json.dumps(e) for e in rows) + "\n", encoding="utf-8")

    with tempfile.TemporaryDirectory() as td:
        out = Path(td)
        key, schedule = generate(6)
        write_outputs(out, key, schedule)
        verify(out)
        # structural check: the registered crossover actually holds
        for row in schedule:
            pair = [r for r in schedule if r["participant"] == row["participant"]]
            assert len(pair) == 2 and {r["arm"] for r in pair} == set(ARMS), (
                "SELFTEST FAIL: participant did not get exactly one session per arm"
            )
        orders = {
            tuple(
                r["arm"]
                for r in sorted(
                    (x for x in schedule if x["participant"] == p), key=lambda x: x["period"]
                )
            )
            for p in {r["participant"] for r in schedule}
        }
        assert orders == {("qrng", "prng"), ("prng", "qrng")}, (
            "SELFTEST FAIL: orders not counterbalanced"
        )
        # a faithful served log
        served = []
        for row in schedule:
            served.append(
                {
                    "session_id": row["session_id"],
                    "served_arm": row["arm"],
                    "participant": row["participant"],
                    "period": row["period"],
                    "entropy_source": (
                        "mobius-qrng"
                        if row["arm"] == "qrng"
                        else f"prng-seed-{row['control_seed']}"
                    ),
                }
            )
        log = out / "served.jsonl"
        write_log(log, served)
        audit(out, log)

        # tamper scenarios: each must make audit fail
        import copy

        def _relabel(rows, sched):
            rows[0]["served_arm"] = "prng" if sched[0]["arm"] == "qrng" else "qrng"

        def _qrng_from_prng(rows, sched):
            idx = next(i for i, row in enumerate(sched) if row["arm"] == "qrng")
            rows[idx]["entropy_source"] = "prng-seed-1"

        def _wrong_seed(rows, sched):
            for r in rows:
                if r["served_arm"] == "prng":
                    r["entropy_source"] = "prng-seed-999999"

        scenarios = {
            "relabelled arm": _relabel,
            "qrng arm served from a PRNG source": _qrng_from_prng,
            "PRNG arm served from the wrong seed": _wrong_seed,
        }
        caught = []
        for name, tamper in scenarios.items():
            rows = copy.deepcopy(served)
            tamper(rows, schedule)
            write_log(log, rows)
            try:
                audit(out, log)
            except SystemExit as exc:
                assert exc.code == 1
                caught.append(name)
        if len(caught) != len(scenarios):
            raise SystemExit(f"SELFTEST FAIL: undetected tamper(s): {set(scenarios) - set(caught)}")
        print(f"SELFTEST OK: {len(caught)} tamper scenarios detected ({', '.join(caught)})")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--selftest", action="store_true")
    sub = parser.add_subparsers(dest="cmd")
    gen = sub.add_parser("generate")
    gen.add_argument(
        "--pairs",
        type=int,
        required=True,
        help="participant-pairs: each participant gets one QRNG and one PRNG session (crossover)",
    )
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
        key, schedule = generate(args.pairs)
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
