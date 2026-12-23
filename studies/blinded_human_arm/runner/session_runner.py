"""Session runner for the blinded QRNG/PRNG human arm (studies/blinded_human_arm).

Reads the committed schedule produced by ``blind_assignment.py``, serves one
session against the endpoint matching the scheduled arm, and appends the
served-log line ``blind_assignment.py audit`` expects — with ``entropy_source``
aggregated from the per-request provenance headers the serving API returns
(qr-llm-api stamps ``X-QR-*`` per request), never from a process-wide health
snapshot. If per-request provenance disagrees within a session the runner
records the disagreeing set (as ``entropy_source: null`` plus
``provenance_disagreement``) so the audit fails the session instead of
papering over source drift.

Stdlib-only. Two serving modes:

- interactive (default): the participant's turns are typed at the terminal;
- scripted: ``--transcript FILE`` supplies the participant turns (one JSON
  string per line) — used for piloting, reproducible demos and ``--selftest``.

Usage:
    python session_runner.py serve --outdir OUT --session-id SID \
        --endpoint-qrng URL --endpoint-prng URL [--transcript T] \
        [--model M] [--api-key K] [--prompts prompts.json]
    python session_runner.py questionnaire --outdir OUT --session-id SID
    python session_runner.py --selftest
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import threading
import time
import urllib.request
from collections.abc import Iterator
from pathlib import Path
from typing import Any

QR_SOURCE_HEADER = "X-QR-SOURCE"  # per-request entropy provenance (qr-llm-api)


# ---------------------------------------------------------------- clients


class ChatClient:
    """Minimal OpenAI-compatible chat-completions client (stdlib only)."""

    def __init__(self, base_url: str, model: str, api_key: str | None) -> None:
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model = model
        self.api_key = api_key

    def complete(self, messages: list[dict[str, str]], seed: int | None) -> tuple[str, str | None]:
        body: dict[str, Any] = {"model": self.model, "messages": messages}
        if seed is not None:
            # qr-sampler PRNG control mode: the seed rides as a vLLM xarg so
            # the same conditioning pipeline runs, only the byte source is
            # the scheduled control seed.
            body["llm_xargs"] = {"seed": seed}
        data = json.dumps(body).encode("utf-8")
        req = urllib.request.Request(
            self.url,
            data=data,
            headers={
                "Content-Type": "application/json",
                **({"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}),
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
            source = resp.headers.get(QR_SOURCE_HEADER)
        text = payload["choices"][0]["message"]["content"]
        return text, source


def turn_inputs(transcript: Path | None) -> Iterator[str]:
    if transcript is not None:
        for line in transcript.read_text(encoding="utf-8").splitlines():
            if line.strip():
                yield json.loads(line)
        return
    while True:
        try:
            line = input("you> ")
        except EOFError:
            return
        if line.strip() in {"/done", "/quit"}:
            return
        if line.strip():
            yield line


# ---------------------------------------------------------------- serve


def serve(args: argparse.Namespace) -> None:
    outdir = Path(args.outdir)
    schedule = {
        json.loads(line)["session_id"]: json.loads(line)
        for line in (outdir / "schedule.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    planned = schedule.get(args.session_id)
    if planned is None:
        raise SystemExit(f"session {args.session_id!r} is not in the committed schedule")
    served_log = outdir / "served_log.jsonl"
    if served_log.exists() and args.session_id in served_log.read_text(encoding="utf-8"):
        raise SystemExit(f"session {args.session_id} already served (assignment reuse is a no-go)")

    arm = planned["arm"]
    base = args.endpoint_qrng if arm == "qrng" else args.endpoint_prng
    client = ChatClient(base, args.model, args.api_key)
    messages: list[dict[str, str]] = [{"role": "system", "content": args.system_prompt}]
    first_prompt = json.loads(Path(args.prompts).read_text(encoding="utf-8"))[0]
    messages.append({"role": "user", "content": first_prompt})

    seed = planned.get("control_seed") if arm == "prng" else None
    sources: list[str | None] = []
    requests_log: list[dict[str, Any]] = []
    turns = 0
    for user_text in turn_inputs(Path(args.transcript) if args.transcript else None):
        messages.append({"role": "user", "content": user_text})
        reply, source = client.complete(messages, seed)
        sources.append(source)
        messages.append({"role": "assistant", "content": reply})
        turns += 1
        requests_log.append(
            {
                "turn": turns,
                "prompt_sha256": hashlib.sha256(user_text.encode("utf-8")).hexdigest(),
                "reply_sha256": hashlib.sha256(reply.encode("utf-8")).hexdigest(),
                "entropy_source": source,
                "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
        )
        print(f"assistant> {reply}")

    distinct = {s for s in sources if s is not None}
    disagreement = None
    if len(distinct) <= 1 and None not in sources and sources:
        entropy_source: Any = distinct.pop()
    elif not sources:
        raise SystemExit("session served zero turns; nothing to record")
    else:
        # Per-request provenance disagrees (or is missing): record the set and
        # let the audit fail this session rather than pick one.
        entropy_source = None
        disagreement = sorted({str(s) for s in sources})

    line = {
        "session_id": planned["session_id"],
        "served_arm": arm,
        "participant": planned["participant"],
        "period": planned["period"],
        "entropy_source": entropy_source,
        "turns": turns,
        "requests": requests_log,
    }
    if disagreement is not None:
        line["provenance_disagreement"] = disagreement
    with served_log.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(line) + "\n")
    print(f"recorded session {planned['session_id']} ({turns} turns) -> {served_log}")


# ---------------------------------------------------------------- questionnaire


def questionnaire(args: argparse.Namespace) -> None:
    outdir = Path(args.outdir)
    schedule = {
        json.loads(line)["session_id"]: json.loads(line)
        for line in (outdir / "schedule.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    planned = schedule.get(args.session_id)
    if planned is None:
        raise SystemExit(f"session {args.session_id!r} is not in the committed schedule")
    yaml_path = Path(__file__).resolve().parents[1] / "questionnaire.yaml"
    spec = yaml_path.read_text(encoding="utf-8")
    items = re.findall(
        r"- id: (\w+)\n\s+kind: (\w+)(.*?)(?=\n  - id:|\nmanipulation|\nattention|\Z)", spec, re.S
    )
    items += re.findall(r"- id: (\w+)\n\s+kind: (\w+)", spec[spec.index("manipulation_checks") :])

    answers: dict[str, Any] = {}
    for item_id, kind, body in items:
        text = re.search(r"text: >?\n?\s*(.+)", body)
        print(f"\n[{item_id}] {text.group(1).strip() if text else item_id}")
        if kind == "likert":
            while True:
                raw = input("1-7> ")
                if raw.strip().isdigit() and 1 <= int(raw) <= 7:
                    answers[item_id] = int(raw)
                    break
                print("enter an integer 1-7")
        else:
            answers[item_id] = input("answer> ").strip()
        if "reverse: true" in body:
            answers.setdefault("_reverse_scored", []).append(item_id)

    record = {
        "session_id": planned["session_id"],
        "participant": planned["participant"],
        "period": planned["period"],
        "instrument_version": re.search(r"instrument_version: (\S+)", spec).group(1),
        "answers": answers,
        "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    with (outdir / "questionnaires.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")
    print(f"recorded questionnaire for {planned['session_id']}")


# ---------------------------------------------------------------- selftest


def selftest() -> None:
    """Stub the serving API, run one crossover cohort end to end, audit it."""
    import tempfile

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    import blind_assignment

    class StubApi(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            n = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(n))
            xargs = body.get("llm_xargs") or {}
            source = f"prng-seed-{xargs['seed']}" if "seed" in xargs else "qrng-card-7"
            payload = json.dumps(
                {"choices": [{"message": {"role": "assistant", "content": f"reply({source})"}}]}
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header(QR_SOURCE_HEADER, source)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *a: Any) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), StubApi)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}/v1"

    with tempfile.TemporaryDirectory() as tmp:
        outdir = Path(tmp)
        key, schedule = blind_assignment.generate(2)
        blind_assignment.write_outputs(outdir, key, schedule)
        prompts = outdir / "prompts.json"
        prompts.write_text(json.dumps(["opening topic"]), encoding="utf-8")
        transcript = outdir / "transcript.jsonl"
        transcript.write_text(
            "".join(json.dumps(f"participant turn {i}") + "\n" for i in range(3)), encoding="utf-8"
        )

        serve_args = argparse.Namespace(
            outdir=str(outdir),
            endpoint_qrng=base,
            endpoint_prng=base,
            model="stub",
            api_key=None,
            prompts=str(prompts),
            transcript=str(transcript),
            system_prompt="You are the study assistant.",
        )
        for row in schedule:
            serve_args.session_id = row["session_id"]
            serve(serve_args)

        served = outdir / "served_log.jsonl"
        blind_assignment.audit(outdir, served)

        # tamper: relabel one served arm — audit must fail
        lines = served.read_text(encoding="utf-8").splitlines()
        row = json.loads(lines[0])
        row["served_arm"] = "qrng" if row["served_arm"] == "prng" else "prng"
        lines[0] = json.dumps(row)
        tampered = outdir / "served_log.tampered.jsonl"
        tampered.write_text("\n".join(lines) + "\n", encoding="utf-8")
        try:
            blind_assignment.audit(outdir, tampered)
        except SystemExit as exc:
            if exc.code == 1:
                print("SELFTEST PASS: honest run audits OK; relabelled run caught")
                return
        raise SystemExit("SELFTEST FAIL: tamper was not caught")


# ---------------------------------------------------------------- main


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--selftest", action="store_true")
    sub = parser.add_subparsers(dest="cmd")

    p_serve = sub.add_parser("serve", help="serve one scheduled session")
    p_serve.add_argument("--outdir", required=True, help="dir with schedule.jsonl")
    p_serve.add_argument("--session-id", required=True)
    p_serve.add_argument("--endpoint-qrng", required=True)
    p_serve.add_argument("--endpoint-prng", required=True)
    p_serve.add_argument("--model", default="qr-llm")
    p_serve.add_argument("--api-key")
    p_serve.add_argument("--prompts", default=str(Path(__file__).parent / "prompts.example.json"))
    p_serve.add_argument("--system-prompt", default="You are the study assistant.")
    p_serve.add_argument("--transcript", help="scripted participant turns (JSON string per line)")

    p_q = sub.add_parser("questionnaire", help="capture the per-session questionnaire")
    p_q.add_argument("--outdir", required=True)
    p_q.add_argument("--session-id", required=True)

    args = parser.parse_args(argv)
    if args.selftest:
        selftest()
    elif args.cmd == "serve":
        serve(args)
    elif args.cmd == "questionnaire":
        questionnaire(args)
    else:
        parser.print_help()
        raise SystemExit(2)


if __name__ == "__main__":
    main()
