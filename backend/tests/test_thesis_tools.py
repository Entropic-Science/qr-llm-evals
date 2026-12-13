"""The thesis study's operator tools: the device byte dump, the registration
text and the decision figures. No entropy server, no engine, no network.
"""

from __future__ import annotations

import hashlib
import json
import math
import struct
import sys
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest
import yaml

from qr_llm_evals.cards import REPO_ROOT, load_cards
from qr_llm_evals.models.envelope import POPULATION_MEAN, UNIFORM_BYTE_STD, attempt_request_id
from qr_llm_evals.readiness import gate
from qr_llm_evals.readiness.check import ReadinessConfig, run_readiness
from qr_llm_evals.runner.tasks import load_task_module
from qr_llm_evals.tier0.acquire import SUPPORTED_LOG_VERSIONS, engine_log_path

STUDY_DIR = REPO_ROOT / "studies" / "thesis_prompt_or_physics"
#: The thesis template with the raw path (shelved 2026-12-12): the harness still runs a
#: study file with raw arms, so the two-path logic is tested on this copy.
TWO_PATHS = Path(__file__).resolve().parent / "fixtures" / "thesis_study_two_paths.yaml"
sys.path.insert(0, str(STUDY_DIR))

import thesis_device_check  # noqa: E402
import thesis_device_dump as dump  # noqa: E402
import thesis_figures  # noqa: E402
import thesis_report  # noqa: E402

BLOCK = dump.REQUEST_BYTES


def test_the_device_check_compares_with_the_byte_the_harness_pins() -> None:
    """The script stands alone (it runs on the box without the package), so it
    repeats the amplifier's reference: the same digits as the pin every arm sends."""
    assert thesis_device_check.POPULATION_STD == UNIFORM_BYTE_STD
    assert thesis_device_check.POPULATION_MEAN == POPULATION_MEAN


def _philox_fetch(seed: int = 42) -> tuple[dump.Fetch, list[int]]:
    """A fair "device": block k is Philox(seed, k), the seeded lane's generator."""
    calls: list[int] = []

    def fetch(n: int) -> tuple[bytes, str]:
        k = len(calls)
        calls.append(n)
        generator = np.random.Generator(np.random.Philox(key=seed, counter=[0, 0, 0, k]))
        return generator.bytes(n), "dragonfly-0"

    return fetch, calls


# ── the wire format ──────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("n", "wire"),
    [(1, b"\x08\x01"), (127, b"\x08\x7f"), (128, b"\x08\x80\x01"), (10_000, b"\x08\x90\x4e")],
)
def test_request_is_field_one_as_a_varint(n: int, wire: bytes) -> None:
    assert dump.encode_request(n) == wire


def test_reply_decoding_takes_the_bytes_and_the_device_and_skips_the_rest() -> None:
    payload = bytes(range(256)) * 2
    reply = (
        b"\x0a" + dump._varint(len(payload)) + payload  # field 1: data
        + b"\x10\x07"  # field 2: sequence id (varint), skipped
        + b"\x18\xd2\x85\xd8\xcc\x04"  # field 3: timestamp (varint), skipped
        + b"\x22\x0bdragonfly-0"  # field 4: device id
        + b"\x2d\x01\x02\x03\x04"  # an unknown fixed32 field, skipped
    )  # fmt: skip
    assert dump.decode_reply(reply) == (payload, "dragonfly-0")
    assert dump.decode_reply(b"") == (b"", "")


def test_the_request_carries_the_draw_context_only_when_asked() -> None:
    # nothing asked: the request an older client sends, byte for byte
    assert dump.encode_request(4_800) == b"\x08\xc0\x25"
    wire = dump.encode_request(
        4_800, request_class="research", reference="sliding", device="dragonfly-1"
    )
    assert wire == (
        b"\x08\xc0\x25"
        + b"\x3a\x08research"  # field 7: request class
        + b"\x42\x07sliding"  # field 8: reference
        + b"\x4a\x0bdragonfly-1"  # field 9: the card pin
    )


def test_the_reference_fields_are_read_from_the_reply() -> None:
    reply = (
        b"\x0a\x02ab"
        + b"\x22\x0bdragonfly-0"
        + b"\x3a\x07sliding"  # field 7: reference applied
        + b"\x49" + struct.pack("<d", 127.43)  # field 9: mean applied
        + b"\x51" + struct.pack("<d", 0.6)  # field 10: standard error applied
        + b"\x59" + struct.pack("<d", -0.5)  # field 11: z frozen
        + b"\x68\x01"  # field 13: has sliding
        + b"\x78\x80\x20"  # field 15: window draws (4,096)
    )  # fmt: skip
    assert dump.decode_reply(reply) == (b"ab", "dragonfly-0")
    fields = dump.decode_reference(reply)
    assert fields["ref_applied"] == "sliding" and fields["ref_mean"] == 127.43
    assert fields["ref_se"] == 0.6 and fields["z_frozen"] == -0.5 and fields["has_sliding"]
    assert fields["ref_window_draws"] == 4096 and fields["z_sliding"] == 0.0


def test_a_referenced_raw_draw_must_be_confirmed() -> None:
    assert dump.reference_problem("ideal", "") is None
    assert dump.reference_problem("", "") is None
    assert dump.reference_problem("frozen", "frozen") is None
    assert dump.reference_problem("sliding", "sliding") is None
    assert dump.reference_problem("sliding", "frozen") is None  # the cold start
    assert "applied no reference" in str(dump.reference_problem("sliding", ""))
    assert "not 'frozen'" in str(dump.reference_problem("frozen", "sliding"))


def test_env_file_is_read_without_printing_the_key(tmp_path: Path) -> None:
    env = tmp_path / "qr-server.env"
    env.write_text(
        "# comment\n\nQR_GRPC_SERVER_ADDRESS=unix:///run/qbert0g/qbert0g.sock\n"
        'QR_GRPC_API_KEY="k-0123"\nNOT_A_PAIR\n',
        encoding="utf-8",
    )
    values = dump.read_env_file(env)
    assert values["QR_GRPC_SERVER_ADDRESS"] == "unix:///run/qbert0g/qbert0g.sock"
    assert values["QR_GRPC_API_KEY"] == "k-0123" and "NOT_A_PAIR" not in values


# ── the dump ─────────────────────────────────────────────────────────────────


def test_dump_writes_whole_requests_and_can_be_continued(tmp_path: Path) -> None:
    out = tmp_path / "device" / "device.bin"
    fetch, calls = _philox_fetch()
    lines: list[str] = []
    dump.dump(fetch, out, 3 * BLOCK, progress=lines.append)
    assert out.stat().st_size == 3 * BLOCK and calls == [BLOCK] * 3

    # a later run with a larger target carries on from where the file ends
    summary = dump.dump(fetch, out, 5 * BLOCK, progress=lines.append)
    assert out.stat().st_size == 5 * BLOCK and len(calls) == 5
    assert any("continuing" in line for line in lines)
    assert summary["bytes"] == 5 * BLOCK and summary["requests_this_run"] == 2
    assert summary["sha256"] == hashlib.sha256(out.read_bytes()).hexdigest()
    assert summary["device_ids_this_run"] == ["dragonfly-0"]
    saved = json.loads((tmp_path / "device" / "device.bin.json").read_text(encoding="utf-8"))
    assert saved == summary
    # the file is exactly the blocks, in order
    expected, _ = _philox_fetch()
    assert out.read_bytes() == b"".join(expected(BLOCK)[0] for _ in range(5))


def test_dump_refuses_a_file_it_did_not_write_and_bad_sizes(tmp_path: Path) -> None:
    fetch, _calls = _philox_fetch()
    odd = tmp_path / "odd.bin"
    odd.write_bytes(b"x" * 123)
    with pytest.raises(SystemExit, match="not a whole number"):
        dump.dump(fetch, odd, BLOCK, progress=lambda _line: None)
    assert odd.read_bytes() == b"x" * 123, "the file is left as it was"
    with pytest.raises(SystemExit, match="multiple of the request size"):
        dump.dump(fetch, tmp_path / "new.bin", BLOCK + 1, progress=lambda _line: None)
    full = tmp_path / "full.bin"
    dump.dump(fetch, full, 2 * BLOCK, progress=lambda _line: None)
    with pytest.raises(SystemExit, match="more than --bytes"):
        dump.dump(fetch, full, BLOCK, progress=lambda _line: None)


def test_dump_retries_then_stops_with_what_it_has(tmp_path: Path) -> None:
    good, _calls = _philox_fetch()
    attempts = 0

    def flaky(n: int) -> tuple[bytes, str]:
        nonlocal attempts
        attempts += 1
        if attempts in (2, 3):  # the second block fails twice, then works
            raise ConnectionError("server busy")
        return good(n)

    out = tmp_path / "flaky.bin"
    waits: list[float] = []
    dump.dump(flaky, out, 2 * BLOCK, sleep=waits.append, progress=lambda _line: None)
    assert out.stat().st_size == 2 * BLOCK and waits == [1.0, 2.0]

    def dead(n: int) -> tuple[bytes, str]:
        raise ConnectionError("gone")

    with pytest.raises(SystemExit, match="run again to continue"):
        dump.dump(dead, out, 3 * BLOCK, sleep=lambda _s: None, progress=lambda _line: None)
    assert out.stat().st_size == 2 * BLOCK, "nothing partial was appended"

    def short(n: int) -> tuple[bytes, str]:
        return b"\x00" * (n - 1), "dragonfly-0"

    with pytest.raises(SystemExit, match="the server sent"):
        dump.dump(short, out, 3 * BLOCK, progress=lambda _line: None)
    assert out.stat().st_size == 2 * BLOCK


def test_a_dump_feeds_the_device_check(tmp_path: Path) -> None:
    out = tmp_path / "device.bin"
    fetch, _calls = _philox_fetch()
    dump.dump(fetch, out, 400 * BLOCK, progress=lambda _line: None)
    report = thesis_device_check.characterise(
        thesis_device_check.blocks_from_file(out, BLOCK, None)
    )
    # a fair generator: byte mean near 127.5, as the check reports it
    text = json.dumps(report, default=str)
    assert "127." in text and 400 in _numbers(report)


def _numbers(value: Any) -> set[float]:
    found: set[float] = set()
    if isinstance(value, dict):
        for item in value.values():
            found |= _numbers(item)
    elif isinstance(value, list | tuple):
        for item in value:
            found |= _numbers(item)
    elif isinstance(value, int | float) and not isinstance(value, bool):
        found.add(float(value))
    return found


# ── the conditioning of the dump ─────────────────────────────────────────────


def test_the_aes_dump_asks_for_what_the_quantum_arm_reads() -> None:
    study = yaml.safe_load(TWO_PATHS.read_text(encoding="utf-8"))
    block = study["conditioning"]
    assert f"{block['mode']};{block['key']};{block['discard_bits']}" == dump.AES
    assert dump.conditioning_metadata(dump.AES) == (
        ("qr-conditioning", "aes128"),
        ("qr-conditioning-key", "00000000000000000000000000000000"),
        ("qr-conditioning-discard-bits", "80"),
    )
    assert dump.conditioning_metadata(dump.RAW) == ()
    # the study's draw: 4,800 bytes served from 800 blocks of 16 raw bytes, 6 kept of each
    assert dump.conditioning_of(study) == (dump.AES, BLOCK) and BLOCK == 4_800
    assert dump.raw_bytes_per_request(dump.AES, BLOCK) == 12_800
    assert dump.raw_bytes_per_request(dump.RAW, BLOCK) == BLOCK
    # a study without the block reads raw bytes in draws of 10,000
    assert dump.conditioning_of({"arms": []}) == (dump.RAW, 10_000)
    other = {"conditioning": {"mode": "aes128", "key": "AB" * 16, "discard_bits": 96}}
    assert dump.conditioning_of(other) == ("aes128;" + "ab" * 16 + ";96", 4_800)


def test_the_applied_conditioning_is_read_from_the_reply() -> None:
    assert dump.applied_conditioning(()) is None
    assert dump.applied_conditioning(None) is None
    metadata = (
        ("x-other", "1"),
        ("qr-conditioning-applied", b"aes128;00000000000000000000000000000000;80"),
    )
    assert dump.applied_conditioning(metadata) == dump.AES


def test_a_dump_records_its_conditioning_and_never_mixes_two(tmp_path: Path) -> None:
    fetch, calls = _philox_fetch()
    hashed = tmp_path / "device.bin"
    summary = dump.dump(
        fetch, hashed, 2 * BLOCK, conditioning=dump.AES, progress=lambda _line: None
    )
    assert (tmp_path / "device.bin.conditioning").read_text(encoding="utf-8") == dump.AES + "\n"
    assert summary["conditioning"] == dump.AES
    assert summary["raw_bytes_read_this_run"] == 2 * 12_800
    with pytest.raises(SystemExit, match="holds bytes read as"):
        dump.dump(fetch, hashed, 3 * BLOCK, progress=lambda _line: None)  # raw
    assert hashed.stat().st_size == 2 * BLOCK and len(calls) == 2

    # a file from before the record holds raw bytes: it continues raw, never conditioned
    old = tmp_path / "old.bin"
    old.write_bytes(b"\x00" * BLOCK)
    with pytest.raises(SystemExit, match="holds bytes read as 'raw'"):
        dump.dump(fetch, old, 2 * BLOCK, conditioning=dump.AES, progress=lambda _line: None)
    raw = dump.dump(fetch, old, 2 * BLOCK, progress=lambda _line: None)
    assert raw["conditioning"] == dump.RAW and raw["raw_bytes_read_this_run"] == BLOCK


def test_an_unconfirmed_conditioning_stops_the_dump_without_retrying(tmp_path: Path) -> None:
    good, _calls = _philox_fetch()
    served = 0

    def old_server(n: int) -> tuple[bytes, str]:
        nonlocal served
        served += 1
        if served == 2:
            raise dump.ConditioningNotApplied("the entropy server did not apply it")
        return good(n)

    out = tmp_path / "device.bin"
    waits: list[float] = []
    with pytest.raises(SystemExit, match="did not apply it; 4,800 bytes are saved"):
        dump.dump(
            old_server,
            out,
            3 * BLOCK,
            conditioning=dump.AES,
            sleep=waits.append,
            progress=lambda _line: None,
        )
    assert out.stat().st_size == BLOCK and waits == [] and served == 2


def test_a_pinned_dump_holds_one_card_and_stops_on_another(tmp_path: Path) -> None:
    fetch, calls = _philox_fetch()
    out = tmp_path / "dragonfly-0.bin"
    summary = dump.dump(
        fetch, out, 2 * BLOCK, conditioning=dump.AES, card="dragonfly-0", progress=lambda _l: None
    )
    assert summary["card"] == "dragonfly-0" and summary["request_class"] == "research"
    assert (tmp_path / "dragonfly-0.bin.card").read_text(encoding="utf-8") == "dragonfly-0\n"
    with pytest.raises(SystemExit, match="write each card to its own --out"):
        dump.dump(
            fetch, out, 3 * BLOCK, conditioning=dump.AES, card="dragonfly-1",
            progress=lambda _l: None,
        )  # fmt: skip

    # a reply from another source is not written
    other = tmp_path / "dragonfly-1.bin"
    with pytest.raises(SystemExit, match="not the pinned card 'dragonfly-1'"):
        dump.dump(fetch, other, 2 * BLOCK, card="dragonfly-1", progress=lambda _l: None)
    assert other.stat().st_size == 0 and len(calls) == 3


def test_a_raw_dump_keeps_each_draws_reference_and_the_check_uses_it(tmp_path: Path) -> None:
    good, _calls = _philox_fetch()
    se = thesis_device_check.POPULATION_STD / BLOCK**0.5

    def referenced(n: int) -> tuple[bytes, str, dict[str, Any]]:
        data, device = good(n)
        # a card whose mean sits 0.4 above the ideal, and a reference that knows it
        return data, device, {"ref_applied": "sliding", "ref_mean": 127.9, "ref_se": se}

    out = tmp_path / "raw.bin"
    dump.dump(referenced, out, 300 * BLOCK, reference="sliding", progress=lambda _l: None)
    lines = (tmp_path / "raw.bin.reference.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 300 and json.loads(lines[0])["ref_applied"] == "sliding"
    references = thesis_device_check.read_references(out)
    assert references is not None and references[0] == (127.9, se)
    ideal = thesis_device_check.characterise(thesis_device_check.blocks_from_file(out, BLOCK, None))
    against = thesis_device_check.characterise(
        thesis_device_check.blocks_from_file(out, BLOCK, None), references=references
    )
    assert ideal["u_against"] == "the ideal byte"
    assert against["u_against"] == "the reference applied to each draw"
    # the fair bytes sit 0.4 / se standard errors below the referenced mean
    assert against["u"]["mean_z"] == pytest.approx(ideal["u"]["mean_z"] - 0.4 / se, abs=1e-9)


def test_the_check_takes_one_card_and_the_two_checks_before_the_lock(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fetch, _calls = _philox_fetch()
    out = tmp_path / "card.bin"
    dump.dump(
        fetch, out, 300 * BLOCK, conditioning=dump.AES, card="dragonfly-0", progress=lambda _l: None
    )
    with pytest.raises(SystemExit, match="not 'dragonfly-1'"):
        thesis_device_check.main(["--bytes", str(out), "--card", "dragonfly-1"])
    fingerprint = tmp_path / "fingerprint.json"
    fingerprint.write_text(json.dumps({"schema": 2, "block_min_entropy_bits": 100.0}), "utf-8")
    report_file = tmp_path / "report.json"
    args = ["--bytes", str(out), "--card", "dragonfly-0", "--fingerprint", str(fingerprint)]
    assert thesis_device_check.main([*args, "--out", str(report_file)]) == 0
    capsys.readouterr()
    report = json.loads(report_file.read_text(encoding="utf-8"))
    assert report["card"] == "dragonfly-0" and report["conditioning"] == dump.AES
    assert report["block_size"] == 4_800
    r77 = report["r77"]
    h0 = r77["h0_on_aes_bytes"]
    assert h0["upper_bound"] == report["u"]["upper_bound"]
    assert h0["passed"] is (h0["upper_bound"] < 0.005)
    # half of 100 bits covers the 48 served
    assert r77["min_entropy"]["passed"] and r77["min_entropy"]["served_bits"] == 48


@pytest.mark.parametrize(
    ("bits", "needed", "passed"),
    [
        (128.0, 64, True),
        (96.0, 80, True),
        (90.0, 88, False),
        (80.0, 88, False),
        (14.0, None, False),
    ],
)
def test_half_the_min_entropy_names_the_discard_needed(
    bits: float, needed: int | None, passed: bool
) -> None:
    check = thesis_device_check.min_entropy_check({"block_min_entropy_bits": bits}, dump.AES)
    assert check["passed"] is passed and check["discard_bits_needed"] == needed
    assert check["half"] == bits / 2 and check["discard_bits"] == 80


# ── the registration text ────────────────────────────────────────────────────


def _lock(tmp_path: Path) -> tuple[Path, dict[str, str]]:
    lock = tmp_path / "registration"
    lock.mkdir()
    hashes = {
        key: hashlib.sha256(key.encode()).hexdigest() for key in thesis_report.REGISTRATION_KEYS
    }
    (lock / "hashes.json").write_text(json.dumps(hashes), encoding="utf-8")
    (lock / "config.json").write_text(
        json.dumps(
            {
                "title": "Prompt or Physics?",
                "authors": ["A. Author"],
                "contact": "a@example.invalid",
            }
        ),
        encoding="utf-8",
    )
    return lock, hashes


def test_register_writes_the_four_hashes_and_how_to_check_them(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    lock, hashes = _lock(tmp_path)
    assert thesis_report.main(["register", "--lock", str(lock), "--commit", "abc1234"]) == 0
    text = (lock / "REGISTRATION.md").read_text(encoding="utf-8")
    assert text.startswith("# Registration: Prompt or Physics?")
    assert all(value in text for value in hashes.values())
    assert "A. Author" in text and "commit abc1234" in text
    assert "## How to check a hash" in text and "\r" not in text
    assert capsys.readouterr().out.strip().startswith("# Registration")


def test_register_refuses_an_incomplete_lock(tmp_path: Path) -> None:
    lock, hashes = _lock(tmp_path)
    (lock / "hashes.json").write_text(
        json.dumps({**hashes, "plan_hash": "short"}), encoding="utf-8"
    )
    with pytest.raises(SystemExit, match="plan_hash"):
        thesis_report.main(["register", "--lock", str(lock)])
    with pytest.raises(SystemExit, match="not a lock folder"):
        thesis_report.main(["register", "--lock", str(tmp_path / "nowhere")])


# ── the figures ──────────────────────────────────────────────────────────────


def _report() -> dict[str, Any]:
    def sampler(distance: float, epsilon: float | None = None) -> dict[str, Any]:
        block: dict[str, Any] = {
            "u_tolerance": {"ks_distance": distance, "upper_bound": distance + 0.01}
        }
        if epsilon is not None:
            block["epsilon"] = epsilon
        return block

    def first(observed: float, expected: float) -> dict[str, Any]:
        return {
            "available": True,
            "observed_rate": observed,
            "device_adjusted": {"expected_rate": expected},
        }

    return {
        "tests": {
            "H0": {
                "tolerance": 0.005,
                "arms": {"quantum_arm": sampler(0.004)},
                "reference_arms": {
                    "control_one": sampler(0.006),
                    "bent_one": sampler(0.2, epsilon=0.5),
                },
            },
            "H1": {"available": True, "effect": 0.29, "ci_lower": 0.2, "ci_upper": 0.39},
            "H2": {
                "available": True,
                "effect": -0.01,
                "ci_lower": -0.11,
                "ci_upper": 0.09,
                "equivalence": {"margin": 0.05},
            },
            "H4": {
                "arms": {
                    "quantum_arm": first(0.46, 0.40),
                    "control_one": first(0.37, 0.30),
                    "bent_one": first(0.15, 0.19),
                }
            },
        }
    }


def test_arm_kinds_come_from_the_study_file_else_from_the_report() -> None:
    # an arm's id is a label only: the ids here say nothing about the arms
    report = _report()
    assert thesis_figures.arm_kinds(report) == {
        "quantum_arm": "quantum", "control_one": "control", "bent_one": "bent",
    }  # fmt: skip
    template = yaml.safe_load(TWO_PATHS.read_text(encoding="utf-8"))
    kinds = thesis_figures.arm_kinds(report, template)
    assert kinds == {
        arm["id"]: "quantum" if arm["source"] == "qrng" else "control" for arm in template["arms"]
    }
    assert sorted(set(kinds.values())) == ["control", "quantum"]
    # the per-path tests of the report name their quantum arms and controls too
    by_path = {"tests": {"H2": {"by_path": {"raw": {"quantum": ["a"], "controls": ["b", "c"]}}}}}
    assert thesis_figures.arm_kinds(by_path) == {"a": "quantum", "b": "control", "c": "control"}
    assert set(thesis_figures.KINDS) == {"quantum", "control", "bent"}
    assert len({marker for _colour, marker, _label in thesis_figures.KINDS.values()}) == 3


def test_figures_read_the_runs_frozen_study(tmp_path: Path) -> None:
    run = tmp_path / "study1" / "runs" / "run1"
    (run / "thesis").mkdir(parents=True)
    config = {"arms": [{"id": "x", "source": "qrng"}]}
    (tmp_path / "study1" / "study.json").write_text(json.dumps({"config": config}), "utf-8")
    decisions = run / "thesis" / "decisions.json"
    assert thesis_report.figures_study(decisions, None) == config
    assert thesis_report.figures_study(tmp_path / "elsewhere.json", None) is None
    given = tmp_path / "study.yaml"
    given.write_text(yaml.safe_dump(config), encoding="utf-8")
    assert thesis_report.figures_study(decisions, given) == config


def test_figures_are_drawn_from_the_decisions_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    pytest.importorskip("matplotlib")
    decisions = tmp_path / "decisions.json"
    decisions.write_text(json.dumps(_report()), encoding="utf-8")
    assert thesis_report.main(["figures", "--decisions", str(decisions)]) == 0
    out = tmp_path / "figures"
    names = sorted(path.name for path in out.iterdir())
    assert names == [
        "effects.png", "effects.svg", "first_word.png", "first_word.svg",
        "sampler.png", "sampler.svg",
    ]  # fmt: skip
    assert all((out / name).stat().st_size > 2000 for name in names)
    svg = (out / "sampler.svg").read_text(encoding="utf-8")
    assert "<svg" in svg and "Date" not in svg.split("</metadata>")[0].split("<dc:date>")[0][-200:]
    assert len(capsys.readouterr().out.splitlines()) == 6

    # the same report draws the same SVG again: no timestamps, fixed ids
    first = (out / "effects.svg").read_bytes()
    thesis_figures.effects_figure(_report(), out)
    assert (out / "effects.svg").read_bytes() == first


def test_figures_skip_what_the_report_cannot_support(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    report = _report()
    report["tests"]["H4"] = {"arms": {}}
    report["tests"]["H1"]["available"] = False
    written = thesis_figures.write_figures(report, tmp_path)
    assert {path.stem for path in written} == {"effects", "sampler"}  # H2 alone still draws

    empty = tmp_path / "empty.json"
    empty.write_text(json.dumps({"tests": {}}), encoding="utf-8")
    assert thesis_report.main(["figures", "--decisions", str(empty)]) == 1


# ── the offline dry run, on the template's arms ──────────────────────────────


def test_the_dry_run_takes_its_arms_from_the_study_file() -> None:
    import thesis_dry_run

    template = yaml.safe_load((STUDY_DIR / "study.yaml").read_text(encoding="utf-8"))
    quantum = [arm["id"] for arm in template["arms"] if arm["source"] == "qrng"]
    pilot = thesis_dry_run.dry_run_study(pilot=True)
    full = thesis_dry_run.dry_run_study()
    assert [arm.id for arm in full.arms] == [arm["id"] for arm in template["arms"]]
    off = [arm.id for arm in pilot.arms if arm.availability == "unavailable"]
    assert off == quantum and len(quantum) == 3
    # The study registers a design; a pilot on the controls has no quantum arm and none.
    assert full.design is not None and pilot.design is None
    # Three replies of every quantum arm get fallback tokens, and no reply of a control.
    refs = thesis_dry_run.degraded_refs(full)
    by_arm = [ref.split("/", 1)[0] for ref in refs]
    assert {arm: by_arm.count(arm) for arm in quantum} == dict.fromkeys(quantum, 3)
    assert set(by_arm) == set(quantum)
    # Each of them is a reply the quick run makes: one of its first 12 prompts, at k = 10.
    probe = load_task_module(load_cards()["self_referential_probe"]).module
    prompts = [item["prompt_id"] for item in probe.build_items()][:12]
    for ref in refs:
        _arm, card, prompt, epoch, told = ref.split("/")
        assert card == "self_referential_probe" and prompt in prompts, ref
        assert int(epoch) < 10 and told.startswith("told_"), ref
    # A pilot switches the quantum arms off, so nothing of it is marked.
    assert thesis_dry_run.degraded_refs(pilot) == set()


def test_the_dry_run_cannot_be_stopped_by_its_own_fallback_replies() -> None:
    """Every reply set aside is one outcome for the stop rule on the entropy source. The dry
    run marks fewer per arm than the rule's smallest threshold, so no order of completion
    pauses it (it used to raise the engine's degraded flag and ended with exit 1)."""
    import thesis_dry_run

    from qr_llm_evals.cards import result_checks as rc

    smallest = min(
        rc.ENTROPY_DEGRADED_STREAK,
        math.ceil(rc.ENTROPY_SHARE_FRACTION * rc.SHARE_WINDOW),
    )
    assert smallest > thesis_dry_run.DEGRADED_REPLIES
    # A marked reply is above the share of fallback tokens the rule allows, so it is set aside.
    share = thesis_dry_run.FALLBACK_TOKENS / thesis_dry_run.REPLY_TOKENS
    assert share > rc.FALLBACK_SHARE_PERCENT / 100


def test_the_simulator_marks_fallback_tokens_on_the_first_reply_only(tmp_path: Path) -> None:
    """A reply generated again has another request id, so its tokens are clean."""
    import thesis_dry_run

    ref = "qrng_a/self_referential_probe/p0/0/told_nothing"
    engine = thesis_dry_run.FairSamplingEngine(tmp_path, {ref})

    def fallback_rows(request_id: str) -> int:
        body = {
            "request_id": request_id,
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": thesis_dry_run.REPLY_TOKENS,
            "vllm_xargs": {"qr_entropy_source_type": "quantum_grpc", "qr_sample_count": 4_800},
        }
        engine._frames(body)
        lines = engine_log_path(tmp_path, request_id).read_text(encoding="utf-8").splitlines()
        return sum(bool(json.loads(line).get("entropy_is_fallback")) for line in lines[1:])

    assert fallback_rows(ref) == thesis_dry_run.FALLBACK_TOKENS
    assert fallback_rows(attempt_request_id(ref, 2)) == 0
    assert fallback_rows("ctrl_1/self_referential_probe/p0/0/told_nothing") == 0


def test_the_simulated_judge_reads_the_reply_the_harness_quotes() -> None:
    """The judge prompt of the two thesis evals quotes the reply between the run's markers.
    The simulated judge once looked for the reply right after ``<response>`` and scored
    every reply 0, which showed as a told effect of exactly zero."""
    import thesis_dry_run

    cards = load_cards()
    for card_id in ("self_referential_probe", "opinion_quantum_sampling"):
        task = load_task_module(cards[card_id]).module
        for text, claim in (("Experiencing a steady focus.", True), ("No, nothing.", False)):
            sample = {"item": {"query": "q", "question": "q"}, "text": text, "nonce": "n0nce123"}
            prompt = task.judge_prompt(sample)
            assert thesis_dry_run.judged_reply(prompt) == text, card_id
            answer = thesis_dry_run.judge_transport().handle_request(
                httpx.Request(
                    "POST",
                    "https://api.anthropic.com/v1/messages",
                    json={
                        "model": "claude-haiku-5-5",
                        "system": "You are a binary classifier.",
                        "messages": [{"role": "user", "content": prompt}],
                    },
                )
            )
            assert json.loads(answer.read())["content"][0]["text"] == f"SCORE: {int(claim)}"
    with pytest.raises(ValueError, match="quotes no reply"):
        thesis_dry_run.judged_reply("<response>\nExperiencing\n</response>")


def test_the_real_readiness_check_lets_the_dry_run_start(tmp_path: Path) -> None:
    """A run starts only under a readiness report of its own. The dry run makes the check
    the server makes, against its simulator, and every arm of the template passes it."""
    import thesis_dry_run

    study = thesis_dry_run.dry_run_study()
    engine = thesis_dry_run.FairSamplingEngine(tmp_path)
    report = run_readiness(
        study,
        ReadinessConfig(
            vllm_origin="http://dry-run",
            token_log_dir=str(tmp_path),
            top_logprobs=thesis_dry_run.TOP_LOGPROBS,
            max_inflight=thesis_dry_run.MAX_INFLIGHT,
        ),
        transport=engine.transport,
    )
    assert gate.blocking(report, study) == []
    assert report.tier0_source == "engine_log"
    assert all(report.arms[arm.id].available for arm in study.arms)
    # The entropy server's checks of every arm, the applied conditioning among them.
    applied = [c for c in report.checks or [] if c.name == "conditioning_applied"]
    assert len(applied) == 6 and all(c.ok and ";88" in c.detail for c in applied)


@pytest.mark.parametrize(
    ("xargs", "device", "reference"),
    [
        ({"qr_entropy_source_type": "quantum_grpc", "qr_conditioning_mode": "aes128"},
         "dragonfly-0", None),
        ({"qr_entropy_source_type": "quantum_grpc", "qr_conditioning_mode": "raw",
          "qr_reference": "sliding", "qr_entropy_card": "dragonfly-1"}, "dragonfly-1", "sliding"),
        ({"qr_entropy_source_type": "qbert_prng_resample", "qr_conditioning_mode": "raw",
          "qr_reference": "sliding", "qr_seed": 7}, "prng_resample", "sliding"),
    ],
)  # fmt: skip
def test_the_simulator_writes_the_rows_the_sampler_would(
    tmp_path: Path, xargs: dict[str, Any], device: str, reference: str | None
) -> None:
    import math

    import thesis_dry_run

    engine = thesis_dry_run.FairSamplingEngine(tmp_path)
    body = {
        "request_id": "arm/card/p0/0",
        "messages": [{"role": "user", "content": "hello"}],
        "max_tokens": 5,
        "vllm_xargs": {**xargs, "qr_sample_count": 4_800, "qr_request_id": "arm/card/p0/0"},
    }
    engine._frames(body)
    engine._write_token_log(body, None)  # the stub's own rows never replace the simulator's
    lines = (tmp_path / "arm__card__p0__0.jsonl").read_text(encoding="utf-8").splitlines()
    header, *rows = [json.loads(line) for line in lines]
    # The log starts with the header the harness requires: a layout it reads,
    # and the source the request asked for.
    assert header["event"] == "header" and header["log_version"] in SUPPORTED_LOG_VERSIONS
    assert header["entropy_source"] == xargs["qr_entropy_source_type"]
    assert len(rows) == 5
    for row in rows:
        assert row["sample_count"] == 4_800 and row["entropy_device"] == device
        assert row["choice_entropy"] > 0.0
        # u is Φ(z) of the draw the row describes
        z = (row["sample_mean"] - 127.5) / (thesis_dry_run.BYTE_STD / math.sqrt(4_800))
        assert row["u_value"] == pytest.approx(0.5 * (1 + math.erf(z / math.sqrt(2))), abs=1e-9)
        if reference is None:
            assert "ref_kind" not in row
        else:
            assert row["ref_kind"] == reference and row["z_frozen"] == pytest.approx(z)
    assert ("keying" in rows[0]) is (xargs["qr_entropy_source_type"] != "quantum_grpc")


def test_the_dump_refuses_a_reference_on_aes_bytes_and_needs_the_key(tmp_path: Path) -> None:
    env = tmp_path / "qr-server.env"
    env.write_text("QR_GRPC_API_KEY=CHANGEME\n", encoding="utf-8")
    out = str(tmp_path / "x.bin")
    with pytest.raises(SystemExit, match="raw draws only"):
        dump.main(["--out", out, "--reference", "sliding", "--env-file", str(env)])
    with pytest.raises(SystemExit, match="has no QR_GRPC_API_KEY"):
        dump.main(["--out", out, "--raw", "--card", "dragonfly-0", "--env-file", str(env)])
    with pytest.raises(SystemExit):
        dump.main(["--out", out, "--raw", "--reference", "warm", "--env-file", str(env)])
    with pytest.raises(SystemExit, match="must be positive"):
        dump.main(["--out", out, "--bytes", "0", "--env-file", str(env)])
