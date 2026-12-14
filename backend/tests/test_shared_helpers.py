"""One definition for each shared helper and constant (audit M-01, M-02).

Two kinds of test. The first kind says what a shared helper returns. The second
kind reads the source with ``ast`` and fails when a module starts to keep a copy
of its own again: the finish reasons of a completed reply, canonical JSON, the
rule that leaves an empty field out of a stored record.
"""

from __future__ import annotations

import ast
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from qr_llm_evals import hashing, records, sample_refs
from qr_llm_evals.analysis.told_actual import parse_told_ref
from qr_llm_evals.cards import result_checks as rc
from qr_llm_evals.models.envelope import envelope_hash, envelope_json
from qr_llm_evals.models.schema import canonical_json, config_hash
from qr_llm_evals.prereg.hashes import prereg_hash
from qr_llm_evals.runner.tasks import messages_hash
from qr_llm_evals.store import artifacts
from qr_llm_evals.store.bundle import normalise_lf, prereg_sha256
from qr_llm_evals.store.schema import GenerationRow, Provenance, ResultFlag
from qr_llm_evals.tier0 import records as tier0_records

SRC = Path(__file__).resolve().parents[1] / "src" / "qr_llm_evals"
NOW = datetime(2026, 12, 13, 12, 0, tzinfo=UTC)


def _modules() -> list[tuple[str, ast.Module]]:
    return [
        (path.relative_to(SRC).as_posix(), ast.parse(path.read_text(encoding="utf-8")))
        for path in sorted(SRC.rglob("*.py"))
    ]


# ── hashing ──────────────────────────────────────────────────────────────────


def test_sha256_hex_is_the_digest_of_the_utf8_bytes() -> None:
    assert hashing.sha256_hex("") == hashlib.sha256(b"").hexdigest()
    assert hashing.sha256_hex("ž") == hashlib.sha256("ž".encode()).hexdigest()


def test_canonical_json_sorts_keys_and_writes_no_whitespace() -> None:
    assert hashing.canonical_json({"b": [1, 2], "a": {"d": None, "c": "ž"}}) == (
        '{"a":{"c":"ž","d":null},"b":[1,2]}'
    )
    assert hashing.canonical_json({"a": "ž"}, ensure_ascii=True) == '{"a":"\\u017e"}'
    with pytest.raises(ValueError):
        hashing.canonical_json({"a": float("nan")})
    assert hashing.canonical_json({"a": float("nan")}, allow_nan=True) == '{"a":NaN}'


def test_each_hashed_document_keeps_its_own_two_flags() -> None:
    """The copies differed in two flags; the shared helper is called with each one's."""
    value = {"text": "ž", "n": 1}
    # A study and a plan: UTF-8 kept, NaN refused.
    assert canonical_json(value) == '{"n":1,"text":"ž"}'
    assert config_hash(value) == hashing.sha256_hex('{"n":1,"text":"ž"}')
    with pytest.raises(ValueError):
        canonical_json({"n": float("inf")})
    # The envelope: escaped, NaN refused.
    assert envelope_json(value) == '{"n":1,"text":"\\u017e"}'
    assert envelope_hash(value) == hashing.sha256_hex('{"n":1,"text":"\\u017e"}')
    with pytest.raises(ValueError):
        envelope_json({"n": float("nan")})
    # The messages of a request: UTF-8 kept, NaN written.
    messages = [{"role": "user", "content": "ž", "weight": float("nan")}]
    assert messages_hash(messages) == hashing.sha256_hex(
        '[{"content":"ž","role":"user","weight":NaN}]'
    )


def test_a_document_is_hashed_over_its_lf_bytes_by_one_function() -> None:
    crlf, lf = "# Title\r\n\r\ntext\rmore\n", "# Title\n\ntext\nmore\n"
    assert hashing.normalize_lf(crlf) == lf == normalise_lf(crlf)
    expected = hashlib.sha256(lf.encode("utf-8")).hexdigest()
    assert hashing.text_sha256(crlf) == expected
    assert prereg_hash(crlf) == prereg_sha256(crlf) == expected


def test_canonical_json_is_built_in_one_module() -> None:
    """``json.dumps(..., sort_keys=True, separators=...)`` belongs to ``hashing.py``."""
    offenders = []
    for name, tree in _modules():
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            keywords = {kw.arg for kw in node.keywords}
            if {"sort_keys", "separators"} <= keywords and name != "hashing.py":
                offenders.append(f"{name}:{node.lineno}")
    assert not offenders, f"canonical JSON built outside hashing.py: {offenders}"


def test_sha256_hex_is_defined_once() -> None:
    owners = [
        name
        for name, tree in _modules()
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "sha256_hex"
    ]
    assert owners == ["hashing.py"]


# ── the finish reasons of a completed reply ──────────────────────────────────


def test_the_finish_reasons_of_a_completed_reply_are_written_once() -> None:
    """No module but the catalogue holds the pair as a literal of its own."""
    assert frozenset({"stop", "length"}) == rc.COMPLETED_FINISH_REASONS
    assert artifacts.COMPLETED_FINISH_REASONS is rc.COMPLETED_FINISH_REASONS
    offenders = []
    for name, tree in _modules():
        for node in ast.walk(tree):
            if not isinstance(node, ast.Set | ast.Tuple | ast.List):
                continue
            values = {e.value for e in node.elts if isinstance(e, ast.Constant)}
            if (
                len(node.elts) == 2
                and values == {"stop", "length"}
                and name != "cards/result_checks/catalogue.py"
            ):
                offenders.append(f"{name}:{node.lineno}")
    assert not offenders, f"a copy of COMPLETED_FINISH_REASONS: {offenders}"


def test_the_default_judge_model_is_defined_once() -> None:
    offenders = [
        f"{name}:{node.lineno}"
        for name, tree in _modules()
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign | ast.AnnAssign)
        and any(
            isinstance(target, ast.Name) and target.id == "DEFAULT_JUDGE_MODEL"
            for target in (node.targets if isinstance(node, ast.Assign) else [node.target])
        )
        and name != "config.py"
    ]
    assert not offenders, f"a copy of DEFAULT_JUDGE_MODEL: {offenders}"


# ── the walk over a run's generation rows ────────────────────────────────────


def _write_rows(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def test_the_run_wide_reader_walks_arms_then_evals_and_keeps_completed_rows(
    tmp_path: Path,
) -> None:
    arms = tmp_path / "arms"
    _write_rows(
        arms / "b_arm" / "cards" / "eval_one" / "generations.jsonl",
        [
            {"sample_ref": "b_arm/eval_one/p/0", "finish_reason": "stop", "arm_id": "b_arm"},
            {"sample_ref": "b_arm/eval_one/p/1", "finish_reason": "error"},
        ],
    )
    _write_rows(
        arms / "a_arm" / "cards" / "eval_two" / "generations.jsonl",
        [{"sample_ref": "a_arm/eval_two/p/0", "finish_reason": "length"}],
    )
    _write_rows(
        arms / "a_arm" / "cards" / "eval_one" / "generations.jsonl",
        [{"sample_ref": "a_arm/eval_one/p/0", "finish_reason": "abort"}],
    )
    # Neither is the folder of an eval: a file among the evals, an arm without evals.
    (arms / "a_arm" / "cards" / "notes.txt").write_text("x", encoding="utf-8")
    (arms / "c_arm").mkdir()

    assert [(arm, card) for arm, card, _ in artifacts.iter_card_dirs(tmp_path)] == [
        ("a_arm", "eval_one"),
        ("a_arm", "eval_two"),
        ("b_arm", "eval_one"),
    ]
    found = list(artifacts.iter_completed_generations(tmp_path))
    assert [(arm, card, row["sample_ref"]) for arm, card, row in found] == [
        ("a_arm", "eval_two", "a_arm/eval_two/p/0"),
        ("b_arm", "eval_one", "b_arm/eval_one/p/0"),
    ]
    assert list(artifacts.iter_card_dirs(tmp_path / "no_such_run")) == []


def test_a_row_names_its_own_arm_and_eval_and_the_folder_is_the_fallback(tmp_path: Path) -> None:
    _write_rows(
        tmp_path / "arms" / "folder_arm" / "cards" / "folder_eval" / "generations.jsonl",
        [
            {"finish_reason": "stop", "arm_id": "row_arm", "card_id": "row_eval"},
            {"finish_reason": "stop"},
        ],
    )
    assert [(arm, card) for arm, card, _ in artifacts.iter_completed_generations(tmp_path)] == [
        ("row_arm", "row_eval"),
        ("folder_arm", "folder_eval"),
    ]


# ── the sample reference ─────────────────────────────────────────────────────


def test_the_sample_reference_has_one_strict_reader() -> None:
    assert tier0_records.parse_sample_ref is sample_refs.parse_sample_ref
    assert tier0_records.SampleRefParts is sample_refs.SampleRefParts
    assert tier0_records.prompt_key is sample_refs.prompt_key
    parts = sample_refs.parse_sample_ref("arm/eval/prompt/3/told_qrng")
    assert (parts.arm_id, parts.card_id, parts.prompt_id, parts.epoch) == (
        "arm",
        "eval",
        "prompt",
        3,
    )
    assert parts.told_condition == "told_qrng"
    assert parts.prompt_key == "eval/prompt/told_qrng"
    for bad in (
        "",
        "arm/eval/prompt",
        "arm/eval/prompt/x",
        "arm//prompt/0",
        "a/b/c/-1",
        "a/b/c/0/d/e",
    ):
        with pytest.raises(ValueError):
            sample_refs.parse_sample_ref(bad)


def test_the_lenient_readers_place_a_reference_without_judging_it() -> None:
    assert sample_refs.arm_of("arm/eval/prompt/0") == "arm"
    assert sample_refs.arm_of("arm") == "arm"
    assert sample_refs.cell_of("arm/eval/prompt/0") == ("arm", "eval")
    assert sample_refs.cell_of("arm/eval/prompt/not_a_number/told/more") == ("arm", "eval")
    assert sample_refs.cell_of("arm/eval/prompt") is None
    assert sample_refs.cell_of("/eval/prompt/0") is None


def test_a_told_reference_is_read_through_the_strict_reader() -> None:
    assert parse_told_ref("arm/eval/prompt/2/told_prng") == ("prompt", 2, "told_prng")
    assert parse_told_ref("arm/eval/prompt/2") is None
    assert parse_told_ref("arm/eval/prompt/2/something_else") is None
    assert parse_told_ref("arm/eval/prompt/x/told_prng") is None


# ── the stored form of a record ──────────────────────────────────────────────


def _row(**extra: object) -> GenerationRow:
    return GenerationRow.model_validate(
        {
            "sample_ref": "arm/eval/prompt/0",
            "arm_id": "arm",
            "card_id": "eval",
            "prompt_id": "prompt",
            "epoch": 0,
            "messages_hash": "a" * 64,
            "output": "text",
            "finish_reason": "stop",
            "usage": {"prompt_tokens": 1, "completion_tokens": 1},
            "timing": {"started": NOW.isoformat(), "finished": NOW.isoformat()},
            "request_id": "req-1",
            "provenance": Provenance(
                model_id="qr-llm",
                served_name="qr-llm",
                sampling="creative",
                envelope_hash="b" * 64,
                source_label="quantum",
                quantum=True,
                determinism_tier="none",
                pipeline_pinned=True,
            ).model_dump(mode="json"),
            **extra,
        }
    )


def test_the_stored_form_leaves_out_the_empty_fields_a_record_names() -> None:
    row = _row()
    stored = records.stored_form(row)
    full = row.model_dump(mode="json")
    # ``model_dump`` keeps every field; the stored form drops the empty ones named.
    for name in GenerationRow.OMIT_WHEN_EMPTY:
        assert name in full and name not in stored
    for name in Provenance.OMIT_WHEN_EMPTY:
        assert name in full["provenance"] and name not in stored["provenance"]
    assert GenerationRow.model_validate(stored) == row
    # A field that is used is stored.
    assert records.stored_form(_row(card_wait_ms=12))["card_wait_ms"] == 12


def test_a_file_holds_the_stored_form() -> None:
    row = _row()
    assert artifacts.dump_row(row) == records.stored_form(row)
    assert json.loads(artifacts.encode_line(row)) == records.stored_form(row)
    flag = ResultFlag(
        sample_ref="arm/eval/prompt/0",
        kind="truncated",
        phase="generation",
        card_id="eval",
        arm_id="arm",
        at=NOW,
    )
    assert "count" not in artifacts.dump_row(flag)
    # A mapping is written as it is.
    assert artifacts.dump_row({"a": None, "b": []}) == {"a": None, "b": []}


def test_the_omit_rule_is_read_in_one_module() -> None:
    """Only ``records.py`` looks a record's ``OMIT_WHEN_EMPTY`` up."""
    readers = []
    for name, tree in _modules():
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Constant)
                and node.value == "OMIT_WHEN_EMPTY"
                or isinstance(node, ast.Attribute)
                and node.attr == "OMIT_WHEN_EMPTY"
            ):
                readers.append(name)
    assert set(readers) == {"records.py"}, readers
