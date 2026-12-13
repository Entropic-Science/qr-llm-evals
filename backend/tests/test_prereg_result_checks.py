"""The "Result checks" section of the designed pre-registration.

The section is printed from the catalogue (``cards/result_checks.py``), so it
cannot name a flag or a stop rule that does not exist, or leave one out. These
tests read the rendered document and hold it against the catalogue, the
store's taint kinds and the analysis's exclusion rule.
"""

from __future__ import annotations

import json
import re
from dataclasses import replace
from pathlib import Path
from typing import Any, get_args

import pytest

from qr_llm_evals.analysis.endpoints import excluded_refs
from qr_llm_evals.cards import result_checks as rc
from qr_llm_evals.cards.loader import REPO_ROOT
from qr_llm_evals.models.schema import StudyConfig
from qr_llm_evals.prereg import load_renderer
from qr_llm_evals.prereg.render import _LIFTED_TAINT, _TAINT_TEXT, _design_text
from qr_llm_evals.store.schema import TaintKind

CONTRACT_FIXTURES = REPO_ROOT / "packages/contracts/fixtures"
TITLE = "Result checks"
#: ``- **label** (name): text`` — a flag kind or a stop rule as the section lists it.
NAMED = re.compile(r"^- \*\*(?P<label>.+?)\*\* \((?P<name>[^)]+)\): (?P<text>.+)$", re.M)
#: ``- name: text.`` — a taint kind.
TAINT = re.compile(r"^- (?P<name>[a-z\\_]+): (?P<text>.+)\.$", re.M)


def _designed() -> StudyConfig:
    data: dict[str, Any] = json.loads(
        (CONTRACT_FIXTURES / "study1.designed.json").read_text(encoding="utf-8")
    )
    return StudyConfig.model_validate(data)


def _section(document: str) -> str:
    start = document.index(f"\n## {TITLE}\n")
    end = document.index("\n## ", start + 1)
    return document[start:end]


def _part(section: str, opening: str) -> str:
    """One part of the section: from its bold opening sentence to the next one."""
    start = section.index(f"\n**{opening}**")
    end = section.find("\n**", start + 1)
    return section[start:] if end == -1 else section[start:end]


def _name(escaped: str) -> str:
    return escaped.replace("\\_", "_")


@pytest.fixture(scope="module")
def section() -> str:
    return _section(load_renderer().render(_designed()))


def test_every_flag_kind_in_the_section_is_the_catalogue_s_and_none_is_missing(
    section: str,
) -> None:
    listed = {
        _name(m["name"]): (m["label"], m["text"])
        for m in NAMED.finditer(_part(section, "A flag excludes nothing."))
    }
    assert list(listed) == list(rc.FLAG_KINDS)
    for kind, spec in rc.FLAG_KINDS.items():
        assert listed[kind] == (_design_text(spec.label), _design_text(spec.sentence))


def test_every_stop_rule_in_the_section_is_the_catalogue_s_and_none_is_missing(
    section: str,
) -> None:
    listed = {
        _name(m["name"]): (m["label"], m["text"])
        for m in NAMED.finditer(_part(section, "What stops a run."))
    }
    assert list(listed) == list(rc.STOP_RULES)
    for rule, spec in rc.STOP_RULES.items():
        # What the rule looks for, then what Resume recovers, both as the catalogue has them.
        assert listed[rule] == (
            _design_text(spec.label),
            f"{_design_text(spec.sentence)} {_design_text(spec.recovery)}",
        )


def test_no_other_name_of_a_check_appears_in_the_section(section: str) -> None:
    """Every word with an underscore is a flag kind, a stop rule or a taint kind."""
    known = {*rc.FLAG_KINDS, *rc.STOP_RULES, *get_args(TaintKind)}
    named = {_name(word) for word in re.findall(r"[a-z0-9]+(?:\\_[a-z0-9]+)+", section)}
    assert named <= known
    assert named >= {kind for kind in known if "_" in kind}


def test_the_section_states_the_version_of_the_checks(
    section: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert f"This document describes version {rc.CHECKS_VERSION} of these checks." in section
    monkeypatch.setattr(rc, "CHECKS_VERSION", rc.CHECKS_VERSION + 6)
    later = _section(load_renderer().render(_designed()))
    assert f"This document describes version {rc.CHECKS_VERSION} of these checks." in later
    assert later != section


def test_the_section_is_printed_from_the_catalogue_not_from_a_list_of_its_own(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A kind or a rule added to the catalogue shows in the document with no other change."""
    kind = replace(rc.FLAG_KINDS["garbled"], label="made up label", sentence="A made up flag.")
    rule = replace(
        rc.STOP_RULES["scorer_errors"],
        label="made up rule",
        sentence="A made up stop.",
        recovery="Resume does a made up thing.",
    )
    monkeypatch.setitem(rc.FLAG_KINDS, "made_up_flag", kind)
    monkeypatch.setitem(rc.STOP_RULES, "made_up_rule", rule)
    monkeypatch.setattr(rc, "NOT_DETECTED", (*rc.NOT_DETECTED, "a made up gap"))
    section = _section(load_renderer().render(_designed()))
    assert "- **made up label** (garbled): A made up flag." in section
    assert (
        "- **made up rule** (scorer\\_errors): A made up stop. Resume does a made up thing."
        in section
    )
    assert "nonsense written in valid Unicode; a made up gap." in section


def test_what_the_checks_do_not_detect_is_the_catalogue_s_list(section: str) -> None:
    listed = _design_text("; ".join(rc.NOT_DETECTED))
    assert f"The checks do not detect the following: {listed}.\n" in section


def test_the_taints_in_the_section_are_the_store_s_taint_kinds(section: str) -> None:
    taints = _part(section, "A taint excludes.")
    listed = {_name(m["name"]): m["text"] for m in TAINT.finditer(taints)}
    assert set(listed) == set(get_args(TaintKind)) == set(_TAINT_TEXT)
    for kind, when in _TAINT_TEXT.items():
        assert listed[kind] == _design_text(when)


def test_the_taint_the_section_says_a_completed_reply_lifts_is_the_one_the_analysis_lifts(
    section: str, tmp_path: Path
) -> None:
    """The sentence about a retried sample states the rule the analysis applies."""
    taints = _part(section, "A taint excludes.")
    lifted = re.search(
        r"A (\S+) taint does not exclude a sample that has a completed reply\.", taints
    )
    assert lifted is not None and _name(lifted.group(1)) == _LIFTED_TAINT
    assert "A sample that also carries another taint stays out" in taints
    assert "a sample with no completed reply is not analysed" in taints

    rows = [{"sample_ref": f"a/c/{kind}/0", "kind": kind} for kind in get_args(TaintKind)]
    (tmp_path / "taints.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )
    completed = {row["sample_ref"] for row in rows}
    kept = completed - excluded_refs(tmp_path, completed)
    assert kept == {f"a/c/{_LIFTED_TAINT}/0"}
    # Without a completed reply the same taint excludes, as the section says.
    assert excluded_refs(tmp_path, set()) == completed


def test_the_section_says_what_a_flag_and_a_stop_are(section: str) -> None:
    flags = _part(section, "A flag excludes nothing.")
    assert (
        "A flagged sample stays in every analysis exactly as an unflagged one, and no test or "
        "verdict reads a flag."
    ) in flags
    stops = _part(section, "What stops a run.")
    assert "A stop is a pause, not an abort." in stops
    assert "The run does not continue by itself: the host resumes it or aborts it." in stops
    assert "the stops of a run are listed on the results page" in stops
    assert (
        "No completed reply is generated again and no judge reply that was received is asked "
        "for again because of what it says (the fallback rule above reads the marks of the "
        "engine, never the reply), with one exception: where an eval reads the judge's "
        "reply with its own code and that code fails on a reply, the judgement counts as failed "
        "and is asked again on resume."
    ) in stops


def test_a_study_without_a_design_block_has_no_such_section() -> None:
    legacy = json.loads((CONTRACT_FIXTURES / "study1.json").read_text(encoding="utf-8"))
    document = load_renderer().render(StudyConfig.model_validate(legacy))
    assert f"## {TITLE}" not in document and "version 1 of these checks" not in document


# ── the fallback rule, the seed rule and the shared cards ────────────────────


def _plain(text: str) -> str:
    return re.sub(r"\s+", " ", text)


def test_the_designed_document_states_the_fallback_rule_in_the_catalogue_s_words(
    section: str,
) -> None:
    rule = _part(section, "Replies with fallback tokens.")
    for paragraph in rc.FALLBACK_RULE_TEXT:
        assert paragraph in rule
    # The numbers are the catalogue's, and the two things the rule promises are said.
    assert f"more than {rc.FALLBACK_SHARE_PERCENT}% of its tokens" in rule
    assert f"at most {rc.REPLY_ATTEMPTS} completed replies" in rule
    assert "on that arm alone" in rule and "are not generated again" in rule
    assert "sent with the same seed" in rule and "is a new draw" in rule
    assert "It is never labelled quantum" in rule
    assert "not its text, not its length and not a score" in rule
    # The engine_fallback taint is described by the rule and no longer by any token.
    taints = _part(section, "A taint excludes.")
    assert f"more than {rc.FALLBACK_SHARE_PERCENT}% of the tokens of its reply" in taints
    assert "one of its own token records says" not in taints


def test_the_designed_document_no_longer_says_that_any_fallback_taints() -> None:
    document = load_renderer().render(_designed())
    assert "Any engine fallback taints the affected sample" not in document
    assert 'stated under "Result checks", "Replies with fallback tokens"' in document
    assert (
        "A completed reply is generated again in one case only, the fallback rule stated "
        "there, and that rule reads no outcome."
    ) in document
    # The cards are shared with people who chat, and a second backend is not held back.
    limits = document[document.index("\n## Validity limits\n") :]
    assert "People share the engine with the study: up to four of their requests start" in (
        _plain(limits)
    )
    assert "No reply of the study is interrupted for a person's." in _plain(limits)
    assert "A second backend on the same machine is not held back by this one" in _plain(limits)
    assert "lets one run generate at a time" in _plain(limits)
    assert "The replies of a study's quantum arms share the cards among themselves" in _plain(
        limits
    )
    assert "card-drawing replies at a time" not in _plain(limits)


def test_the_seed_sentence_names_the_told_cell_only_for_a_study_with_a_conditioning_block() -> None:
    designed = _designed()
    assert designed.conditioning is not None
    with_block = load_renderer().render(designed)
    assert "`(study_seed, card_id, prompt_id, epoch, told)`" in with_block
    assert "a reply that is generated again is sent with the same seed" in with_block
    assert "share one seed for each prompt and repetition" not in with_block
    # The sample-size section counts them on both sides for that reason.
    assert (
        "The told condition is part of a control arm's seed, so the told cells of a seeded "
        "run are draws of their own, as they are on a quantum arm, and the variance bound "
        "counts them alike on both sides."
    ) in with_block
    assert "can only overstate the variance" not in with_block

    data = designed.model_dump(mode="json", exclude_none=True)
    data.pop("conditioning")
    for arm in data["arms"]:
        arm.pop("entropy", None)
    try:
        without = StudyConfig.model_validate(data)
    except ValueError:
        pytest.skip("the designed fixture cannot be read without its conditioning block")
    plain = load_renderer().render(without)
    assert "epoch, told)" not in plain
    assert "share one seed for each prompt and repetition" in plain


def _conditioned_without_design() -> StudyConfig:
    legacy = json.loads((CONTRACT_FIXTURES / "study1.json").read_text(encoding="utf-8"))
    # A study with a conditioning block names a judge model that cannot move.
    legacy["judge"] = {**legacy["judge"], "model": "claude-haiku-4-5-20251001"}
    return StudyConfig.model_validate({**legacy, "conditioning": {}})


def test_a_study_with_a_conditioning_block_and_no_design_block_states_its_rules() -> None:
    """Its template is the frozen one, which says what held before the block: the renderer
    adds what holds for the study, before the hashes."""
    config = _conditioned_without_design()
    assert config.design is None and config.conditioning is not None
    document = load_renderer().render(config)
    heading = "\n## Rules of a study that registers its entropy\n"
    assert document.count(heading) == 1
    start = document.index(heading)
    end = document.index("\n## Hashes and frozen inputs\n")
    assert start < end and document.index("\n## Validity limits\n") < start
    added = document[start:end]
    assert "the renderer adds this section" in added
    for paragraph in rc.FALLBACK_RULE_TEXT:
        assert paragraph in added
    assert "`(study_seed, card_id, prompt_id, epoch, told)`" in added
    assert "Entropy conditioning: AES-128." in added
    assert "People share the engine with the study: up to four of their requests start" in added
    # How its arms are sent: the frozen template says nothing of it.
    assert (
        "**The schedule.** The arms of this study are not interleaved in time. A run has two "
        "lines of samples."
    ) in added
    assert "No reply waits for a reply of the other source" in added
    assert "This is a limit of validity. It is not tested" in added
    assert "The schedule key is the SHA-256 of" in added
    assert "The arms of this study are not interleaved" not in document[:start]
    # The frozen sentences are still above it, and the section says that it replaces them.
    assert "Any engine fallback taints the affected sample." in document[:start]
    assert "What follows replaces them." in added
    assert f"## {TITLE}" not in document


def test_a_study_without_either_block_gets_no_added_section() -> None:
    legacy = json.loads((CONTRACT_FIXTURES / "study1.json").read_text(encoding="utf-8"))
    document = load_renderer().render(StudyConfig.model_validate(legacy))
    assert "Rules of a study that registers its entropy" not in document
    assert "Any engine fallback taints the affected sample." in document
    # And a designed study says it all in its own template.
    assert "Rules of a study that registers its entropy" not in load_renderer().render(_designed())
