"""The operator's commands of the package that a deploy and a restore rely on.

``preflight --runs`` tells ``scripts/deploy.sh`` whether a restart would interrupt
a run, ``preflight --warnings-ok`` is how the unit starts while the engine loads,
and ``python -m qr_llm_evals.store reindex`` makes a restored run folder listed again.
"""

from __future__ import annotations

import json
import shutil
from datetime import UTC, datetime
from pathlib import Path

import pytest

from qr_llm_evals import preflight
from qr_llm_evals.config import Settings, load_settings
from qr_llm_evals.models.schema import StudyConfig, config_hash
from qr_llm_evals.store import Run, Store, Taint
from qr_llm_evals.store import __main__ as store_cli

ROOT = Path(__file__).resolve().parents[2]
NOW = datetime(2026, 12, 12, 12, 0, tzinfo=UTC)


def _settings(tmp_path: Path) -> Settings:
    return load_settings({"QR_EVALS_DATA_DIR": str(tmp_path / "data")})


def _stored_run(settings: Settings, study_id: str, run_id: str, state: str) -> Path:
    """A run folder as the store lays it out, with only what ``--runs`` reads."""
    study = Path(settings.data_dir) / "studies" / study_id
    run_json = study / "runs" / run_id / "run.json"
    run_json.parent.mkdir(parents=True)
    (study / "study.json").write_text("{}", encoding="utf-8")
    run_json.write_text(json.dumps({"run_id": run_id, "state": state}), encoding="utf-8")
    return run_json


# ── preflight --runs ─────────────────────────────────────────────────────────


def test_no_run_is_said_in_the_words_the_deploy_script_looks_for(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    settings = _settings(tmp_path)
    for state in ("created", "paused", "needs_keys", "complete", "aborted"):
        _stored_run(settings, f"s_{state}", f"run_{state}", state)
    monkeypatch.setattr(preflight, "load_settings", lambda: settings)
    assert preflight.main(["--runs"]) == preflight.EXIT_OK
    assert capsys.readouterr().out.strip() == preflight.NO_RUNS_LINE == "qr-llm-evals runs: none"
    # The scripts match these words, and the exit code of a run that is worked on.
    rollback = (ROOT / "scripts" / "rollback.sh").read_text(encoding="utf-8")
    assert f'$out == *"{preflight.NO_RUNS_LINE}"*' in rollback
    assert f"$status == {preflight.EXIT_WORKING} " in rollback


@pytest.mark.parametrize("state", sorted(preflight.WORKING_STATES))
def test_a_run_that_is_worked_on_is_named(
    state: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A deploy restarted the backend under a run: replies in flight were cut."""
    settings = _settings(tmp_path)
    _stored_run(settings, "s_one", "run_idle", "paused")
    _stored_run(settings, "s_two", "run_busy", state)
    monkeypatch.setattr(preflight, "load_settings", lambda: settings)
    assert preflight.main(["--runs"]) == preflight.EXIT_WORKING == 3
    said = capsys.readouterr()
    assert said.out.strip() == "qr-llm-evals runs: 1 being worked on"
    assert said.err.strip() == f"[RUN ] {state}: run_busy (study s_two)"


def test_checks_names_the_unfinished_designed_runs_this_release_would_not_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The deploy refuses such a release unless the operator says otherwise (A2-007)."""
    from qr_llm_evals.cards.result_checks import CHECKS_VERSION

    settings = _settings(tmp_path)
    old = CHECKS_VERSION - 1
    for study, config, run, state, version in [
        ("s_designed", {"design": {}}, "run_waits", "paused", old),
        ("s_designed", {"design": {}}, "run_done", "complete", old),
        ("s_designed", {"design": {}}, "run_same", "paused", CHECKS_VERSION),
        ("s_conditioned", {"design": None, "conditioning": {}}, "run_also", "needs_keys", old),
        ("s_plain", {"design": None}, "run_plain", "paused", old),
    ]:
        run_json = _stored_run(settings, study, run, state)
        run_json.write_text(
            json.dumps({"state": state, "checks_version": version}), encoding="utf-8"
        )
        (run_json.parents[2] / "study.json").write_text(
            json.dumps({"config": config}), encoding="utf-8"
        )
    monkeypatch.setattr(preflight, "load_settings", lambda: settings)
    assert preflight.main(["--checks"]) == preflight.EXIT_CHECKS_CHANGE == 4
    said = capsys.readouterr()
    assert (
        said.out.strip()
        == f"qr-llm-evals checks: 2 would not resume under version {CHECKS_VERSION}"
    )
    assert sorted(said.err.strip().splitlines()) == [
        f"[RUN ] needs_keys under checks {old}: run_also (study s_conditioned)",
        f"[RUN ] paused under checks {old}: run_waits (study s_designed)",
    ]


def test_the_states_are_the_ones_a_thread_works_in() -> None:
    from typing import get_args

    from qr_llm_evals.store.schema import RunState

    assert set(get_args(RunState)) >= preflight.WORKING_STATES == {"running", "analysing"}


def test_a_record_that_cannot_be_read_and_an_empty_store_do_not_count(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    assert preflight.working_runs(settings) == []  # no data folder yet
    _stored_run(settings, "s_one", "run_cut", "running").write_text("{", encoding="utf-8")
    _stored_run(settings, "s_two", "run_list", "running").write_text("[]", encoding="utf-8")
    assert preflight.working_runs(settings) == []
    # Asking makes no check and writes nothing: only the two run folders are there.
    assert sorted(p.name for p in Path(settings.data_dir).iterdir()) == ["studies"]


def test_runs_is_asked_before_any_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    settings = _settings(tmp_path)

    def no_checks(_settings: Settings) -> None:
        raise AssertionError("--runs must not run the boot checks")

    monkeypatch.setattr(preflight, "load_settings", lambda: settings)
    monkeypatch.setattr(preflight, "run_checks", no_checks)
    assert preflight.main(["--runs"]) == preflight.EXIT_OK
    assert "preflight:" not in capsys.readouterr().err


# ── preflight --warnings-ok ──────────────────────────────────────────────────


def test_only_the_units_own_start_lets_a_warning_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """After a reboot the engine loads for minutes. The unit failed on that warning."""
    settings = _settings(tmp_path)
    checks = [
        preflight.Check("data_dir", True, "ok"),
        preflight.Check("engine", False, "unreachable", fatal=False),
    ]
    monkeypatch.setattr(preflight, "load_settings", lambda: settings)
    monkeypatch.setattr(preflight, "run_checks", lambda s: iter(checks))
    assert preflight.main([]) == preflight.EXIT_WARN  # a deploy refuses on this
    assert preflight.main(["--warnings-ok"]) == preflight.EXIT_OK
    assert "[WARN] engine: unreachable" in capsys.readouterr().err  # and it is still said
    checks.append(preflight.Check("keys", False, "unreadable"))
    assert preflight.main(["--warnings-ok"]) == preflight.EXIT_REFUSED


# ── python -m qr_llm_evals.store reindex ─────────────────────────────────────


def _study() -> StudyConfig:
    path = ROOT / "packages" / "contracts" / "fixtures" / "study1.json"
    return StudyConfig.model_validate(json.loads(path.read_text(encoding="utf-8")))


def _populated(data_dir: Path) -> tuple[str, list[dict[str, object]]]:
    """A store with one frozen study and two runs; the study id and the indexed runs."""
    study = _study()
    with Store(data_dir) as store:
        study_id = store.freeze_study(study, "# prereg\n").study_id
        for run_id in ("run_a", "run_b"):
            rs = store.create_run(
                Run(
                    run_id=run_id,
                    study_id=study_id,
                    kind="pilot",
                    created_at=NOW,
                    key_name="jachym",
                    host_token_hash="a" * 64,
                    config_hash=config_hash(study),
                )
            )
            rs.append_taint(Taint(sample_ref=f"qrng/c/{run_id}/0", kind="engine_fallback", at=NOW))
        runs = [run.model_dump(mode="json") for run in store.list_runs()]
    return study_id, runs


def test_a_restored_run_folder_is_listed_again_after_a_reindex(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The backup copies the run folders and not the index. Runs are listed from the
    index, and a run's row refers to its study's row, so both are written again."""
    study_id, before = _populated(tmp_path / "live")
    assert len(before) == 2
    # What a restore puts back: the study folders, into a data folder without an index.
    restored = tmp_path / "data"
    shutil.copytree(tmp_path / "live" / "studies", restored / "studies")
    with Store(restored) as store:
        assert store.list_runs() == []

    monkeypatch.setattr(store_cli, "load_settings", lambda: _settings(tmp_path))
    assert store_cli.main(["reindex"]) == 0
    assert capsys.readouterr().out.strip() == (
        "reindexed 2 runs; 0 studies or runs could not be read"
    )
    with Store(restored) as store:
        assert [run.model_dump(mode="json") for run in store.list_runs()] == before
        assert store.index.get_study(study_id)["config_hash"] == config_hash(_study())  # type: ignore[index]
        assert [len(store.index.list_taints(run_id)) for run_id in ("run_a", "run_b")] == [1, 1]
    # A second time changes nothing and adds no row twice.
    assert store_cli.main(["reindex"]) == 0
    with Store(restored) as store:
        assert [len(store.index.list_taints(run_id)) for run_id in ("run_a", "run_b")] == [1, 1]


def test_a_reindex_forgets_the_runs_and_studies_whose_folders_are_gone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """An operator removes old development data from the disk: the lists must not keep it."""
    study_id, before = _populated(tmp_path / "data")
    assert len(before) == 2
    shutil.rmtree(tmp_path / "data" / "studies" / study_id / "runs" / "run_b")
    monkeypatch.setattr(store_cli, "load_settings", lambda: _settings(tmp_path))
    assert store_cli.main(["reindex"]) == 0
    with Store(tmp_path / "data") as store:
        assert [run.run_id for run in store.list_runs()] == ["run_a"]
        assert store.index.list_taints("run_b") == []
    shutil.rmtree(tmp_path / "data" / "studies" / study_id)
    assert store_cli.main(["reindex"]) == 0
    with Store(tmp_path / "data") as store:
        assert store.list_runs() == [] and store.index.get_study(study_id) is None
    capsys.readouterr()


def test_a_run_that_cannot_be_read_is_named_and_the_others_are_indexed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    study_id, _ = _populated(tmp_path / "live")
    restored = tmp_path / "data"
    shutil.copytree(tmp_path / "live" / "studies", restored / "studies")
    damaged = restored / "studies" / study_id / "runs" / "run_a" / "run.json"
    damaged.write_text("{", encoding="utf-8")
    monkeypatch.setattr(store_cli, "load_settings", lambda: _settings(tmp_path))
    assert store_cli.main(["reindex"]) == 1
    said = capsys.readouterr()
    assert said.out.strip() == "reindexed 1 runs; 1 studies or runs could not be read"
    assert f"[FAIL] {study_id}/run_a: " in said.err
    assert damaged.read_text(encoding="utf-8") == "{"  # the folder is left as it is
    with Store(restored) as store:
        assert [run.run_id for run in store.list_runs()] == ["run_b"]


def test_reindex_is_the_only_command(capsys: pytest.CaptureFixture[str]) -> None:
    assert store_cli.main([]) == 2 and store_cli.main(["reindex", "now"]) == 2
    assert "usage: python -m qr_llm_evals.store reindex" in capsys.readouterr().err
