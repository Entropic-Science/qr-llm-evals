"""Bundle layout under ``QR_EVALS_DATA_DIR`` (spec §4.5) as typed path helpers.

::

    <root>/
    ├── index.sqlite                      the SQLite index (rebuildable; never exported)
    ├── _quarantine/<date>/…              invalidated artifacts, moved never deleted
    ├── _cache/bundles/<study_id>/…       built bundles (derived; rebuilt when a study changes)
    └── studies/<study_id>/
        ├── study.json · prereg.md · prereg.sha256 · expectations.md · LICENSE-data · README.md
        └── runs/<run_id>/
            ├── run.json · readiness.json · readiness_log.jsonl · taints.jsonl
            ├── flags.jsonl                    what the result checks flagged; never an exclusion
            ├── run-order.json                 designed studies: the full runs before this one
            ├── arms/<arm_id>/cards/<card_id>/{generations.jsonl, tier0.jsonl.zst, judge/, scores/, inspect/}
            │       │   tier0.jsonl.zst: the token records, JSON lines in zstd frames (store/frames.py);
            │       │   a run made before December 2026 has a plain tier0.jsonl instead, or both
            │       └── set_aside/{generations.jsonl, tier0.jsonl.zst}   replies the fallback rule set
            │           aside; kept, and read by no analysis except the report that counts them
            ├── sessions/<session_id>.json · questionnaires.jsonl · observers.jsonl
            └── analysis/<analysis_id>/{plan.json, tables/, figures/, narrative.md, manifest.json}

Every identifier that becomes a path segment goes through :func:`safe_segment`,
so a crafted ``run_id`` such as ``../../etc`` can never escape the data root.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from qr_llm_evals.cards.result_checks import FALLBACK_SET_ASIDE_DIR

INDEX_DB_NAME = "index.sqlite"
STUDIES_DIR = "studies"
QUARANTINE_DIR = "_quarantine"
CACHE_DIR = "_cache"
#: The token records of an arm's eval: JSON lines in zstd frames (``store/frames.py``),
#: and the plain file of a run made before the frames. A reader looks for both.
TOKEN_FRAMES_NAME = "tier0.jsonl.zst"  # nosec B105 - a file name
TOKEN_ROWS_NAME = "tier0.jsonl"  # nosec B105 - a file name
TOKEN_FILE_NAMES = (TOKEN_ROWS_NAME, TOKEN_FRAMES_NAME)
#: Under an arm and card folder: the replies the fallback rule set aside.
SET_ASIDE_DIR = FALLBACK_SET_ASIDE_DIR

_SEGMENT = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


def safe_segment(value: str, *, what: str = "identifier") -> str:
    """Return ``value`` if it is a safe single path segment, else raise ``ValueError``."""
    if not _SEGMENT.match(value) or value in {".", ".."} or ".." in value:
        raise ValueError(f"{what} {value!r} is not a safe path segment")
    return value


@dataclass(frozen=True, slots=True)
class ArmCardDir:
    """``runs/<run_id>/arms/<arm_id>/cards/<card_id>/`` — one JSONL family per engine phase."""

    path: Path

    @property
    def generations_jsonl(self) -> Path:
        return self.path / "generations.jsonl"

    @property
    def tier0_frames(self) -> Path:
        """The token records: JSON lines in zstd frames (``store/frames.py``). Written here."""
        return self.path / TOKEN_FRAMES_NAME

    @property
    def tier0_jsonl(self) -> Path:
        """The plain token records of a run made before the frames. Read, never written."""
        return self.path / TOKEN_ROWS_NAME

    @property
    def set_aside_dir(self) -> Path:
        """Replies the fallback rule set aside, with their token records.

        They are kept in files of their own, so that every reader of
        ``generations.jsonl`` and of the token records finds one reply for a
        sample without having to know about attempts.
        """
        return self.path / SET_ASIDE_DIR

    @property
    def set_aside_generations_jsonl(self) -> Path:
        return self.set_aside_dir / "generations.jsonl"

    @property
    def set_aside_tier0_frames(self) -> Path:
        return self.set_aside_dir / TOKEN_FRAMES_NAME

    @property
    def judge_dir(self) -> Path:
        return self.path / "judge"

    def judge_jsonl(self, judge_id: str) -> Path:
        return self.judge_dir / f"{safe_segment(judge_id, what='judge_id')}.jsonl"

    @property
    def scores_dir(self) -> Path:
        return self.path / "scores"

    def scores_jsonl(self, scorer: str) -> Path:
        return self.scores_dir / f"{safe_segment(scorer, what='scorer')}.jsonl"

    @property
    def inspect_dir(self) -> Path:
        return self.path / "inspect"

    def inspect_log(self, name: str) -> Path:
        return self.inspect_dir / f"{safe_segment(name, what='inspect log name')}.eval"


@dataclass(frozen=True, slots=True)
class RunDir:
    """``studies/<study_id>/runs/<run_id>/``."""

    path: Path

    @property
    def run_json(self) -> Path:
        return self.path / "run.json"

    @property
    def readiness_json(self) -> Path:
        return self.path / "readiness.json"

    @property
    def readiness_log_jsonl(self) -> Path:
        """Every readiness check made for the run, also one that refused the start."""
        return self.path / "readiness_log.jsonl"

    @property
    def request_settings_json(self) -> Path:
        """Deployment request settings the run actually used (e.g. ``top_logprobs``)."""
        return self.path / "request_settings.json"

    @property
    def taints_jsonl(self) -> Path:
        return self.path / "taints.jsonl"

    @property
    def flags_jsonl(self) -> Path:
        """Result-check flags, one line per flag, beside ``taints.jsonl``."""
        return self.path / "flags.jsonl"

    @property
    def withdrawn_md(self) -> Path:
        return self.path / "WITHDRAWN.md"

    @property
    def arms_dir(self) -> Path:
        return self.path / "arms"

    def arm_card(self, arm_id: str, card_id: str) -> ArmCardDir:
        return ArmCardDir(
            self.arms_dir
            / safe_segment(arm_id, what="arm_id")
            / "cards"
            / safe_segment(card_id, what="card_id")
        )

    @property
    def sessions_dir(self) -> Path:
        return self.path / "sessions"

    def session_json(self, session_id: str) -> Path:
        return self.sessions_dir / f"{safe_segment(session_id, what='session_id')}.json"

    @property
    def questionnaires_jsonl(self) -> Path:
        return self.path / "questionnaires.jsonl"

    @property
    def observers_jsonl(self) -> Path:
        return self.path / "observers.jsonl"

    @property
    def analysis_root(self) -> Path:
        return self.path / "analysis"

    def analysis_dir(self, analysis_id: str) -> Path:
        return self.analysis_root / safe_segment(analysis_id, what="analysis_id")


@dataclass(frozen=True, slots=True)
class StudyDir:
    """``studies/<study_id>/`` — the frozen study and everything exported in its bundle."""

    path: Path

    @property
    def study_id(self) -> str:
        return self.path.name

    @property
    def study_json(self) -> Path:
        return self.path / "study.json"

    @property
    def prereg_md(self) -> Path:
        return self.path / "prereg.md"

    @property
    def prereg_sha256(self) -> Path:
        return self.path / "prereg.sha256"

    @property
    def expectations_md(self) -> Path:
        return self.path / "expectations.md"

    @property
    def licence_data(self) -> Path:
        return self.path / "LICENSE-data"

    @property
    def registration_md(self) -> Path:
        """The registration text of a study with a decision module, written at its freeze."""
        return self.path / "registration.md"

    @property
    def readme_md(self) -> Path:
        return self.path / "README.md"

    @property
    def runs_dir(self) -> Path:
        return self.path / "runs"

    def run(self, run_id: str) -> RunDir:
        return RunDir(self.runs_dir / safe_segment(run_id, what="run_id"))

    def run_ids(self) -> list[str]:
        if not self.runs_dir.is_dir():
            return []
        return sorted(p.name for p in self.runs_dir.iterdir() if (p / "run.json").is_file())


@dataclass(frozen=True, slots=True)
class DataRoot:
    """``QR_EVALS_DATA_DIR`` (default ``/var/lib/qr-llm-evals``)."""

    path: Path

    @property
    def index_db(self) -> Path:
        return self.path / INDEX_DB_NAME

    @property
    def studies_dir(self) -> Path:
        return self.path / STUDIES_DIR

    @property
    def quarantine_dir(self) -> Path:
        return self.path / QUARANTINE_DIR

    @property
    def bundle_cache_dir(self) -> Path:
        """Built bundles, outside ``studies/`` so that no bundle holds one."""
        return self.path / CACHE_DIR / "bundles"

    def study(self, study_id: str) -> StudyDir:
        return StudyDir(self.studies_dir / safe_segment(study_id, what="study_id"))

    def study_ids(self) -> list[str]:
        if not self.studies_dir.is_dir():
            return []
        return sorted(p.name for p in self.studies_dir.iterdir() if (p / "study.json").is_file())

    def contains(self, path: Path) -> bool:
        """True if ``path`` resolves inside the data root (used by ``quarantine``)."""
        try:
            path.resolve().relative_to(self.path.resolve())
        except ValueError:
            return False
        return True


__all__ = [
    "CACHE_DIR",
    "INDEX_DB_NAME",
    "QUARANTINE_DIR",
    "SET_ASIDE_DIR",
    "STUDIES_DIR",
    "ArmCardDir",
    "DataRoot",
    "RunDir",
    "StudyDir",
    "safe_segment",
]
