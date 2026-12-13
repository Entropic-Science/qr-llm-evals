"""The data of a run as the analysis reads it: what is stored, and nothing else.

:func:`load_data` reads the archived files of a run folder (score rows, judge
rows, the group phase's values, token records) into an :class:`AnalysisData`.
No scorer module and no live registry is consulted, and nothing here reads a
flag, a caution or a stop. :mod:`~qr_llm_evals.analysis.endpoints` computes
every table from that object.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from qr_llm_evals.store.artifacts import COMPLETED_FINISH_REASONS, iter_jsonl
from qr_llm_evals.store.exclusion import excluded_refs
from qr_llm_evals.store.frames import iter_token_rows
from qr_llm_evals.tier0.schema import Tier0Record
from qr_llm_evals.tier0.table import TokenTable, TokenTableBuilder, as_table

#: Score-row field that carries the study judge's parsed per-sample score.
JUDGE_SCORE_FIELD = "judge_score"


#: The per-arm values of a card, written by the group phase of a run.
GROUP_SUMMARY_FILE = "group_summary.json"


#: The score file of the group phase (``scores/group.jsonl``) and the keys of its rows
#: that are not values.
GROUP_SCORER = "group"


_NOT_A_GROUP_VALUE = frozenset({"sample_ref", "group_incomplete", "group_error"})


@dataclass(frozen=True)
class AnalysisData:
    run_dir: Path
    tier0_source: str | None
    scores: dict[str, dict[str, list[dict[str, Any]]]]
    #: The token records by eval and arm, as columns (``tier0.table``). A data set
    #: built by hand may give lists of records; they are turned into tables here.
    tier0: Mapping[str, Mapping[str, TokenTable]]
    questionnaires: list[dict[str, Any]]
    #: The run's recorded per-token ``top_logprobs`` depth (``request_settings.json``).
    top_logprobs: int | None = None
    #: Sample refs that have a completed generation row. ``exclude_tainted`` has no
    #: generation rows of its own, so the load carries what the exclusion rule needs.
    #: A data set built by hand has none, and every taint then excludes.
    completed: frozenset[str] = frozenset()
    #: The per-arm values the run's group phase stored (``group_summary.json``), by card
    #: and arm. They were computed over the clean replies, whichever way the data is loaded.
    arm_values: dict[str, dict[str, dict[str, Any]]] = field(default_factory=dict)
    #: The frozen study's conditioning block (``study.json``), for the raw-reference
    #: report. ``None`` for a study without the block or a run read without its study.
    conditioning: dict[str, Any] | None = None
    #: Per card, the names of the values the group phase stored (``scores/group.jsonl``).
    #: Such a value is computed over several replies and sits on the row of the first.
    group_fields: dict[str, frozenset[str]] = field(default_factory=dict)
    #: The pooled token records of each arm, built when first asked for and kept:
    #: several outcomes read the whole stream of a run (``_pooled``).
    _pools: dict[bool, dict[str, TokenTable]] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        tables = {
            card: {arm: as_table(records) for arm, records in arms.items()}
            for card, arms in self.tier0.items()
        }
        object.__setattr__(self, "tier0", tables)


def _read_object(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    value = json.loads(path.read_text(encoding="utf-8"))
    return value if isinstance(value, dict) else {}


def load_data(run_dir: Path, *, include_tainted: bool = False) -> AnalysisData:
    """Load only archived inputs; scorer modules and the live registry are never consulted.

    The clean primary analysis drops tainted samples (engine fallback, degraded
    entropy, stream errors: the plan's exclusion rule, which ``excluded_refs``
    applies). An excluded row is dropped whatever else the arm holds: an arm
    whose every sample on a card is excluded has no clean rows there, and the
    endpoints of that card are then unavailable for it. ``include_tainted=True``
    keeps them, labelled by the arm they were *assigned* to, for the "nothing
    left out" sensitivity analysis; such a load never feeds a quantum claim.
    """
    run = _read_object(run_dir / "run.json")
    scores: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    tier0: dict[str, dict[str, TokenTable]] = defaultdict(dict)
    arm_values: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    group_fields: dict[str, set[str]] = defaultdict(set)
    # The exclusion rule needs to know which samples completed, so the generation
    # rows of every card are read before the taints are applied.
    completed_in: dict[Path, set[str]] = {}
    for arm_dir in sorted((run_dir / "arms").glob("*")):
        cards_dir = arm_dir / "cards"
        for card_dir in sorted(cards_dir.glob("*")) if cards_dir.is_dir() else []:
            completed_in[card_dir] = {
                str(row["sample_ref"])
                for row in iter_jsonl(card_dir / "generations.jsonl")
                if row.get("finish_reason") in COMPLETED_FINISH_REASONS
            }
    completed: frozenset[str] = frozenset().union(*completed_in.values())
    tainted = set() if include_tainted else excluded_refs(run_dir, completed)
    for arm_dir in sorted((run_dir / "arms").glob("*")):
        cards_dir = arm_dir / "cards"
        # One table for the arm's token records, and where each eval's rows lie in it.
        # An eval's table is then a slice of the arm's: the whole stream of an arm, which
        # several outcomes read, is that table again and no second copy (``_pooled``).
        tokens = TokenTableBuilder()
        spans: list[tuple[str, int, int]] = []
        for card_dir in sorted(cards_dir.glob("*")) if cards_dir.is_dir() else []:
            clean_refs = completed_in[card_dir] - tainted
            merged: dict[str, dict[str, Any]] = {}
            for score_path in sorted((card_dir / "scores").glob("*.jsonl")):
                for row in iter_jsonl(score_path):
                    ref = str(row.get("sample_ref", ""))
                    # ``clean_refs`` is empty for a card directory without generation
                    # rows, and every row is then kept. A tainted row never is.
                    if ref in tainted or (clean_refs and ref not in clean_refs):
                        continue
                    merged.setdefault(ref, {"sample_ref": ref}).update(row)
                    if score_path.stem == GROUP_SCORER:
                        group_fields[card_dir.name].update(
                            name for name in row if name not in _NOT_A_GROUP_VALUE
                        )
            # Judged cards: the study judge's per-sample score (judge/<judge_id>.jsonl)
            # joins the score row so judged endpoints have a value to analyse.
            for judge_path in sorted((card_dir / "judge").glob("*.jsonl")):
                for row in iter_jsonl(judge_path):
                    ref = str(row.get("sample_ref", ""))
                    if ref in tainted or (clean_refs and ref not in clean_refs):
                        continue
                    value = row.get("score")
                    if isinstance(value, int | float) and not isinstance(value, bool):
                        merged.setdefault(ref, {"sample_ref": ref})[JUDGE_SCORE_FIELD] = float(
                            value
                        )
                    # Named values the card read from the same reply (JudgeRow.fields). A row
                    # may hold them without a score: a graded answer with no stated confidence.
                    extra = row.get("fields")
                    for name, number in extra.items() if isinstance(extra, dict) else ():
                        if isinstance(number, int | float) and not isinstance(number, bool):
                            merged.setdefault(ref, {"sample_ref": ref})[str(name)] = float(number)
            scores[card_dir.name][arm_dir.name].extend(merged.values())
            summary = _read_object(card_dir / GROUP_SUMMARY_FILE)
            if isinstance(summary.get("values"), dict):
                arm_values[card_dir.name][arm_dir.name] = summary
            start = len(tokens)
            for row in iter_token_rows(card_dir):
                if row.get("sample_ref") in tainted:
                    continue
                try:
                    tokens.add(Tier0Record.model_validate(row))
                except ValueError:
                    continue
            if len(tokens) > start:
                spans.append((card_dir.name, start, len(tokens)))
        arm_tokens = tokens.build()
        for card_id, start, stop in spans:
            tier0[card_id][arm_dir.name] = arm_tokens[start:stop]
    readiness = _read_object(run_dir / "readiness.json")
    source = run.get("tier0_source") or readiness.get("tier0_source")
    depth = _read_object(run_dir / "request_settings.json").get("top_logprobs")
    return AnalysisData(
        run_dir=run_dir,
        tier0_source=str(source) if source else None,
        scores={card: dict(arms) for card, arms in scores.items()},
        tier0={card: dict(arms) for card, arms in tier0.items()},
        questionnaires=list(iter_jsonl(run_dir / "questionnaires.jsonl")),
        top_logprobs=depth if isinstance(depth, int) and not isinstance(depth, bool) else None,
        completed=completed,
        arm_values={card: dict(arms) for card, arms in arm_values.items()},
        conditioning=_study_conditioning(run_dir),
        group_fields={card: frozenset(names) for card, names in group_fields.items()},
    )


def _study_conditioning(run_dir: Path) -> dict[str, Any] | None:
    """The conditioning block of the frozen study the run belongs to (``studies/<id>/study.json``)."""
    config = _read_object(run_dir.parent.parent / "study.json").get("config")
    block = config.get("conditioning") if isinstance(config, dict) else None
    return block if isinstance(block, dict) else None


def tainted_refs(run_dir: Path) -> set[str]:
    """Sample refs the run marked as tainted (``taints.jsonl``), whatever the kind.

    This is not the set the clean analysis leaves out: that is ``excluded_refs``.
    """
    return {
        str(row["sample_ref"])
        for row in iter_jsonl(run_dir / "taints.jsonl")
        if row.get("sample_ref")
    }


def exclude_tainted(data: AnalysisData) -> AnalysisData:
    """The clean view of a ``load_data(..., include_tainted=True)`` load.

    Same result as ``load_data(run_dir)`` without a second pass over the files, so
    the two versions of an analysis (clean and nothing-left-out) cost one load of
    the token records. A table that holds none of the excluded samples is shared
    by both; the others are copied without them. The rule is ``excluded_refs``,
    applied to the completed samples the load carries.
    """
    tainted = excluded_refs(data.run_dir, data.completed)
    if not tainted:
        return data
    return replace(
        data,
        scores={
            card: {
                arm: [row for row in rows if row.get("sample_ref") not in tainted]
                for arm, rows in arms.items()
            }
            for card, arms in data.scores.items()
        },
        tier0={
            card: {arm: table.without(tainted) for arm, table in arms.items()}
            for card, arms in data.tier0.items()
        },
    )


__all__ = [
    "GROUP_SCORER",
    "GROUP_SUMMARY_FILE",
    "JUDGE_SCORE_FIELD",
    "AnalysisData",
    "exclude_tainted",
    "load_data",
    "tainted_refs",
]
