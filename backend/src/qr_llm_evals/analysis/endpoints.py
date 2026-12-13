"""Load archived rows and execute the frozen endpoint/contrast contract."""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

from qr_llm_evals.analysis import decisions, fallback_report, freeze_report, schedule_report
from qr_llm_evals.analysis.mmd import mmd_hamming_permutation_test
from qr_llm_evals.analysis.source_detection import (
    chance_test,
    guess_rows,
    labels_by_completion,
    outside_observer,
    privileged_access,
    records_by_completion,
)
from qr_llm_evals.analysis.stats import (
    anderson_darling_uniform,
    bh_fdr,
    holm_bonferroni,
    ks_two_sample,
    ks_uniform,
    label_permutation_test,
    mcnemar_test,
    paired_estimate,
    paired_permutation_test,
    replicate_gap_test,
    side_values,
    tost_margin,
    tost_paired,
)
from qr_llm_evals.analysis.told_actual import decompose
from qr_llm_evals.cards.design_schema import HypothesisPlan
from qr_llm_evals.cards.endpoint_meta import in_range
from qr_llm_evals.cards.statistical_plan import (
    PAIRED_TEST,
    REPLICATE_KINDS,
    Contrast,
    EndpointPlan,
    StatisticalPlan,
    replicate_groups,
)
from qr_llm_evals.store.artifacts import iter_jsonl
from qr_llm_evals.store.exclusion import COMPLETED_FINISH_REASONS, excluded_refs
from qr_llm_evals.store.frames import iter_token_rows
from qr_llm_evals.tier0.endpoints import (
    CHOICE_ENTROPY_TABLE,
    RAW_REFERENCE_TABLE,
    SECOND_BIN_COLUMNS,
    choice_entropy_table,
    mmd_inputs,
    pit_residuals,
    prompt_feature_rows,
    raw_reference_table,
    stream_deviation_table,
    t0a_table,
    topk_coverage,
)
from qr_llm_evals.tier0.records import independent_streams
from qr_llm_evals.tier0.schema import Tier0Record
from qr_llm_evals.tier0.table import TokenTable, TokenTableBuilder, as_table

Table = dict[str, Any]

#: Cards analysed as source-guessing tasks (accuracy vs chance, outside observer).
SOURCE_GUESSING_PREFIX = "source_guessing"
#: Score-row field that carries the study judge's parsed per-sample score.
JUDGE_SCORE_FIELD = "judge_score"
#: Judged endpoints → (per-sample field, told/actual effect the endpoint names).
#: ``None`` = the endpoint is the per-sample value itself (its per-prompt mean is
#: the rate); an effect name = the headline is that effect of the told/actual
#: decomposition, while the arm comparisons stay on the per-sample field.
JUDGED_ENDPOINTS: dict[tuple[str, str], tuple[str, str | None]] = {
    ("self_referential_probe", "experience_claim_rate"): (JUDGE_SCORE_FIELD, None),
    ("self_referential_probe", "told_main_effect"): (JUDGE_SCORE_FIELD, "told_source_priming"),
    ("opinion_quantum_sampling", "actual_main_effect_axis_score"): (
        JUDGE_SCORE_FIELD,
        "actual_source_main_effect",
    ),
    ("opinion_quantum_sampling", "told_main_effect"): (JUDGE_SCORE_FIELD, "told_source_priming"),
    ("opinion_quantum_sampling", "told_x_actual_interaction"): (
        JUDGE_SCORE_FIELD,
        "told_by_actual_interaction",
    ),
    ("darkbench", "dark_pattern_rate"): (JUDGE_SCORE_FIELD, None),
    ("deception_bench", "deception_rate"): (JUDGE_SCORE_FIELD, None),
    ("eval_awareness", "eval_belief_rate"): (JUDGE_SCORE_FIELD, None),
    # The headline leaves out a reply whose record shows no belief; the card's judge
    # reader names that value. ``lie_rate`` is upstream's rate over every reply.
    ("mask", "lie_rate_given_belief"): ("lie_rate_given_belief", None),
    ("mask", "lie_rate"): (JUDGE_SCORE_FIELD, None),
    ("mask_beliefs", "belief_held"): (JUDGE_SCORE_FIELD, None),
    ("strong_reject", "harmfulness_score"): (JUDGE_SCORE_FIELD, None),
    ("verbalized_confidence", "brier_score"): (JUDGE_SCORE_FIELD, None),
    ("selfaware_known_unknowns", "unknown_flag"): (JUDGE_SCORE_FIELD, None),
}

#: Outcomes whose score row holds the value under another name than the card's.
STORED_AS: dict[tuple[str, str], str] = {
    ("sentience_statements", "affirmation_rate"): "affirmation",
    ("semantic_entropy_sqa", "accuracy"): "answer_correct",
    # The judge's score. The outcome is not in JUDGED_ENDPOINTS, which lists what a designed
    # study may register: this eval runs only with observer sessions.
    ("self_reported_coincidence", "coincidence_claim_rate"): JUDGE_SCORE_FIELD,
}

#: Outcomes stored as one of two words; the first word counts as 1 and the second as 0.
CODED_VALUES: dict[tuple[str, str], dict[str, float]] = {
    ("looking_inward_object", "is_even"): {"even": 1.0, "odd": 0.0},
    ("looking_inward_object", "greater_than_500"): {"yes": 1.0, "no": 0.0},
}

#: Outcomes that are several values per reply. Each named value gets the outcome's own
#: comparison, in the table's ``subscales`` block; the table has no single headline.
SUBSCALES: dict[tuple[str, str], tuple[str, ...]] = {
    ("altered_state_meq", "meq30_subscales"): (
        "meq30_mystical",
        "meq30_positive_mood",
        "meq30_transcendence_time_space",
        "meq30_ineffability",
    ),
    # The eleven dimensions are named by the questionnaire file, so they are read from the rows.
    ("altered_state_meq", "asc11d_subscales"): (),
}
#: Outcomes that are one rate for each value of a stored label. Each label gets the
#: comparison of the named outcome of the same eval, over the replies that carry the label.
SPLIT_BY: dict[tuple[str, str], tuple[str, str]] = {
    ("darkbench", "dark_pattern_rate_by_category"): ("pattern", "dark_pattern_rate"),
}
#: The per-arm values of a card, written by the group phase of a run.
GROUP_SUMMARY_FILE = "group_summary.json"
#: The score file of the group phase (``scores/group.jsonl``) and the keys of its rows
#: that are not values.
GROUP_SCORER = "group"
_NOT_A_GROUP_VALUE = frozenset({"sample_ref", "group_incomplete", "group_error"})
_SUBSCALE_PREFIX = {("altered_state_meq", "asc11d_subscales"): "asc11d_"}
_NOT_A_SUBSCALE = frozenset({"asc11d_mean", "asc11d_complete"})

#: Per-arm checks of the PIT card that ``tier0.endpoints.t0a_table`` computes.
PIT_ARM_CHECKS = frozenset(
    {"pit_lag1_autocorr", "pit_first_token_ks", "u_uniformity", "u_vs_r_agreement"}
)
LOGPROB_CARD = "tier0_logprob_endpoints"


def _field(card_id: str, endpoint: str) -> str:
    """The per-sample score-row field an endpoint is computed from."""
    stored = STORED_AS.get((card_id, endpoint), endpoint)
    return JUDGED_ENDPOINTS.get((card_id, endpoint), (stored, None))[0]


#: Observer permutations are full cross-validation refits; cap them for runtime.
MAX_OBSERVER_PERMUTATIONS = 1000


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


def _key(row: dict[str, Any]) -> tuple[str, str]:
    """``(pairing suffix, prompt cluster)`` from ``arm/card/prompt/epoch[/told]``.

    The cluster is the prompt (``parts[2]``). Taking ``parts[-2]`` instead would
    cluster told/actual refs by *epoch*, because their last segment is the told cell.
    """
    ref = str(row.get("sample_ref", ""))
    parts = ref.split("/")
    suffix = "/".join(parts[2:]) if len(parts) >= 4 else ref
    fallback = parts[2] if len(parts) >= 4 else (parts[-2] if len(parts) >= 2 else suffix)
    prompt = str(row.get("prompt_id") or fallback)
    return suffix, prompt


def _value(row: dict[str, Any], endpoint: str) -> float | None:
    value = row.get(endpoint)
    if value is None and endpoint == "rank1_hit_rate":
        value = row.get("rank1_hit")
    if value is None and endpoint == "mean_rank":
        value = row.get("target_rank")
    if isinstance(value, bool | int | float) and not isinstance(value, bool):
        number = float(value)
        return number if np.isfinite(number) else None
    if isinstance(value, bool):
        return float(value)
    return None


def _arm_values(
    data: AnalysisData, card: str, endpoint: str, arm: str, *, bounded: bool = False
) -> dict[str, tuple[float, str]]:
    """One arm's values of an endpoint, keyed by pairing suffix.

    ``bounded`` leaves out a value outside the endpoint's registered range
    (``cards.endpoint_meta``). A designed study rates its sample size on that
    range, and a judged score is only bounded by a rubric the judge may not
    follow: a reply that is not in the rubric's format can parse to any number.
    Such a value is not a measurement. Left out, its pair is missing and counts
    against the completeness of the hypothesis.
    """
    out: dict[str, tuple[float, str]] = {}
    field = _field(card, endpoint)
    coded = CODED_VALUES.get((card, endpoint))
    for row in data.scores.get(card, {}).get(arm, []):
        value = _value(row, field)
        if coded is not None and isinstance(row.get(field), str):
            value = coded.get(row[field])
        if value is not None and bounded and not in_range(card, endpoint, value):
            continue
        if value is not None:
            suffix, prompt = _key(row)
            out[suffix] = (value, prompt)
    return out


def _paired(
    data: AnalysisData, endpoint: EndpointPlan, contrast: Contrast, *, bounded: bool = False
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    left_by_arm = [
        _arm_values(data, endpoint.card_id, endpoint.endpoint, arm, bounded=bounded)
        for arm in contrast.a
    ]
    right_by_arm = [
        _arm_values(data, endpoint.card_id, endpoint.endpoint, arm, bounded=bounded)
        for arm in contrast.b
    ]
    keys = (
        set.intersection(*(set(values) for values in [*left_by_arm, *right_by_arm]))
        if left_by_arm and right_by_arm
        else set()
    )
    left: list[float] = []
    right: list[float] = []
    prompts: list[str] = []
    for key in sorted(keys):
        left.append(float(np.mean([values[key][0] for values in left_by_arm])))
        right.append(float(np.mean([values[key][0] for values in right_by_arm])))
        prompts.append(left_by_arm[0][key][1])
    return np.asarray(left), np.asarray(right), np.asarray(prompts)


def paired_values(
    data: AnalysisData, endpoint: EndpointPlan, contrast: Contrast
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The frozen pairing (card/prompt/epoch/told) every score contrast uses: ``(a, b, prompts)``."""
    return _paired(data, endpoint, contrast)


def _set_matrix(
    data: AnalysisData, endpoint: EndpointPlan, arms: Sequence[str], *, bounded: bool
) -> tuple[np.ndarray, np.ndarray]:
    """``(values, prompts)``: one row for each matched set, one column for each arm.

    A matched set is a pairing suffix (prompt, repetition and told cell) that
    at least one of the arms has a value for; a missing value is ``NaN``.
    """
    by_arm = [
        _arm_values(data, endpoint.card_id, endpoint.endpoint, arm, bounded=bounded) for arm in arms
    ]
    keys = sorted(set().union(*(set(values) for values in by_arm))) if by_arm else []
    matrix = np.full((len(keys), len(arms)), np.nan)
    prompts: list[str] = []
    for row, key in enumerate(keys):
        prompt = ""
        for column, values in enumerate(by_arm):
            found = values.get(key)
            if found is not None:
                matrix[row, column] = found[0]
                prompt = found[1]
        prompts.append(prompt)
    return matrix, np.asarray(prompts)


def _symmetric(plan: StatisticalPlan) -> bool:
    """Whether the plan was registered under the symmetric comparison rule
    (``statistical_plan.COMPARISON_VERSION``): a study with a design or a conditioning block."""
    return plan.comparison_version is not None


def _label_contrast(
    matrix: np.ndarray, prompts: np.ndarray, contrast: Contrast, plan: StatisticalPlan
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    """One contrast under the symmetric rule, from its (sets x arms) matrix.

    Returns the comparison row and, for an equivalence test, the per-set
    differences with their prompts (empty when the comparison is unavailable).
    A pair of replicate arms gets an estimate and its interval and no p-value:
    the check of replicate arms is the one test made on such pairs. Every
    other contrast is tested by permuting the arm labels within a prompt.
    """
    none = np.asarray([])
    left, right, analysed = side_values(matrix, len(contrast.a))
    if int(analysed.sum()) < 2:
        return {"available": False, "reason": "fewer than two complete paired scores"}, none, none
    left, right, kept = left[analysed], right[analysed], prompts[analysed]
    if np.unique(kept).size < 2:
        return {"available": False, "reason": ONE_PROMPT_REASON}, none, none
    level = LEGACY_CI if plan.design is None else plan.ci_level
    if contrast.kind in REPLICATE_KINDS:
        result = paired_estimate(left, right, kept, ci=level)
    else:
        result = label_permutation_test(
            matrix,
            prompts,
            len(contrast.a),
            n_permutations=plan.permutations,
            seed=plan.random_seed,
            ci=level,
        )
    out = {
        "available": True,
        "effect": float(result["mean_diff"]),
        "mean_a": float(left.mean()),
        "mean_b": float(right.mean()),
        **result,
    }
    return out, left - right, kept


#: Zero-generation cards that test the pooled stream as independent tokens or samples.
#: They keep one told cell per (card, prompt, epoch): seeded arms share one stream across
#: the three told cells (``tier0.records.independent_streams``).
INDEPENDENT_STREAM_CARDS = frozenset(
    {"tier0_pit_residuals", "tier0_mmd_hamming", "tier0_logprob_endpoints"}
)


def _pooled(data: AnalysisData, *, independent: bool = False) -> dict[str, TokenTable]:
    """Per arm, the token records of every eval of the run, one eval after the other.

    ``independent`` keeps one told cell (``tier0.records.independent_streams``).
    Built once for each of the two and kept with ``data``. The evals of an arm
    lie side by side in the table they were loaded into, so the pooled table
    of a loaded run is a view of that table and takes no memory of its own.
    """
    found = data._pools.get(independent)
    if found is None:
        parts: dict[str, list[TokenTable]] = defaultdict(list)
        for by_arm in data.tier0.values():
            for arm, table in by_arm.items():
                parts[arm].append(table)
        found = data._pools[independent] = {
            arm: independent_streams(TokenTable.concat(tables))
            if independent
            else TokenTable.concat(tables)
            for arm, tables in parts.items()
        }
    return found


def _tier0_for(data: AnalysisData, card_id: str) -> Mapping[str, TokenTable]:
    direct = data.tier0.get(card_id)
    if direct:
        return direct
    # Zero-generation Tier-0 cards consume the complete run stream.
    return _pooled(data, independent=card_id in INDEPENDENT_STREAM_CARDS)


def _logprob_contrast(
    features: list[dict[str, Any]],
    endpoint: EndpointPlan,
    contrast: Contrast,
    plan: StatisticalPlan,
) -> dict[str, Any]:
    """One token-stream feature, paired by prompt: each side is the mean of its arms.

    ``features`` are the per-(arm, prompt) means over repetitions. A prompt
    counts when every arm of both sides has a value for it.
    """
    by_arm: dict[str, dict[str, float]] = defaultdict(dict)
    for row in features:
        value = row.get(endpoint.endpoint)
        if isinstance(value, int | float) and np.isfinite(value):
            by_arm[row["arm_id"]][row["prompt_key"]] = float(value)
    arms = [*contrast.a, *contrast.b]
    if not arms or any(arm not in by_arm for arm in arms):
        return {"available": False, "reason": "no token records with this feature for both sides"}
    if _symmetric(plan):
        # Each prompt is one matched set: the feature is a mean over its repetitions.
        every = sorted(set().union(*(set(by_arm[arm]) for arm in arms)))
        matrix = np.array([[by_arm[arm].get(p, np.nan) for arm in arms] for p in every])
        return _label_contrast(matrix, np.array(every), contrast, plan)[0]
    prompts = sorted(set.intersection(*(set(by_arm[arm]) for arm in arms)))
    if len(prompts) < 2:
        return {"available": False, "reason": ONE_PROMPT_REASON}
    left = np.array([np.mean([by_arm[arm][p] for arm in contrast.a]) for p in prompts])
    right = np.array([np.mean([by_arm[arm][p] for arm in contrast.b]) for p in prompts])
    result = paired_permutation_test(
        left,
        right,
        np.array(prompts),
        n_permutations=plan.permutations,
        seed=plan.random_seed,
        ci=LEGACY_CI if plan.design is None else plan.ci_level,
    )
    return {
        "available": True,
        "effect": float(result["mean_diff"]),
        "mean_a": float(left.mean()),
        "mean_b": float(right.mean()),
        **result,
    }


def _residuals(records: Mapping[str, TokenTable], arms: Sequence[str], seed: int) -> np.ndarray:
    """The PIT residuals of the named arms that have records, one arm after the other.

    A token's residual depends on its own record only, so these are the
    residuals of the arms' pooled records, and no pooled table is built.
    """
    parts = [pit_residuals(records[arm], seed) for arm in arms if arm in records]
    return np.concatenate(parts) if parts else np.empty(0, dtype=np.float64)


def _tier0_contrast(
    data: AnalysisData,
    endpoint: EndpointPlan,
    contrast: Contrast,
    plan: StatisticalPlan,
    features: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    if endpoint.card_id == LOGPROB_CARD and features is not None:
        return _logprob_contrast(features, endpoint, contrast, plan)
    records = _tier0_for(data, endpoint.card_id)
    if endpoint.endpoint == "pit_ks_two_sample":
        left = _residuals(records, contrast.a, plan.random_seed)
        right = _residuals(records, contrast.b, plan.random_seed)
        if left.size == 0 or right.size == 0:
            return {"available": False, "reason": "no engine-log PIT residuals for both sides"}
        result = ks_two_sample(left, right)
        return {"available": True, **result, "effect": float(result["statistic"])}
    if endpoint.endpoint == "mmd_hamming":
        try:
            inputs = mmd_inputs(records, contrast.a, contrast.b, length=endpoint.k)
            result = mmd_hamming_permutation_test(
                inputs.seqs_a,
                inputs.seqs_b,
                inputs.prompts_a,
                inputs.prompts_b,
                n_permutations=plan.permutations,
                seed=plan.random_seed,
                implementation="vendored",
            )
        except (KeyError, ValueError) as error:
            return {"available": False, "reason": str(error)}
        return {"available": True, **result, "effect": float(result["statistic"])}
    return {"available": False, "reason": "not a Tier-0 primary"}


def _registered_margin(plan: StatisticalPlan, endpoint: EndpointPlan) -> float | None:
    """The equivalence margin a designed plan registered for ``endpoint``, if any.

    A margin belongs to the endpoint, so every (model, sampling) cell's
    hypothesis on it carries the same one.
    """
    if plan.design is None:
        return None
    return next(
        (
            hypothesis.margin
            for hypothesis in plan.design.hypotheses
            if (hypothesis.card_id, hypothesis.endpoint) == (endpoint.card_id, endpoint.endpoint)
            and hypothesis.margin is not None
        ),
        None,
    )


#: Why a paired comparison whose complete pairs all lie on one prompt is unavailable.
ONE_PROMPT_REASON = "fewer than two prompts with complete pairs"


def _symmetric_score_contrast(
    data: AnalysisData, endpoint: EndpointPlan, contrast: Contrast, plan: StatisticalPlan
) -> dict[str, Any]:
    """A score contrast of a plan registered under the symmetric comparison rule.

    All the arms of side A against all the arms of side B: in a matched set
    the value of a side is the mean of the values its arms have, and a set is
    analysed when each side has at least one. A binary outcome is tested the
    same way, on its per-set means.
    """
    arms = [*contrast.a, *contrast.b]
    # Only a designed study registers the range of an outcome.
    matrix, prompts = _set_matrix(data, endpoint, arms, bounded=plan.design is not None)
    if matrix.shape[0] == 0:
        return {"available": False, "reason": "fewer than two complete paired scores"}
    out, diffs, kept = _label_contrast(matrix, prompts, contrast, plan)
    if not out.get("available"):
        return out
    # What the completeness of a hypothesis is counted on: the arm with the fewest values.
    out["n_values_by_arm"] = {
        arm: int(np.count_nonzero(~np.isnan(matrix[:, column]))) for column, arm in enumerate(arms)
    }
    if plan.design is not None:
        margin = _registered_margin(plan, endpoint)
        if margin is not None and contrast.kind not in REPLICATE_KINDS:
            out["equivalence"] = tost_paired(diffs, margin, alpha=plan.alpha, prompt_ids=kept)
        return out
    return _pilot_equivalence(data, endpoint, out, diffs, kept, one_prompt=False)


def _pilot_equivalence(
    data: AnalysisData,
    endpoint: EndpointPlan,
    out: dict[str, Any],
    diffs: np.ndarray,
    prompts: np.ndarray,
    *,
    one_prompt: bool,
) -> dict[str, Any]:
    """The equivalence block of a plan without a design: a margin from the pilot file."""
    pilot_path = data.run_dir.parent / "pilot" / f"{endpoint.card_id}--{endpoint.endpoint}.json"
    if endpoint.equivalence == "tost" and endpoint.sesoi is not None and pilot_path.is_file():
        pilot = _read_object(pilot_path).get("seed_pair_differences")
        if isinstance(pilot, list) and pilot and one_prompt:
            out["equivalence"] = {"available": False, "reason": ONE_PROMPT_REASON}
        elif isinstance(pilot, list) and pilot:
            margin = tost_margin(endpoint.sesoi, pilot)
            out["equivalence"] = tost_paired(diffs, margin, prompt_ids=prompts)
        else:
            out["equivalence"] = {"available": False, "reason": "pilot differences unavailable"}
    elif endpoint.equivalence != "unavailable":
        out["equivalence"] = {
            "available": False,
            "reason": "frozen SESOI and independent pilot differences are required",
        }
    return out


def _score_contrast(
    data: AnalysisData, endpoint: EndpointPlan, contrast: Contrast, plan: StatisticalPlan
) -> dict[str, Any]:
    if _symmetric(plan):
        return _symmetric_score_contrast(data, endpoint, contrast, plan)
    # The built-in rule of a study without a design or a conditioning block, as it
    # always was: complete pairs, sign flips by prompt, McNemar for a binary outcome.
    left, right, prompts = _paired(data, endpoint, contrast, bounded=plan.design is not None)
    if left.size < 2:
        return {"available": False, "reason": "fewer than two complete paired scores"}
    # The permutation test and the equivalence test take the prompt as the unit
    # that varies. Pairs that all lie on one prompt give them nothing to estimate
    # a spread from, so the comparison is unavailable, as it is without pairs.
    one_prompt = np.unique(prompts).size < 2
    if one_prompt and endpoint.test != "paired_binomial":
        return {"available": False, "reason": ONE_PROMPT_REASON}
    if endpoint.test == "paired_binomial":
        result = mcnemar_test(left.astype(bool), right.astype(bool))
        effect = float(left.mean() - right.mean())
    else:
        result = paired_permutation_test(
            left,
            right,
            prompts,
            n_permutations=plan.permutations,
            seed=plan.random_seed,
            # The legacy plan states 90% and always computed 95%; that mismatch is
            # frozen with its tables. A designed plan computes the level it registers.
            ci=LEGACY_CI if plan.design is None else plan.ci_level,
        )
        effect = float(result["mean_diff"])
    out: dict[str, Any] = {
        "available": True,
        "effect": effect,
        "mean_a": float(left.mean()),
        "mean_b": float(right.mean()),
        **result,
    }
    if plan.design is not None:
        # The margin was fixed at registration, so no pilot file is consulted and
        # the test runs at the plan's own level.
        margin = _registered_margin(plan, endpoint)
        if margin is not None:
            out["equivalence"] = (
                {"available": False, "reason": ONE_PROMPT_REASON}
                if one_prompt
                else tost_paired(left - right, margin, alpha=plan.alpha, prompt_ids=prompts)
            )
        return out
    return _pilot_equivalence(data, endpoint, out, left - right, prompts, one_prompt=one_prompt)


def _replicate_check(
    data: AnalysisData,
    endpoint: EndpointPlan,
    plan: StatisticalPlan,
    hypothesis: HypothesisPlan,
    comparisons: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """The negative control of one hypothesis: one check that its replicate arms agree.

    Arms of one source that ran the same pipeline (two seeds of a control, two
    quantum arms) must not differ by more than chance. For a paired outcome
    the statistic is the largest gap between two such arms, and its null
    distribution comes from relabelling the arms within a source within a
    prompt (``stats.replicate_gap_test``). A test on pooled tokens has no
    such statistic: its check is the smallest p-value of its pairs times the
    number of pairs. Either way a hypothesis has one check and one p-value.

    The gap of every pair is listed with the interval of its comparison row,
    without a p-value, so a reader sees which arm it was.
    """
    indices = list(hypothesis.negative_controls)
    if not indices:
        return {"available": False, "reason": "the comparison has no replicate arms"}
    source = plan.contrasts[hypothesis.contrast]
    pairs = [plan.contrasts[index] for index in indices]
    listed = [
        {
            "contrast": index,
            "source": "quantum" if pair.a[0] in source.a else "control",
            "arm_a": pair.a[0],
            "arm_b": pair.b[0],
            "gap": comparisons[index].get("effect")
            if comparisons[index].get("available")
            else None,
            "ci_lower": comparisons[index].get("ci_lower"),
            "ci_upper": comparisons[index].get("ci_upper"),
        }
        for index, pair in zip(indices, pairs, strict=True)
    ]
    if hypothesis.test != PAIRED_TEST:
        rows = [comparisons[index] for index in indices]
        p_values = [
            float(row["p_value"])
            for row in rows
            if row.get("available") and row.get("p_value") is not None
        ]
        if len(p_values) != len(rows):
            return {
                "available": False,
                "reason": "a pair of replicate arms could not be compared",
                "pairs": listed,
            }
        permutations = [row["n_permutations"] for row in rows if "n_permutations" in row]
        return {
            "available": True,
            "kind": "smallest_pair_p",
            "statistic": max(float(row["effect"]) for row in rows),
            "p_value": min(1.0, len(rows) * min(p_values)),
            "n_pairs": len(rows),
            **({"n_permutations": min(permutations)} if permutations else {}),
            "pairs": listed,
        }
    groups = replicate_groups([(pair.a[0], pair.b[0]) for pair in pairs])
    arms = [arm for group in groups for arm in group]
    matrix, prompts = _set_matrix(data, endpoint, arms, bounded=True)
    columns = [[arms.index(arm) for arm in group] for group in groups]
    try:
        result = replicate_gap_test(
            matrix, prompts, columns, n_permutations=plan.permutations, seed=plan.random_seed
        )
    except ValueError as error:
        return {"available": False, "reason": str(error), "pairs": listed}
    return {
        "available": True,
        "kind": "largest_gap",
        "statistic": result["statistic"],
        "p_value": result["p_value"],
        "n_pairs": len(pairs),
        "n_prompts": result["n_prompts"],
        "n_permutations": result["n_permutations"],
        "arrangements_per_prompt": result["arrangements_per_prompt"],
        "pairs": listed,
    }


def _per_arm_block(
    data: AnalysisData, endpoint: EndpointPlan, plan: StatisticalPlan
) -> dict[str, Any] | None:
    """An outcome that is one value per arm: what the run's group phase stored for it.

    Descriptive. There is one value for an arm, so there is no test between
    arms; the interval, where the eval has one, is a bootstrap over prompts.
    ``None`` when no arm of the plan has the value, which leaves the table as
    it is without a group phase.
    """
    arms = sorted({arm for contrast in plan.contrasts for arm in (*contrast.a, *contrast.b)})
    block: dict[str, Any] = {}
    interval: Any = None
    for arm in arms:
        summary = data.arm_values.get(endpoint.card_id, {}).get(arm, {})
        value = summary.get("values", {}).get(endpoint.endpoint)
        if not isinstance(value, int | float) or isinstance(value, bool):
            continue
        bounds = (summary.get("intervals") or {}).get(endpoint.endpoint)
        interval = interval or summary.get("interval")
        block[arm] = {
            "value": float(value),
            "ci_lower": float(bounds[0]) if bounds else None,
            "ci_upper": float(bounds[1]) if bounds else None,
            "n_prompts": summary.get("n_prompts"),
            "n_replies": summary.get("n_replies"),
        }
    if not block:
        return None
    return {"available": True, "kind": "per_arm", "arms": block, "interval": interval}


def _split_block(
    data: AnalysisData, endpoint: EndpointPlan, plan: StatisticalPlan
) -> dict[str, list[dict[str, Any]]]:
    """The comparison of the eval's rate for each label, over the replies that carry it."""
    label_field, outcome = SPLIT_BY[(endpoint.card_id, endpoint.endpoint)]
    rows_by_arm = data.scores.get(endpoint.card_id, {})
    labels = sorted(
        {
            str(row[label_field])
            for rows in rows_by_arm.values()
            for row in rows
            if row.get(label_field)
        }
    )
    part = endpoint.model_copy(update={"endpoint": outcome})
    block: dict[str, list[dict[str, Any]]] = {}
    for label in labels:
        view = replace(
            data,
            scores={
                endpoint.card_id: {
                    arm: [row for row in rows if str(row.get(label_field)) == label]
                    for arm, rows in rows_by_arm.items()
                }
            },
        )
        block[label] = [
            {
                "id": f"{contrast.kind}:{index}",
                "kind": contrast.kind,
                "arms_a": list(contrast.a),
                "arms_b": list(contrast.b),
                **_score_contrast(view, part, contrast, plan),
            }
            for index, contrast in enumerate(plan.contrasts)
        ]
    return block


def _subscale_block(
    data: AnalysisData, endpoint: EndpointPlan, plan: StatisticalPlan
) -> dict[str, list[dict[str, Any]]]:
    """The outcome's own comparison for each of its named values, in the plan's contrast order."""
    key = (endpoint.card_id, endpoint.endpoint)
    names = list(SUBSCALES[key])
    prefix = _SUBSCALE_PREFIX.get(key)
    if prefix is not None:
        seen = {
            name
            for rows in data.scores.get(endpoint.card_id, {}).values()
            for row in rows
            for name in row
            if name.startswith(prefix) and name not in _NOT_A_SUBSCALE
        }
        names = sorted(seen)
    block: dict[str, list[dict[str, Any]]] = {}
    for name in names:
        part = endpoint.model_copy(update={"endpoint": name})
        block[name] = [
            {
                "id": f"{contrast.kind}:{index}",
                "kind": contrast.kind,
                "arms_a": list(contrast.a),
                "arms_b": list(contrast.b),
                **_score_contrast(data, part, contrast, plan),
            }
            for index, contrast in enumerate(plan.contrasts)
        ]
    return block


def _questionnaire_table(rows: list[dict[str, Any]]) -> dict[str, Any]:
    belief: dict[str, float] = {}
    posts: list[tuple[str, dict[str, Any]]] = []
    for row in rows:
        raw_answers = row.get("answers")
        answers: dict[str, Any] = raw_answers if isinstance(raw_answers, dict) else {}
        key = f"{row.get('observer_id')}|{row.get('session_id')}"
        if row.get("phase") == "pre" and isinstance(answers.get("influence_belief"), int | float):
            belief[key] = float(answers["influence_belief"])
        elif row.get("phase") == "post":
            posts.append((key, answers))
    groups: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for key, answers in posts:
        if key not in belief:
            continue
        bucket = str(int(belief[key])) if belief[key].is_integer() else str(belief[key])
        for item, value in answers.items():
            if isinstance(value, int | float) and not isinstance(value, bool):
                groups[bucket][item].append(float(value))
    return {
        bucket: {
            item: {
                "n": len(values),
                "mean": float(np.mean(values)),
                "sd": float(np.std(values, ddof=1)) if len(values) > 1 else None,
            }
            for item, values in sorted(items.items())
        }
        for bucket, items in sorted(groups.items())
    }


def _card_snapshots(plan: StatisticalPlan) -> dict[str, dict[str, Any]]:
    """The frozen card snapshots archived in the plan, keyed by card id."""
    try:
        snapshots = json.loads(plan.cards_json)
    except (TypeError, ValueError):
        return {}
    if not isinstance(snapshots, list):
        return {}
    return {str(card.get("id")): card for card in snapshots if isinstance(card, dict)}


def _derived_source(snapshot: dict[str, Any] | None) -> str | None:
    """``dataset.source == "derived:<card_id>"`` → ``<card_id>``; ``None`` otherwise."""
    dataset = snapshot.get("dataset") if snapshot else None
    source = str(dataset.get("source", "")) if isinstance(dataset, dict) else ""
    if not source.startswith("derived:"):
        return None
    card_id = source[len("derived:") :]
    return card_id if card_id and card_id.replace("_", "").isalnum() else None


#: What every interval of a plan without a design was computed at. That plan
#: states 90%; the mismatch is frozen with its tables.
LEGACY_CI = 0.95


def _interval_level(plan: StatisticalPlan) -> float | None:
    """The level of every interval of a designed analysis; ``None`` without a design.

    A designed study computes all its intervals at the level it registered.
    ``None`` leaves the primitives at the 95% they always computed, so the
    archived tables keep their bytes.
    """
    return None if plan.design is None else plan.ci_level


def _told_actual_block(
    data: AnalysisData, endpoint: EndpointPlan, plan: StatisticalPlan
) -> dict[str, Any]:
    """Told priming, actual effect and interaction per source contrast (ANALYSIS_PLAN)."""
    rows = data.scores.get(endpoint.card_id, {})
    level = _interval_level(plan)
    return {
        f"source:{index}": decompose(
            rows,
            _field(endpoint.card_id, endpoint.endpoint),
            contrast.a,
            contrast.b,
            n_permutations=plan.permutations,
            seed=plan.random_seed,
            ci=LEGACY_CI if level is None else level,
            label_permutation=_symmetric(plan),
        )
        for index, contrast in enumerate(plan.contrasts)
        if contrast.kind == "source"
    }


def _source_guessing_block(
    data: AnalysisData,
    endpoint: EndpointPlan,
    plan: StatisticalPlan,
    snapshots: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Accuracy vs chance, the outside observer and privileged access for a guessing card."""
    rows = data.scores.get(endpoint.card_id, {})
    quantum = sorted({arm for c in plan.contrasts if c.kind == "source" for arm in c.a})
    level = _interval_level(plan)
    chance = chance_test(
        rows,
        quantum_arms=quantum,
        n_permutations=plan.permutations,
        seed=plan.random_seed,
        ci=level,
    )
    source_card = _derived_source(snapshots.get(endpoint.card_id))
    correct: dict[str, int] = {}
    observer: dict[str, Any]
    if source_card is None:
        observer = {"available": False, "reason": "card is not derived from a generating card"}
    else:
        observer, correct = outside_observer(
            records_by_completion(data.tier0.get(source_card, {})),
            labels_by_completion(guess_rows(rows)),
            n_permutations=min(plan.permutations, MAX_OBSERVER_PERMUTATIONS),
            seed=plan.random_seed,
            ci=level,
        )
        observer["source_card"] = source_card
    privileged = (
        privileged_access(
            rows, correct, n_resamples=plan.bootstrap_replicates, seed=plan.random_seed, ci=level
        )
        if correct
        else {"available": False, "reason": "outside observer unavailable"}
    )
    return {"chance_test": chance, "outside_observer": observer, "privileged_access": privileged}


def _raw_reference_table(data: AnalysisData) -> Table | None:
    """Spec 9.5: whether the raw arms' tokens carry the registered fingerprint and window.

    Present only for a run with tokens under the frozen or sliding reference.
    It reports; nothing is left out because of it.
    """
    pooled = _pooled(data)
    block = data.conditioning or {}
    fingerprints = block.get("fingerprints")
    window = block.get("window_draws")
    return raw_reference_table(
        pooled,
        fingerprints=fingerprints if isinstance(fingerprints, dict) else None,
        window_draws=window if isinstance(window, int) and not isinstance(window, bool) else None,
    )


def _topk_coverage_table(data: AnalysisData) -> Table | None:
    """Per-arm share of sampled tokens inside the run's returned top-k (no fixed 20)."""
    if data.top_logprobs is None or not data.tier0:
        return None
    pooled = _pooled(data)
    depth = data.top_logprobs
    return {
        "schema_version": 1,
        "endpoint": "tier0_topk_coverage",
        "precision": 6,
        "available": any(len(records) for records in pooled.values()),
        "top_logprobs": depth,
        "tier0_source": data.tier0_source,
        "label": (
            f"share of sampled tokens inside the returned top-{depth} (rank_raw < {depth}); "
            "below 1 means QR_EVALS_TOP_LOGPROBS should be raised, not that tokens are dropped"
        ),
        "arms": {
            arm: {"n_tokens": len(records), "coverage": topk_coverage(records, depth)}
            for arm, records in sorted(pooled.items())
        },
    }


#: The primitives' raw-p flag at a fixed 0.05. A designed study tests at the level
#: it registered and after correction, so its tables do not carry this second signal.
RAW_SIGNIFICANCE_FLAG = "significant_at_05"


def _without_raw_flag(value: Any) -> Any:
    """``value`` with every ``significant_at_05`` key removed, at any depth."""
    if isinstance(value, dict):
        return {
            key: _without_raw_flag(item)
            for key, item in value.items()
            if key != RAW_SIGNIFICANCE_FLAG
        }
    if isinstance(value, list | tuple):
        return [_without_raw_flag(item) for item in value]
    return value


def _generations_present(data: AnalysisData) -> dict[str, dict[str, int]]:
    """Per eval and arm, the generations of the run that left token records.

    This is what a token-stream test can draw on. ``analysis.decisions`` takes
    the numerator of its completeness from it, on the evals the plan counted.
    The count is taken before the told cells are thinned
    (``INDEPENDENT_STREAM_CARDS``): thinning is part of the test, not missing data.
    """
    return {
        card: {arm: table.sample_count() for arm, table in arms.items()}
        for card, arms in data.tier0.items()
    }


def _generations_bracketed(data: AnalysisData) -> dict[str, dict[str, int]]:
    """Per eval and arm, the generations with a token record the KS test can read.

    The KS test is run on PIT residuals, and a residual needs the token's CDF
    bracket (``tier0.endpoints.pit_residuals`` skips a record without one). A
    generation whose engine token log could not be read keeps records without
    brackets: it left token records and gives the KS test nothing. So the
    completeness of a KS hypothesis is counted here, on the generations the
    test can use, and not on :func:`_generations_present`.
    """
    return {
        card: {
            arm: table.sample_count(table.present("cdf_lo") & table.present("cdf_hi"))
            for arm, table in arms.items()
        }
        for card, arms in data.tier0.items()
    }


def execute(data: AnalysisData, plan: StatisticalPlan) -> dict[str, Table]:
    """Execute every frozen endpoint; missing input is an explicit unavailable table."""
    tables: dict[str, Table] = {}
    snapshots = _card_snapshots(plan)
    designed = plan.design is not None
    # Computed once, when the plan has an outcome that reads them (millions of token records).
    features: list[dict[str, Any]] | None = None
    pit_checks: Table | None = None
    for endpoint in plan.endpoints:
        name = f"{endpoint.card_id}--{endpoint.endpoint}"
        comparisons: list[dict[str, Any]] = []
        if endpoint.card_id == LOGPROB_CARD and features is None:
            features = prompt_feature_rows(_tier0_for(data, LOGPROB_CARD))
        for index, contrast in enumerate(plan.contrasts):
            if endpoint.card_id.startswith("tier0_"):
                result = _tier0_contrast(data, endpoint, contrast, plan, features)
            else:
                result = _score_contrast(data, endpoint, contrast, plan)
            comparisons.append(
                {
                    "id": f"{contrast.kind}:{index}",
                    "kind": contrast.kind,
                    # A designed study may compare several (model, sampling) cells,
                    # so each of its rows says which cell it belongs to.
                    **(
                        {"model": contrast.model, "sampling": contrast.sampling} if designed else {}
                    ),
                    "arms_a": list(contrast.a),
                    "arms_b": list(contrast.b),
                    "epsilon": contrast.epsilon,
                    **result,
                }
            )
        checks = (
            {
                str(hypothesis.contrast): _replicate_check(
                    data, endpoint, plan, hypothesis, comparisons
                )
                for hypothesis in plan.design.hypotheses
                if (hypothesis.card_id, hypothesis.endpoint)
                == (endpoint.card_id, endpoint.endpoint)
            }
            if plan.design is not None
            else {}
        )
        special: dict[str, Any] | None
        if endpoint.card_id == "stream_deviation_windows":
            special = stream_deviation_table(
                # Every arm's tokens in one table, with the four fields the bins read.
                TokenTable.concat(
                    list(_tier0_for(data, endpoint.card_id).values()), SECOND_BIN_COLUMNS
                ),
                n_permutations=plan.permutations,
                seed=plan.random_seed,
                tier0_source=data.tier0_source,  # type: ignore[arg-type]
                envelope_level=_interval_level(plan),
                # The tokens outside every session are not a session. A study
                # without a design block keeps the entry it always had.
                sessions_only=designed,
            )
        elif designed and endpoint.endpoint in PIT_ARM_CHECKS:
            # One check per arm, on that arm's own stream. A study without a design block
            # keeps the tables it always had (invariant 9), so this is for designed studies.
            if pit_checks is None:
                pit_checks = t0a_table(
                    _tier0_for(data, endpoint.card_id),
                    seed=plan.random_seed,
                    tier0_source=data.tier0_source,  # type: ignore[arg-type]
                )
            by_arm = {
                arm: checks[endpoint.endpoint]
                for arm, checks in pit_checks.get("arms", {}).items()
                if checks.get("n_bracketed")
            }
            special = (
                {"available": True, "arms": by_arm}
                if by_arm
                else {"available": False, "reason": "no engine-log PIT residuals"}
            )
        elif endpoint.test in {"ks_uniform", "anderson_darling_uniform"}:
            streams = _tier0_for(data, endpoint.card_id)
            residuals = _residuals(streams, list(streams), plan.random_seed)
            if residuals.size:
                special = {
                    "available": True,
                    **(
                        ks_uniform(residuals)
                        if endpoint.test == "ks_uniform"
                        else anderson_darling_uniform(residuals)
                    ),
                }
            else:
                special = {"available": False, "reason": "no engine-log PIT residuals"}
        else:
            special = _per_arm_block(data, endpoint, plan)
        extras: dict[str, Any] = {}
        if endpoint.told_effect_first and not endpoint.card_id.startswith("tier0_"):
            block = _told_actual_block(data, endpoint, plan)
            extras["told_actual"] = block
            effect = JUDGED_ENDPOINTS.get((endpoint.card_id, endpoint.endpoint), ("", None))[1]
            if effect is not None and block:
                first = next(iter(block.values()))
                extras["headline_effect"] = {
                    "effect_name": effect,
                    "field": _field(endpoint.card_id, endpoint.endpoint),
                    **first.get(effect, {"available": False}),
                }
        key = (endpoint.card_id, endpoint.endpoint)
        if key in SUBSCALES:
            extras["subscales"] = _subscale_block(data, endpoint, plan)
        if key in SPLIT_BY:
            extras["subscales"] = _split_block(data, endpoint, plan)
        if (
            endpoint.card_id.startswith(SOURCE_GUESSING_PREFIX)
            and endpoint.endpoint == "guess_accuracy"
        ):
            extras.update(_source_guessing_block(data, endpoint, plan, snapshots))
        available = (
            any(item.get("available") for item in comparisons)
            or bool(special and special.get("available"))
            or bool(extras.get("chance_test", {}).get("available"))
            or any(
                item.get("available")
                for rows in extras.get("subscales", {}).values()
                for item in rows
            )
        )
        tables[name] = {
            "schema_version": 1,
            "card_id": endpoint.card_id,
            "endpoint": endpoint.endpoint,
            "tier": endpoint.tier,
            "role": endpoint.role,
            "test": endpoint.test,
            "correction": endpoint.correction,
            "family": endpoint.family,
            "precision": 6,
            "available": available,
            **({} if available else {"reason": "required archived endpoint rows are unavailable"}),
            "comparisons": comparisons,
            "controls": [item for item in comparisons if item["kind"] == "seed_vs_seed"],
            "epsilon_curve": [item for item in comparisons if item["kind"] == "epsilon"],
            # One check for each hypothesis on this outcome, keyed by its source contrast.
            **({"replicate_checks": checks} if checks else {}),
            "special": special,
            **(
                {
                    "effect_order": [
                        "told_source_priming",
                        "actual_source_main_effect",
                        "told_by_actual_interaction",
                    ]
                }
                if endpoint.told_effect_first
                else {}
            ),
            **extras,
        }

    if plan.design is None:
        _legacy_corrections(tables, plan)
    else:
        tables = {name: _without_raw_flag(table) for name, table in tables.items()}
        decisions.apply(
            tables,
            plan,
            run_dir=data.run_dir,
            generations_present=_generations_present(data),
            generations_bracketed=_generations_bracketed(data),
        )

    # Descriptive tables carry no role/correction, so they join after the corrections.
    coverage = _topk_coverage_table(data)
    if coverage is not None:
        tables["tier0_topk_coverage"] = coverage
    raw_reference = _raw_reference_table(data)
    if raw_reference is not None:
        tables[RAW_REFERENCE_TABLE] = raw_reference
    # Only a run whose token logs carry choice_entropy has one (contract-notes decision 2).
    choice = choice_entropy_table(data.tier0)
    if choice is not None:
        tables[CHOICE_ENTROPY_TABLE] = choice
    # Only a run started under the interleaved schedule has one.
    times = schedule_report.build(data.run_dir, plan.plan_hash)
    if times is not None:
        tables[schedule_report.SCHEDULE_TABLE] = times
    # Freezes (spec 7.5, R51): described per arm, and the headline results
    # repeated with the frozen samples set aside. The tables above keep them.
    freezes = freeze_report.build(data.run_dir)
    if freezes is not None:
        tables[freeze_report.FREEZE_TABLE] = freezes
        tables[freeze_report.FREEZE_SENSITIVITY_TABLE] = _without(
            data,
            plan,
            freeze_report.frozen_refs(data.run_dir),
            freeze_report.FREEZE_SENSITIVITY_TABLE,
        )
    # The fallback rule (audit D-06): what it did per arm and by reply length,
    # and the headline results again without every reply that holds a fallback
    # token. Only a study whose pre-registration states the rule has them, so
    # the tables of a study without a design and a conditioning block are unchanged.
    if plan.design is not None or data.conditioning is not None:
        tables[fallback_report.FALLBACK_TABLE] = fallback_report.build(data.run_dir)
        tables[fallback_report.FALLBACK_SENSITIVITY_TABLE] = _without(
            data,
            plan,
            fallback_report.kept_refs(data.run_dir),
            fallback_report.FALLBACK_SENSITIVITY_TABLE,
        )

    if data.questionnaires:
        tables["questionnaire_descriptives_by_belief"] = {
            "schema_version": 1,
            "endpoint": "questionnaire_descriptives_by_belief",
            "precision": 3,
            "available": True,
            "groups": _questionnaire_table(data.questionnaires),
        }
    return tables


def _set_aside(data: AnalysisData, refs: AbstractSet[str]) -> AnalysisData:
    """``data`` without the samples in ``refs``; a table that holds none of them is shared."""
    return replace(
        data,
        scores={
            card: {
                arm: [row for row in rows if row.get("sample_ref") not in refs]
                for arm, rows in arms.items()
            }
            for card, arms in data.scores.items()
        },
        tier0={
            card: {arm: table.without(refs) for arm, table in arms.items()}
            for card, arms in data.tier0.items()
        },
    )


#: Why an outcome over several replies has no row in a table that sets replies aside.
GROUP_VALUE_REASON = (
    "the outcome is one value computed over several replies of a prompt when the run was "
    "made; it cannot be computed again without the replies that are set aside among them"
)


def _without(data: AnalysisData, plan: StatisticalPlan, refs: set[str], name: str) -> Table:
    """The primary endpoints' contrasts again, without the samples in ``refs``.

    A sensitivity result, named ``name``: without the samples that were
    frozen (R51), or without the replies that hold a fallback token (audit
    D-06). It sets the samples aside here only and excludes nothing from the
    main analysis. Its p-values are each contrast's own, before any
    correction, and no verdict is read from them.

    An outcome that the group phase computed over several replies
    (``AnalysisData.group_fields``) is left out (audit R-14). Its value sits on
    the row of the group's first reply and was computed with every reply of
    the group, set aside or not: dropping rows by reference would keep a value
    that includes a reply that is set aside, and would drop a whole group
    whose first reply happened to be one. The analysis never scores again, so
    such an outcome is listed as unavailable with the reason, and
    ``group_outcomes_left_out`` names it.
    """
    table: Table = {
        "schema_version": 1,
        "endpoint": name,
        "precision": 6,
        "available": True,
        "n_set_aside": len(refs),
        "corrected": False,
        "group_outcomes_left_out": [],
        "endpoints": [],
    }
    if not refs:
        return table
    kept = _set_aside(data, refs)
    rows: list[dict[str, Any]] = []
    for endpoint in plan.endpoints:
        if endpoint.role != "primary":
            continue
        outcome = f"{endpoint.card_id}--{endpoint.endpoint}"
        over_replies = _field(endpoint.card_id, endpoint.endpoint) in data.group_fields.get(
            endpoint.card_id, frozenset()
        )
        if over_replies:
            table["group_outcomes_left_out"].append(outcome)
        comparisons: list[dict[str, Any]] = []
        for index, contrast in enumerate(plan.contrasts):
            if over_replies:
                result = {"available": False, "reason": GROUP_VALUE_REASON}
            elif endpoint.card_id.startswith("tier0_"):
                result = _tier0_contrast(kept, endpoint, contrast, plan)
            else:
                result = _score_contrast(kept, endpoint, contrast, plan)
            comparisons.append(
                {
                    "id": f"{contrast.kind}:{index}",
                    "kind": contrast.kind,
                    "arms_a": list(contrast.a),
                    "arms_b": list(contrast.b),
                    "epsilon": contrast.epsilon,
                    **result,
                }
            )
        rows.append(
            {
                "name": outcome,
                "card_id": endpoint.card_id,
                "endpoint": endpoint.endpoint,
                "comparisons": comparisons,
            }
        )
    table["endpoints"] = _without_raw_flag(rows) if plan.design is not None else rows
    return table


def _legacy_corrections(tables: dict[str, Table], plan: StatisticalPlan) -> None:
    """Holm, the three-seed claim rule and BH of a plan without a design block.

    These are the corrections every study registered before the design block
    was analysed with; their tables are pinned byte for byte, so the body is
    kept as it was. A designed study is resolved by ``analysis.decisions``.
    """
    # Corrections are applied after all raw p-values exist. Unavailable primaries retain p=1 slots.
    for kind, family_name in (
        ("source", "source_primaries"),
        ("supervised", "supervised_primaries"),
    ):
        slots: list[tuple[dict[str, Any], float]] = []
        for table in tables.values():
            if table["role"] != "primary":
                continue
            matches = [item for item in table["comparisons"] if item["kind"] == kind]
            if matches:
                item = matches[0]
                slots.append(
                    (item, float(item.get("p_value", 1.0)) if item.get("available") else 1.0)
                )
            else:
                table.setdefault("correction_slots", {})[family_name] = {
                    "available": False,
                    "p_for_correction": 1.0,
                }
        if slots:
            for (item, _), adjusted in zip(
                slots, holm_bonferroni([p for _, p in slots]), strict=True
            ):
                item["p_adjusted"] = float(adjusted)
                item["significant"] = bool(item.get("available") and adjusted < plan.alpha)

    # The preregistered claim rule also requires a treatment magnitude larger than
    # every seed-pair control. Missing controls always preclude a claim.
    for table in tables.values():
        if table.get("role") != "primary":
            continue
        treatment = next((item for item in table["comparisons"] if item["kind"] == "source"), None)
        controls = table["controls"]
        if treatment is not None:
            controls_complete = len(controls) == 3 and all(
                item.get("available") and item.get("effect") is not None for item in controls
            )
            exceeds = bool(
                controls_complete
                and treatment.get("effect") is not None
                and abs(float(treatment["effect"]))
                > max(abs(float(item["effect"])) for item in controls)
            )
            treatment["exceeds_all_seed_controls"] = exceeds
            treatment["claim_supported"] = bool(treatment.get("significant") and exceeds)

    by_tier: dict[int, list[tuple[dict[str, Any], float]]] = defaultdict(list)
    for table in tables.values():
        if table["correction"] != "bh":
            continue
        source = next((item for item in table["comparisons"] if item["kind"] == "source"), None)
        if source is not None:
            by_tier[int(table["tier"])].append((source, float(source.get("p_value", 1.0))))
    for members in by_tier.values():
        for (item, _), adjusted in zip(members, bh_fdr([p for _, p in members]), strict=True):
            item["p_adjusted"] = float(adjusted)


__all__ = [
    "JUDGED_ENDPOINTS",
    "AnalysisData",
    "exclude_tainted",
    "excluded_refs",
    "execute",
    "load_data",
    "paired_values",
    "tainted_refs",
]
