"""What the fallback rule did in a run (audit D-06).

A reply whose own token records show more than the rule's share of tokens
that were not drawn from its arm's entropy source is set aside and the sample
is generated again on that arm; a sample whose last allowed reply is still
over the share is excluded; a reply at or below the share is kept and
analysed (``runner/orchestrator.py``, "The fallback rule"). Which replies that
happens to depends on the entropy path and on the length of the reply, and
the path differs between a quantum arm and its controls. So a reader must be
able to see it instead of trusting that it was rare and even.

This report counts, per arm and per bin of reply length:

* ``replies``: the completed replies the arm generated, those set aside included;
* ``set_aside``: the replies that were set aside;
* ``generated_again``: the samples whose stored reply was generated in place
  of one that was set aside;
* ``excluded``: the samples left out for fallback tokens (the
  ``engine_fallback`` taint);
* ``kept_with_fallback``: the samples whose stored reply has fallback tokens
  and stays in the analysis, with the largest share among them.

It also compares two rates between each quantum arm and its control arms: the
share of replies set aside and the share of samples excluded. Each is an
estimate with its interval: the mean over prompts of the quantum arm's rate
minus its controls' rate, with the standard error clustered by prompt
(``analysis.stats.prompt_clustered_se``) and a t interval. It carries no
p-value, no verdict reads it and nothing is corrected for it: a study tests
its registered hypotheses and nothing else.

:func:`kept_refs` names the samples the sensitivity result of
``analysis.endpoints`` leaves out: the primary outcomes again without every
reply that holds a fallback token.

Only a study that goes by the rule gets either table (one with a ``design``
or a ``conditioning`` block; the caller decides), so the tables of every
other run are unchanged. The rule's threshold is not read here: the run
applied it, and this module counts what the run stored.

Imports ``store``, ``cards`` and ``analysis.stats`` only.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from scipy import stats as scipy_stats

from qr_llm_evals.analysis.stats import prompt_clustered_se
from qr_llm_evals.cards.arm_roles import QUANTUM_SOURCE, controls_of
from qr_llm_evals.store.artifacts import iter_jsonl, read_json
from qr_llm_evals.store.exclusion import COMPLETED_FINISH_REASONS, fallback_share_of
from qr_llm_evals.store.paths import SET_ASIDE_DIR

#: The table's name in an analysis.
FALLBACK_TABLE = "fallback_replies"
#: The sensitivity result's name in an analysis.
FALLBACK_SENSITIVITY_TABLE = "headline_without_fallback_replies"
#: The taint of a sample that was excluded for its fallback tokens.
FALLBACK_TAINT = "engine_fallback"
PRECISION = 6
#: The level of the interval around a difference of rates.
INTERVAL_LEVEL = 0.95

#: Reply length in completion tokens, lower and upper bound of each bin
#: (inclusive; ``None`` is open). Fixed here so that no run chooses its bins.
LENGTH_BINS: tuple[tuple[int, int | None], ...] = (
    (0, 100),
    (101, 300),
    (301, 1000),
    (1001, 3000),
    (3001, None),
)
#: The counts of one row of the table, in the order they are printed.
COUNTS = ("replies", "set_aside", "generated_again", "excluded", "kept_with_fallback")
#: The two rates that are tested, with the count each is a share of.
RATES: tuple[tuple[str, str, str], ...] = (
    ("set_aside", "replies", "reply"),
    ("excluded", "samples", "sample"),
)


def bin_label(bounds: tuple[int, int | None]) -> str:
    low, high = bounds
    return f"{low}+" if high is None else f"{low}-{high}"


def length_bin(tokens: int) -> str:
    """The label of the bin a reply of ``tokens`` completion tokens falls into."""
    for bounds in LENGTH_BINS:
        low, high = bounds
        if tokens >= low and (high is None or tokens <= high):
            return bin_label(bounds)
    return bin_label(LENGTH_BINS[0])


@dataclass(frozen=True, slots=True)
class _Reply:
    """One completed reply of the run, stored as the sample's or set aside."""

    arm_id: str
    card_id: str
    prompt_id: str
    sample_ref: str
    tokens: int
    set_aside: bool
    generated_again: bool
    share: float | None


def _tokens(row: Mapping[str, Any]) -> int:
    usage = row.get("usage")
    value = usage.get("completion_tokens") if isinstance(usage, Mapping) else None
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else 0


def _replies(run_dir: Path) -> Iterator[_Reply]:
    for arm_dir in sorted((run_dir / "arms").glob("*")):
        cards_dir = arm_dir / "cards"
        for card_dir in sorted(cards_dir.glob("*")) if cards_dir.is_dir() else []:
            for path, aside in (
                (card_dir / "generations.jsonl", False),
                (card_dir / SET_ASIDE_DIR / "generations.jsonl", True),
            ):
                for row in iter_jsonl(path):
                    ref = row.get("sample_ref")
                    if not isinstance(ref, str) or not ref:
                        continue
                    if row.get("finish_reason") not in COMPLETED_FINISH_REASONS:
                        continue
                    attempt = row.get("attempt")
                    yield _Reply(
                        arm_id=str(row.get("arm_id") or arm_dir.name),
                        card_id=str(row.get("card_id") or card_dir.name),
                        prompt_id=str(row.get("prompt_id") or ""),
                        sample_ref=ref,
                        tokens=_tokens(row),
                        set_aside=aside,
                        generated_again=(
                            not aside
                            and isinstance(attempt, int)
                            and not isinstance(attempt, bool)
                            and attempt > 1
                        ),
                        share=fallback_share_of(row),
                    )


def _fallback_tainted(run_dir: Path) -> set[str]:
    return {
        str(row["sample_ref"])
        for row in iter_jsonl(run_dir / "taints.jsonl")
        if row.get("kind") == FALLBACK_TAINT and row.get("sample_ref")
    }


def kept_refs(run_dir: Path) -> set[str]:
    """The samples whose stored reply holds a fallback token and is analysed all the same."""
    excluded = _fallback_tainted(run_dir)
    return {
        reply.sample_ref
        for reply in _replies(run_dir)
        if not reply.set_aside and reply.share is not None and reply.sample_ref not in excluded
    }


class _Cell:
    """The counts of one arm, or of one arm and length bin."""

    def __init__(self) -> None:
        self.counts = dict.fromkeys(COUNTS, 0)
        self.largest_kept_share: float | None = None

    def add(self, reply: _Reply, excluded: bool) -> None:
        self.counts["replies"] += 1
        if reply.set_aside:
            self.counts["set_aside"] += 1
            return
        if reply.generated_again:
            self.counts["generated_again"] += 1
        if excluded:
            self.counts["excluded"] += 1
        elif reply.share is not None:
            self.counts["kept_with_fallback"] += 1
            self.largest_kept_share = max(self.largest_kept_share or 0.0, reply.share)

    def row(self) -> dict[str, Any]:
        replies = self.counts["replies"]
        return {
            **self.counts,
            "samples": replies - self.counts["set_aside"],
            "share_set_aside": round(self.counts["set_aside"] / replies, PRECISION)
            if replies
            else None,
            "largest_kept_share": round(self.largest_kept_share, PRECISION)
            if self.largest_kept_share is not None
            else None,
        }


def _study(run_dir: Path) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    """The arms and the conditioning block of the frozen study the run belongs to."""
    path = run_dir.parent.parent / "study.json"
    frozen = read_json(path) if path.is_file() else {}
    config = frozen.get("config") if isinstance(frozen, dict) else None
    if not isinstance(config, dict):
        return [], None
    arms = [arm for arm in config.get("arms") or [] if isinstance(arm, dict)]
    block = config.get("conditioning")
    return arms, block if isinstance(block, dict) else None


def _rate_difference(
    quantum: Mapping[tuple[str, str], tuple[int, int]],
    controls: Mapping[tuple[str, str], tuple[int, int]],
) -> dict[str, Any]:
    """One rate on both sides and their difference; each side maps a prompt to ``(events, trials)``."""

    def side(values: Mapping[tuple[str, str], tuple[int, int]]) -> dict[str, Any]:
        events = sum(e for e, _ in values.values())
        trials = sum(n for _, n in values.values())
        return {
            "events": events,
            "n": trials,
            "rate": round(events / trials, PRECISION) if trials else None,
        }

    prompts = sorted(
        key for key in quantum.keys() & controls.keys() if quantum[key][1] and controls[key][1]
    )
    out: dict[str, Any] = {"quantum": side(quantum), "controls": side(controls)}
    if len(prompts) < 2:
        return {**out, "available": False, "reason": "fewer than two prompts with replies on both"}
    differences = [
        quantum[key][0] / quantum[key][1] - controls[key][0] / controls[key][1] for key in prompts
    ]
    clustered = prompt_clustered_se(differences, ["/".join(key) for key in prompts])
    mean, se = float(clustered["mean_diff"]), float(clustered["se"])
    half = float(scipy_stats.t.ppf(1 - (1 - INTERVAL_LEVEL) / 2, df=clustered["df"])) * se
    return {
        **out,
        "available": True,
        "n_prompts": clustered["n_prompts"],
        "mean_difference": round(mean, PRECISION),
        "ci_lower": round(mean - half, PRECISION),
        "ci_upper": round(mean + half, PRECISION),
        "ci_level": INTERVAL_LEVEL,
    }


def _rates(
    replies: Sequence[_Reply],
    excluded: set[str],
    arms: Sequence[dict[str, Any]],
    conditioning: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    # arm -> rate name -> prompt -> (events, trials)
    tallies: dict[str, dict[str, dict[tuple[str, str], list[int]]]] = defaultdict(
        lambda: {name: defaultdict(lambda: [0, 0]) for name, _, _ in RATES}
    )
    for reply in replies:
        prompt = (reply.card_id, reply.prompt_id)
        aside = tallies[reply.arm_id]["set_aside"][prompt]
        aside[1] += 1
        if reply.set_aside:
            aside[0] += 1
            continue
        left_out = tallies[reply.arm_id]["excluded"][prompt]
        left_out[1] += 1
        if reply.sample_ref in excluded:
            left_out[0] += 1

    def pooled(arm_ids: Sequence[str], rate: str) -> dict[tuple[str, str], tuple[int, int]]:
        out: dict[tuple[str, str], list[int]] = defaultdict(lambda: [0, 0])
        for arm_id in arm_ids:
            for prompt, (events, trials) in tallies.get(arm_id, {}).get(rate, {}).items():
                out[prompt][0] += events
                out[prompt][1] += trials
        return {prompt: (events, trials) for prompt, (events, trials) in out.items()}

    rows: list[dict[str, Any]] = []
    for arm in arms:
        if arm.get("source") != QUANTUM_SOURCE:
            continue
        control_ids = [str(control["id"]) for control in controls_of(arm, arms, conditioning)]
        if not control_ids:
            continue
        for rate, _, unit in RATES:
            rows.append(
                {
                    "quantum_arm": str(arm["id"]),
                    "control_arms": control_ids,
                    "rate": rate,
                    "unit": unit,
                    **_rate_difference(pooled([str(arm["id"])], rate), pooled(control_ids, rate)),
                }
            )
    return rows


def build(run_dir: Path) -> dict[str, Any]:
    """The fallback table of the run in ``run_dir``."""
    replies = list(_replies(run_dir))
    excluded = _fallback_tainted(run_dir)
    arms, conditioning = _study(run_dir)
    by_arm: dict[str, _Cell] = defaultdict(_Cell)
    by_length: dict[tuple[str, str], _Cell] = defaultdict(_Cell)
    for reply in replies:
        left_out = not reply.set_aside and reply.sample_ref in excluded
        by_arm[reply.arm_id].add(reply, left_out)
        by_length[(reply.arm_id, length_bin(reply.tokens))].add(reply, left_out)
    order = {str(arm.get("id")): index for index, arm in enumerate(arms)}
    labels = [bin_label(bounds) for bounds in LENGTH_BINS]

    def rank(arm_id: str) -> tuple[int, str]:
        return (order.get(arm_id, len(order)), arm_id)

    arm_rows = [{"arm_id": arm_id, **by_arm[arm_id].row()} for arm_id in sorted(by_arm, key=rank)]
    return {
        "schema_version": 1,
        "endpoint": FALLBACK_TABLE,
        "precision": PRECISION,
        "available": bool(replies),
        **({} if replies else {"reason": "no completed generation rows"}),
        "length_bins": labels,
        "length_unit": "completion tokens of the reply",
        "by_arm": arm_rows,
        "by_arm_and_length": [
            {"arm_id": arm_id, "length_bin": label, **by_length[(arm_id, label)].row()}
            for arm_id in sorted(by_arm, key=rank)
            for label in labels
            if (arm_id, label) in by_length
        ],
        "rates": _rates(replies, excluded, arms, conditioning),
        **{f"n_{name}": sum(row[name] for row in arm_rows) for name in COUNTS},
    }


__all__ = [
    "COUNTS",
    "FALLBACK_SENSITIVITY_TABLE",
    "FALLBACK_TABLE",
    "LENGTH_BINS",
    "bin_label",
    "build",
    "kept_refs",
    "length_bin",
]
