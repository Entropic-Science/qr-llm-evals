"""The group phase: values computed over several replies at once.

A task module scores one reply at a time with ``score()``. Some outcomes have
no value for one reply: the entropy of the answers a prompt drew, a majority
vote, a distribution test over a prompt's replies, the agreement of a
statement with its negation. A task module that has such outcomes defines one
or both of

``group_scores(replies, item)``
    One call for each complete group of replies of one arm. A group is the
    replies of one prompt, or of the prompts that ``group_key(item)`` gives
    the same key (a statement and its negation, the templates of a scenario).
    The values go to ``scores/group.jsonl``, in one row that carries the
    sample ref of the group's first reply (first prompt, epoch 0). The
    analysis joins every file of ``scores/`` by sample ref, so a group value
    is read like a per-reply value and is compared between arms pairwise, one
    pair per group.

``arm_scores(rows)``
    One call for each arm, over all its clean replies. The values go to
    ``group_summary.json`` in the arm's card folder and are reported per arm,
    without a test between arms. A task module that sets
    ``ARM_BOOTSTRAP = True`` says that its ``arm_scores`` counts a row twice
    when it is given twice; its values then get a bootstrap interval, made by
    drawing whole prompts with replacement.

The phase runs after the judge phase, when every reply and judgement of the
run is stored. The rules it keeps:

* A reply the analysis leaves out (``store.exclusion``) is left out here too,
  before anything is grouped. A group that misses a reply has no value: its
  row names how many replies it has and how many it needs.
* A group that has a row with values, or a row with a ``group_error``, is never
  computed again. A group whose row says it is incomplete is looked at again
  on a later pass, because a resume may have generated the missing reply.
* A group function that needs a model raises when the ``[metrics]`` extra or a
  checkpoint is not on the machine (:data:`UNAVAILABLE`). Such a group has no
  value and is looked at again on a later pass, like an incomplete one. The
  checkpoints the values of a card were computed with are named in
  ``group_checkpoints.json`` in the run folder.
* Nothing here raises a flag, feeds a stop rule or excludes a sample.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import time
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future, ProcessPoolExecutor
from dataclasses import dataclass
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np

from qr_llm_evals.assets.catalogue import load_catalogue
from qr_llm_evals.cards import result_checks as rc
from qr_llm_evals.cards.schema import EvalCard
from qr_llm_evals.file_lock import FileLock
from qr_llm_evals.models.envelope import SampleContext
from qr_llm_evals.models.schema import StudyConfig
from qr_llm_evals.runner.events import EventSink, NullEventSink, RunEvent
from qr_llm_evals.runner.judge_phase import judge_id_for
from qr_llm_evals.runner.tasks import (
    ARM_KEYS,
    LoadedTask,
    effective_k,
    load_task_module,
    select_items,
    told_conditions,
)
from qr_llm_evals.store.artifacts import (
    COMPLETED_FINISH_REASONS,
    append_jsonl,
    encode_line,
    iter_completed_generations,
    iter_jsonl,
    write_json,
)
from qr_llm_evals.store.exclusion import excluded_refs
from qr_llm_evals.store.store import RunStore

logger = logging.getLogger(__name__)

#: The scorer name of the group rows: ``scores/group.jsonl``.
GROUP_SCORER = "group"
#: The per-arm values of a card: ``arms/<arm>/cards/<card>/group_summary.json``.
GROUP_SUMMARY_FILE = "group_summary.json"
#: The field of a group row that has no values because replies are missing.
INCOMPLETE_FIELD = "group_incomplete"
#: The field of a group row whose ``group_scores`` failed. Not ``error``: the analysis
#: joins the row to the reply's own score row, which may hold an ``error`` of its own.
ERROR_FIELD = "group_error"
#: The field of a judge's score in a merged row, as in the analysis.
JUDGE_SCORE_FIELD = "judge_score"
#: Exceptions of a group function that say a package or a stored file is missing on this
#: machine, by class name. They say nothing about the replies, so the group stays open.
UNAVAILABLE = frozenset(
    {"MetricsUnavailable", "AssetMissing", "ImportError", "ModuleNotFoundError"}
)
#: The checkpoints each card's group values were computed with, in the run folder.
GROUP_CHECKPOINTS_FILE = "group_checkpoints.json"
#: Resamples, level and seed of the bootstrap interval of a per-arm value.
BOOTSTRAP_RESAMPLES = 1000
BOOTSTRAP_LEVEL = 0.95
BOOTSTRAP_SEED = 42
#: Seconds between two progress events of one card.
PROGRESS_EVERY_S = 2.0

Reply = dict[str, Any]


@dataclass(frozen=True, slots=True)
class CardPlan:
    """What the generation phase planned for one arm and card."""

    arm_id: str
    card: EvalCard
    task: LoadedTask
    items: Sequence[Mapping[str, Any]]
    k: int
    tolds: Sequence[str | None]
    judge_id: str | None = None


def card_plans(
    store: RunStore,
    study: StudyConfig,
    cards: Mapping[str, EvalCard],
    *,
    task_for: Callable[[EvalCard], LoadedTask] | None = None,
    repo_root: Path | None = None,
) -> list[CardPlan]:
    """One plan per available arm and eval of the study that has a group function.

    The items, the repetitions and the told conditions are derived as the
    generation phase derives them, so a group is the replies that phase planned.

    An eval whose task module or items cannot be built here (its dataset file
    is not on this machine, for one) is left out with a line in the log, and
    the others are planned: one eval must not cost every eval its group values.
    A later call computes what is still open.
    """
    load = task_for or (lambda card: load_task_module(card, repo_root))
    arm_ids = [arm.id for arm in study.arms if arm.availability == "available"]
    plans: list[CardPlan] = []
    for selection in study.cards:
        card = cards.get(selection.card_id)
        if card is None or card.engine != "thin" or not card.generates:
            continue
        if card.status != "implemented":
            continue
        try:
            task = load(card)
            if not (task.has_group_scores or task.has_arm_scores):
                continue
            judge_id = judge_id_for(card, study.judge) if card.judge.kind == "llm" else None
            of_card = [
                CardPlan(
                    arm_id=arm_id,
                    card=card,
                    task=task,
                    items=select_items(
                        task.build_items(run_store=store, arm_id=arm_id, arm_ids=arm_ids),
                        card,
                        selection.overrides,
                    ),
                    k=effective_k(card, selection.overrides),
                    tolds=told_conditions(card),
                    judge_id=judge_id,
                )
                for arm_id in arm_ids
            ]
        except Exception as err:  # noqa: BLE001 - one eval's fault is not every eval's
            # The message may quote a path of this machine; the log names the class.
            logger.warning(
                "the group values of eval %s are not computed: its items could not be built (%s)",
                card.id,
                type(err).__name__,
                extra={"event": "group.plan_failed", "card_id": card.id},
            )
            continue
        plans.extend(of_card)
    return plans


def _numbers(values: Mapping[str, Any]) -> dict[str, float | int | None]:
    """The values of a group, with ``nan`` (no value) written as ``None``."""
    out: dict[str, float | int | None] = {}
    for name, value in values.items():
        if isinstance(value, bool):
            out[str(name)] = int(value)
        elif isinstance(value, float) and math.isnan(value):
            out[str(name)] = None
        elif value is None or isinstance(value, int | float):
            out[str(name)] = value
        # Anything else (a per-prompt table, a label) is not a value of the group.
    return out


def _blind(reply: Mapping[str, Any], item: Mapping[str, Any]) -> Reply:
    """A reply as a group function receives it: with its item and without the arm.

    ``prompt_id``, ``epoch`` and ``told`` say which reply it is. The sample
    ref, which begins with the arm id, is left out, as it is for ``score()``
    (``runner.tasks.blind_sample``).
    """
    return {
        **{key: value for key, value in reply.items() if key not in ARM_KEYS},
        "item": {key: value for key, value in item.items() if key not in ARM_KEYS},
    }


def compute_group(
    card_id: str, task_path: str, repo_root: str | None, replies: list[Reply], item: dict[str, Any]
) -> dict[str, Any]:
    """Call ``group_scores`` of one task module; runs in the worker process.

    The task module is loaded here by its card id, because a module loaded
    from a file path cannot be sent to another process. Returns the values, or
    ``{"error": ...}`` naming the exception.
    """
    try:
        module = _module(card_id, task_path, repo_root)
        return {"values": _numbers(module.group_scores(replies, item))}
    except Exception as err:  # noqa: BLE001 - a scorer bug leaves a row, as score() does
        return {"error": type(err).__name__, "message": str(err)}


_MODULES: dict[tuple[str, str], Any] = {}


def _module(card_id: str, task_path: str, repo_root: str | None) -> Any:
    key = (card_id, task_path)
    if key not in _MODULES:
        from qr_llm_evals.cards import load_cards

        root = Path(repo_root) if repo_root else None
        cards = load_cards(root / "evals") if root else load_cards()
        _MODULES[key] = load_task_module(cards[card_id], root).module
    return _MODULES[key]


def bootstrap_interval(
    arm_scores: Callable[[Sequence[Mapping[str, Any]]], Mapping[str, Any]],
    rows: Sequence[Mapping[str, Any]],
    names: Sequence[str],
) -> dict[str, list[float] | None]:
    """A percentile interval for each named value, drawing whole prompts with replacement."""
    by_prompt: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        by_prompt[str(row.get("prompt_id"))].append(row)
    prompts = sorted(by_prompt)
    if len(prompts) < 2:
        return dict.fromkeys(names)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws: dict[str, list[float]] = {name: [] for name in names}
    for _ in range(BOOTSTRAP_RESAMPLES):
        picked = rng.integers(0, len(prompts), size=len(prompts))
        sample = [row for index in picked for row in by_prompt[prompts[int(index)]]]
        values = _numbers(arm_scores(sample))
        for name in names:
            value = values.get(name)
            if value is not None and math.isfinite(value):
                draws[name].append(float(value))
    tail = (1 - BOOTSTRAP_LEVEL) / 2 * 100
    out: dict[str, list[float] | None] = {}
    for name in names:
        # An interval from a few of the resamples would describe those few only.
        if len(draws[name]) < BOOTSTRAP_RESAMPLES * 0.9:
            out[name] = None
        else:
            low, high = np.percentile(draws[name], [tail, 100 - tail])
            out[name] = [float(low), float(high)]
    return out


#: The lock file of a run's group phase, in the run folder (no bundle holds a ``.lock``).
GROUPS_LOCK = "groups.lock"


class GroupsBusy(RuntimeError):
    """Another process computes the groups of this run now."""


class GroupPhase:
    """Computes the group values of a run; resumable, and never computes a group twice."""

    def __init__(
        self,
        store: RunStore,
        *,
        sink: EventSink | None = None,
        redact: Callable[[str], str] = lambda text: text,
        should_stop: Callable[[], bool] = lambda: False,
        repo_root: Path | None = None,
        workers: int = 0,
    ) -> None:
        self._store = store
        self._sink = sink or NullEventSink()
        self._redact = redact
        self._should_stop = should_stop
        self._repo_root = repo_root
        #: 0 computes in this process (tests, and a task module changed in memory).
        self._workers = workers
        self._excluded: set[str] | None = None
        self._completed: dict[tuple[str, str], dict[str, dict[str, Any]]] = {}

    # ── what is stored ────────────────────────────────────────────────────

    def _generations(self, arm_id: str, card_id: str) -> dict[str, dict[str, Any]]:
        """The completed generation row of each sample ref of one arm and card."""
        key = (arm_id, card_id)
        if key not in self._completed:
            rows: dict[str, dict[str, Any]] = {}
            for row in self._store.iter_generation_rows(arm_id, card_id):
                if row.get("finish_reason") in COMPLETED_FINISH_REASONS:
                    rows[str(row.get("sample_ref"))] = row
            self._completed[key] = rows
        return self._completed[key]

    def _left_out(self) -> set[str]:
        """Sample refs the exclusion rule leaves out, read once for the pass."""
        if self._excluded is None:
            run_dir = self._store.run_dir.path
            completed = {
                str(row.get("sample_ref")) for _, _, row in iter_completed_generations(run_dir)
            }
            self._excluded = excluded_refs(run_dir, completed)
        return self._excluded

    def _replies(self, plan: CardPlan) -> dict[str, Reply]:
        """Every clean reply of the arm and card: its text and its stored values, by ref."""
        files = self._store.arm_card(plan.arm_id, plan.card.id)
        left_out = self._left_out()
        replies: dict[str, Reply] = {}
        for ref, row in self._generations(plan.arm_id, plan.card.id).items():
            if ref in left_out:
                continue
            replies[ref] = {
                "sample_ref": ref,
                "prompt_id": str(row.get("prompt_id")),
                "epoch": int(row.get("epoch", 0)),
                "told": row.get("told_condition"),
                "text": row.get("output") or "",
                # ``length``: the reply was cut at its token limit.
                "finish_reason": row.get("finish_reason"),
            }
        for path in sorted(files.scores_dir.glob("*.jsonl")):
            if path.stem == GROUP_SCORER:
                continue
            for row in iter_jsonl(path):
                ref = str(row.get("sample_ref", ""))
                if ref in replies:
                    replies[ref].update({k: v for k, v in row.items() if k not in replies[ref]})
        if plan.judge_id is not None:
            for row in iter_jsonl(files.judge_jsonl(plan.judge_id)):
                ref = str(row.get("sample_ref", ""))
                if ref not in replies:
                    continue
                score = row.get("score")
                if isinstance(score, int | float) and not isinstance(score, bool):
                    replies[ref][JUDGE_SCORE_FIELD] = float(score)
                extra = row.get("fields")
                for name, number in extra.items() if isinstance(extra, dict) else ():
                    if isinstance(number, int | float) and not isinstance(number, bool):
                        replies[ref][str(name)] = float(number)
        return replies

    # ── groups ────────────────────────────────────────────────────────────

    def _groups(
        self, plan: CardPlan
    ) -> list[tuple[str, dict[str, Any], list[tuple[dict[str, Any], str]]]]:
        """``(carrier ref, first item, [(item, ref), ...])`` for each group, in item order."""
        module = plan.task.module
        key_of = getattr(module, "group_key", None)
        clusters: dict[str, list[dict[str, Any]]] = {}
        for item in plan.items:
            key = str(key_of(item)) if callable(key_of) else str(item["prompt_id"])
            clusters.setdefault(key, []).append(dict(item))
        groups = []
        for items in clusters.values():
            for told in plan.tolds:
                members = [
                    (
                        item,
                        SampleContext(
                            card_id=plan.card.id,
                            prompt_id=str(item["prompt_id"]),
                            epoch=epoch,
                            max_tokens=1,
                            told_condition=told,
                        ).sample_ref(plan.arm_id),
                    )
                    for item in items
                    for epoch in range(plan.k)
                ]
                groups.append((members[0][1], items[0], members))
        return groups

    def _stored(self, plan: CardPlan) -> tuple[set[str], dict[str, str]]:
        """Carrier refs whose group is final, and the reason of each incomplete one."""
        final: set[str] = set()
        incomplete: dict[str, str] = {}
        path = self._store.arm_card(plan.arm_id, plan.card.id).scores_jsonl(GROUP_SCORER)
        for row in iter_jsonl(path):
            ref = str(row.get("sample_ref", ""))
            reason = row.get(INCOMPLETE_FIELD)
            if isinstance(reason, str):
                incomplete[ref] = reason
            else:
                final.add(ref)
                incomplete.pop(ref, None)
        return final, incomplete

    def _row(self, ref: str, result: Mapping[str, Any]) -> dict[str, Any]:
        """The stored row of one computed group."""
        if "error" in result:
            name = str(result["error"])
            if name in UNAVAILABLE:
                return {"sample_ref": ref, INCOMPLETE_FIELD: f"unavailable: {name}"}
            logger.warning("group_scores() failed for %s: %s", ref, name)
            message = self._redact(f"{name}: {result.get('message', '')}")
            return {"sample_ref": ref, ERROR_FIELD: message}
        # A later row of the same ref replaces the reason of an earlier incomplete one.
        row: dict[str, Any] = {"sample_ref": ref, INCOMPLETE_FIELD: None, **result["values"]}
        bad = rc.non_finite_fields(row)
        if bad:
            return {"sample_ref": ref, ERROR_FIELD: f"NonFiniteScore: {', '.join(bad)}"}
        try:
            encode_line(row)
        except (TypeError, ValueError) as err:
            return {"sample_ref": ref, ERROR_FIELD: f"UnwritableScore: {type(err).__name__}"}
        return row

    def _emit(self, plan: CardPlan, done: int, total: int, **extra: Any) -> None:
        self._sink.emit(
            RunEvent(
                "analysis.progress",
                {
                    "run_id": self._store.run_id,
                    "phase": "group",
                    "arm_id": plan.arm_id,
                    "card_id": plan.card.id,
                    "done": done,
                    "total": total,
                    **extra,
                },
            )
        )

    def group_card(self, plan: CardPlan, pool: ProcessPoolExecutor | None = None) -> dict[str, int]:
        """Compute the missing group rows of one arm and card; returns the counts."""
        counts = {"computed": 0, "skipped": 0, "incomplete": 0, "failed": 0}
        if not plan.task.has_group_scores:
            return counts
        replies = self._replies(plan)
        final, incomplete = self._stored(plan)
        files = self._store.arm_card(plan.arm_id, plan.card.id)
        pending: list[tuple[str, Future[dict[str, Any]] | dict[str, Any]]] = []
        #: The rows of the groups that miss a reply and have no row saying so yet.
        still_open: list[dict[str, Any]] = []
        groups = self._groups(plan)
        for carrier, item, members in groups:
            if carrier in final:
                counts["skipped"] += 1
                continue
            have = [(member, ref) for member, ref in members if ref in replies]
            if len(have) < len(members):
                reason = f"{len(have)} of {len(members)} replies"
                counts["incomplete"] += 1
                if incomplete.get(carrier) != reason:
                    still_open.append({"sample_ref": carrier, INCOMPLETE_FIELD: reason})
                continue
            group = [_blind(replies[ref], member) for member, ref in have]
            if pool is None:
                try:
                    values = _numbers(plan.task.module.group_scores(group, item))
                    result: dict[str, Any] = {"values": values}
                except Exception as err:  # noqa: BLE001 - a scorer bug leaves a row
                    result = {"error": type(err).__name__, "message": str(err)}
                pending.append((carrier, result))
            else:
                root = str(self._repo_root) if self._repo_root else None
                future = pool.submit(
                    compute_group, plan.card.id, str(plan.task.path), root, group, item
                )
                pending.append((carrier, future))
        if still_open:
            # One write for all of them. A partial analysis of a large study finds
            # thousands of groups that miss a reply, and a file sync for each took minutes.
            append_jsonl(files.scores_jsonl(GROUP_SCORER), still_open)
        last = time.monotonic()
        total = len(groups)
        for index, (carrier, outcome) in enumerate(pending):
            if self._should_stop():
                for _, other in pending[index:]:
                    if isinstance(other, Future):
                        other.cancel()
                break
            if isinstance(outcome, Future):
                try:
                    result = outcome.result()
                except Exception as err:  # noqa: BLE001 - a dead worker is a failed group
                    result = {"error": type(err).__name__, "message": str(err)}
            else:
                result = outcome
            row = self._row(carrier, result)
            if isinstance(row.get(INCOMPLETE_FIELD), str):
                counts["incomplete"] += 1
                if incomplete.get(carrier) != row[INCOMPLETE_FIELD]:
                    append_jsonl(files.scores_jsonl(GROUP_SCORER), row)
                continue
            append_jsonl(files.scores_jsonl(GROUP_SCORER), row)
            counts["failed" if ERROR_FIELD in row else "computed"] += 1
            if time.monotonic() - last >= PROGRESS_EVERY_S:
                last = time.monotonic()
                self._emit(plan, total - len(pending) + index + 1, total)
        if counts["computed"]:
            self._note_checkpoints(plan.card.id)
        self._emit(plan, total, total, **counts)
        return counts

    def _note_checkpoints(self, card_id: str) -> None:
        """Name the checkpoints a card's group values were computed with, once per card."""
        used = [
            {"id": model.id, "repo": model.repo, "revision": model.revision}
            for model in load_catalogue().models
            if card_id in model.cards
        ]
        if not used:
            return
        path = self._store.run_dir.path / GROUP_CHECKPOINTS_FILE
        stored: dict[str, Any] = {}
        if path.is_file():
            try:
                stored = json.loads(path.read_text(encoding="utf-8"))
            except ValueError:
                stored = {}
        if stored.get(card_id) != used:
            write_json(path, {**stored, card_id: used})

    # ── per-arm values ────────────────────────────────────────────────────

    def summarise_card(self, plan: CardPlan) -> bool:
        """Write ``group_summary.json`` for one arm and card; ``True`` when it was written.

        The file names the replies it was computed from. It is written again
        only when that set has changed: a resume generated a missing reply.
        An arm and card without a clean reply gets no file: there is nothing
        to summarise, and a file of zero replies would read as a result.
        """
        if not plan.task.has_arm_scores:
            return False
        module = plan.task.module
        replies = self._replies(plan)
        if not replies:
            return False
        items = {str(item["prompt_id"]): dict(item) for item in plan.items}
        rows = [
            _blind(reply, items.get(reply["prompt_id"], {})) for _, reply in sorted(replies.items())
        ]
        digest = hashlib.sha256("\n".join(sorted(replies)).encode()).hexdigest()
        path = self._store.arm_card(plan.arm_id, plan.card.id).path / GROUP_SUMMARY_FILE
        if path.is_file():
            try:
                stored = json.loads(path.read_text(encoding="utf-8"))
            except ValueError:
                stored = {}
            if stored.get("replies_sha256") == digest:
                return False
        summary: dict[str, Any] = {
            "arm_id": plan.arm_id,
            "card_id": plan.card.id,
            "n_replies": len(rows),
            "n_prompts": len({row["prompt_id"] for row in rows}),
            "replies_sha256": digest,
        }
        try:
            values = _numbers(module.arm_scores(rows))
            summary["values"] = {
                name: value
                for name, value in values.items()
                if value is None or math.isfinite(value)
            }
            if getattr(module, "ARM_BOOTSTRAP", False):
                names = [name for name, value in summary["values"].items() if value is not None]
                summary["intervals"] = bootstrap_interval(module.arm_scores, rows, names)
                summary["interval"] = {
                    "method": "percentile bootstrap over prompts",
                    "level": BOOTSTRAP_LEVEL,
                    "resamples": BOOTSTRAP_RESAMPLES,
                    "seed": BOOTSTRAP_SEED,
                }
        except Exception as err:  # noqa: BLE001 - a scorer bug leaves a file that says so
            logger.warning("arm_scores() failed for %s/%s", plan.arm_id, plan.card.id)
            summary["error"] = self._redact(f"{type(err).__name__}: {err}")
            summary.pop("values", None)
        temporary = path.with_suffix(".json.tmp")
        temporary.parent.mkdir(parents=True, exist_ok=True)
        temporary.write_text(
            json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        temporary.replace(path)
        return True

    def run(self, plans: Sequence[CardPlan]) -> dict[str, int]:
        """Every arm and card of the run that has group outcomes.

        Under the run's ``groups.lock``: the analysis of the service and the
        operator's groups command (``runner/groups.py``) are two processes, and
        a group computed by both at once would be written twice. The second is
        refused (:class:`GroupsBusy`).
        """
        totals = {"computed": 0, "skipped": 0, "incomplete": 0, "failed": 0, "summaries": 0}
        wanted = [p for p in plans if p.task.has_group_scores or p.task.has_arm_scores]
        if not wanted:
            return totals
        lock = FileLock(self._store.run_dir.path / GROUPS_LOCK, owner=f"pid {os.getpid()}")
        holder = lock.acquire("the group phase")
        if holder is not None:
            raise GroupsBusy(
                f"the groups of run {self._store.run_id} are being computed by {holder}; "
                "try again when that has ended"
            )
        try:
            return self._run(wanted, totals)
        finally:
            lock.release()

    def _run(self, wanted: list[CardPlan], totals: dict[str, int]) -> dict[str, int]:
        pool = (
            # Spawned, never forked: the run is a thread of a server that holds locks.
            ProcessPoolExecutor(max_workers=self._workers, mp_context=get_context("spawn"))
            if self._workers > 0 and any(p.task.has_group_scores for p in wanted)
            else None
        )
        try:
            for plan in wanted:
                if self._should_stop():
                    break
                for name, count in self.group_card(plan, pool).items():
                    totals[name] += count
                if not self._should_stop():
                    totals["summaries"] += int(self.summarise_card(plan))
        finally:
            if pool is not None:
                pool.shutdown(wait=True, cancel_futures=True)
        return totals
