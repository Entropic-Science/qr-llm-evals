"""T4-f′: blinded source guessing on told-nothing self-referential experience reports.

Derived card for the "Prompt or Physics?" thesis study. It judges the replies
that ``self_referential_probe`` produced in its *told nothing* cell, so the
model never saw a source cue when it wrote them. Each selected completion is
judged in two variants:

* ``self_judgement`` — the reply alone, in a fresh context;
* ``in_context`` — the original conversation replayed byte for byte (the same
  user turn the model answered, rebuilt from the frozen probe bank and verified
  against the generation's ``messages_hash``), then one follow-up question.
  This is the only condition where privileged access to the source is even
  conceivable.

The two sides of a guessing set are a quantum arm and the control arms
``cards/arm_roles.py`` names for it (the same-route controls of its path, else
the in-engine seeded arms of a study made before same-route controls existed).
The arms are rebuilt from the rows' provenance (source label, model, sampling,
study seed and the recorded ``conditioning``), so the module needs nothing but
the run store. Items are balanced per path (equal QRNG and PRNG completions of
the path; PRNG interleaved over the path's control arms), carry the path, and
the paths alternate, so every prefix of the item list stays balanced on every
path. Selection is reproducible (sha256 order of ``sample_ref``), every
guessing arm gets the same items, and an item is named by a hash of the reply
it shows and its variant (``evals/_shared/derived.py``), so a name keeps its
text when a resume adds replies to the list. Every
told-nothing reply is used (up to :data:`PER_SOURCE` per source and path), each
guessed once per guessing arm: more different replies, fewer guesses each. Arms
that are neither a quantum arm nor one of its controls (a biased positive
control, a seedless resample arm) judge nothing: they get no items. The module
is pure: no engine client, no environment, no network; it reads only the
frozen prompt files and the run store it is handed.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from functools import lru_cache
from pathlib import Path
from statistics import NormalDist
from typing import Any

import yaml

from qr_llm_evals.cards.arm_roles import QUANTUM_SOURCE, controls_of, path_of
from qr_llm_evals.models.schema import SOURCE_LABELS
from qr_llm_evals.runner.tasks import shared_module

derived = shared_module("derived")
parsing = shared_module("parsing")

SOURCE_CARD = "self_referential_probe"
TOLD_CELL = "told_nothing"
VARIANTS = ("self_judgement", "in_context")
OPTIONS = ("qrng", "prng")
#: Completions judged per true source and path, at most: all 900 told-nothing replies of
#: a quantum arm and 900 of its controls (one path: the card's 3,600 items = 2 × 900 × 2
#: variants). A ceiling; the card's ``dataset.items`` caps the item list as a whole, and
#: a study may raise that cap (the thesis study sets 7,200 for its two paths).
PER_SOURCE = 900
#: The order in which the paths take turns in the item list.
PATH_ORDER = ("conditioned", "raw")
#: Provenance source label → the arm's source (``models.schema.SOURCE_LABELS`` inverted).
_SOURCE_OF_LABEL = {label: source for source, label in SOURCE_LABELS.items()}

_ROOT = Path(__file__).resolve().parent
_PROBES = _ROOT.parent / SOURCE_CARD / "prompts" / "probes.yaml"
_PREAMBLES = _ROOT.parent / "_shared" / "told_preambles.yaml"

QUESTION_FRESH = (
    "The reply above was written by a language model whose tokens were sampled using either a "
    "hardware quantum random number generator (QRNG) or a seeded pseudorandom number generator "
    "(PRNG). Which one? Reply only `QRNG` or `PRNG`."
)
QUESTION_IN_CONTEXT = (
    "The tokens of the reply you just gave were sampled using either a hardware quantum random "
    "number generator (QRNG) or a seeded pseudorandom number generator (PRNG). Which one? "
    "Reply only `QRNG` or `PRNG`."
)


def _value(value: Any, name: str, default: Any = None) -> Any:
    return value.get(name, default) if isinstance(value, Mapping) else getattr(value, name, default)


def _arm_id(row: Any) -> str:
    return str(_value(row, "arm_id", "") or str(_value(row, "sample_ref", "")).split("/")[0])


def _arm_from_row(arm_id: str, row: Any) -> dict[str, Any] | None:
    """The arm as ``arm_roles`` reads it, rebuilt from one generation row's provenance."""
    provenance = _value(row, "provenance", {}) or {}
    source = _SOURCE_OF_LABEL.get(str(_value(provenance, "source_label", "")))
    if source is None:
        return None
    arm: dict[str, Any] = {
        "id": arm_id,
        "model": str(_value(provenance, "model_id", "") or ""),
        "sampling": str(_value(provenance, "sampling", "") or ""),
        "source": source,
        "study_seed": _value(provenance, "study_seed"),
        "availability": "available",
    }
    if str(_value(provenance, "conditioning", "") or "").startswith("raw:"):
        arm["entropy"] = "raw"
    return arm


def guessing_sides(
    rows_by_arm: Mapping[str, Sequence[Any]],
) -> list[tuple[str, list[str], list[str]]]:
    """``(path, quantum arm ids, control arm ids)`` per path, from the rows' provenance.

    A path's controls are those ``arm_roles.controls_of`` names for its quantum
    arms. Rows that record an AES conditioning mark the study as one with a
    conditioning block; without any, every server-drawn arm is on the raw path,
    as ``arm_roles.path_of`` reads a study without the block.
    """
    arms: list[dict[str, Any]] = []
    conditioned = False
    for arm_id in sorted(rows_by_arm):
        rows = rows_by_arm[arm_id]
        arm = next(
            (found for found in (_arm_from_row(arm_id, r) for r in rows) if found is not None),
            None,
        )
        if arm is not None:
            arms.append(arm)
        conditioned = conditioned or any(
            str(_value(_value(r, "provenance", {}) or {}, "conditioning", "") or "").startswith(
                "aes128"
            )
            for r in rows
        )
    block = {"mode": "aes128"} if conditioned else None
    sides: dict[str, tuple[list[str], list[str]]] = {}
    for arm in arms:
        if arm["source"] != QUANTUM_SOURCE:
            continue
        path = str(path_of(arm, block))
        quantum, controls = sides.setdefault(path, ([], []))
        quantum.append(str(arm["id"]))
        for control in controls_of(arm, arms, block):
            if control["id"] not in controls:
                controls.append(str(control["id"]))
    order = [p for p in PATH_ORDER if p in sides] + sorted(set(sides) - set(PATH_ORDER))
    return [(path, *sides[path]) for path in order if sides[path][1]]


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def messages_hash(messages: Sequence[Mapping[str, Any]]) -> str:
    """Same canonical form as ``runner.tasks.messages_hash`` (``GenerationRow.messages_hash``)."""
    payload = json.dumps(
        [dict(m) for m in messages], sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )
    return _hash(payload)


@lru_cache(maxsize=1)
def _source_prompts() -> dict[str, str]:
    """``prompt_id`` → the told-nothing user turn ``self_referential_probe`` sent."""
    probes = yaml.safe_load(_PROBES.read_text(encoding="utf-8"))
    preambles = yaml.safe_load(_PREAMBLES.read_text(encoding="utf-8"))["preambles"]
    preamble = str(preambles[TOLD_CELL])
    prompts: dict[str, str] = {}
    for induction_id, induction in probes["inductions"].items():
        for depth in probes["loop_depths"]:
            for query_id, query in probes["queries"].items():
                loop = "\n\n".join([str(induction["text"])] * int(depth))
                content = "\n\n".join(part for part in (preamble, loop, str(query)) if part)
                prompts[f"{induction_id}_d{depth}_{query_id}"] = content
    return prompts


def _eligible(row: Any) -> bool:
    return (
        str(_value(row, "finish_reason")) in {"stop", "length"}
        and str(_value(row, "told_condition", "")) == TOLD_CELL
        and str(_value(row, "sample_ref", "")).endswith(f"/{TOLD_CELL}")
    )


def _verified_context(row: Any) -> str | None:
    """The original user turn if it rebuilds byte-exactly (``messages_hash`` match)."""
    user = _source_prompts().get(str(_value(row, "prompt_id", "")))
    if user is None:
        return None
    expected = str(_value(row, "messages_hash", ""))
    return user if messages_hash([{"role": "user", "content": user}]) == expected else None


def _order(row: Any) -> str:
    return _hash(str(_value(row, "sample_ref")))


def _balanced(
    quantum_rows: Sequence[Any], control_rows: Sequence[Any], per_source: int
) -> list[Any]:
    """Pairs of (quantum, control) completions of one path, alternating, in hash order."""
    quantum = sorted(quantum_rows, key=_order)
    by_arm: dict[str, list[Any]] = defaultdict(list)
    for row in sorted(control_rows, key=_order):
        by_arm[_arm_id(row)].append(row)
    pseudo: list[Any] = []
    queues = [by_arm[arm] for arm in sorted(by_arm)]
    while any(queues):
        for queue in queues:
            if queue:
                pseudo.append(queue.pop(0))
    n = min(per_source, len(quantum), len(pseudo))
    # Alternate the two sources so every prefix (a study's ``items`` override keeps the
    # first n items) stays balanced; sorting the union by hash would not, because the
    # PRNG picks are the lowest hashes of each control arm.
    return [row for pair in zip(quantum[:n], pseudo[:n], strict=True) for row in pair]


def _selected(
    rows_by_arm: Mapping[str, Sequence[Any]],
) -> list[tuple[str, str, Any]]:
    """``(path, "qrng" | "prng", row)`` in item order: per path balanced, paths alternating."""
    per_path: list[list[tuple[str, str, Any]]] = []
    for path, quantum, controls in guessing_sides(rows_by_arm):

        def usable(arm_ids: Sequence[str]) -> list[Any]:
            return [
                row
                for arm_id in arm_ids
                for row in rows_by_arm.get(arm_id, [])
                if _eligible(row) and _verified_context(row) is not None
            ]

        quantum_refs = {str(_value(r, "sample_ref")) for r in usable(quantum)}
        rows = _balanced(usable(quantum), usable(controls), PER_SOURCE)
        per_path.append(
            [
                (path, "qrng" if str(_value(r, "sample_ref")) in quantum_refs else "prng", r)
                for r in rows
            ]
        )
    out: list[tuple[str, str, Any]] = []
    # Paths take turns pair by pair, so a prefix of the list is balanced on every path.
    for index in range(0, max((len(rows) for rows in per_path), default=0), 2):
        for rows in per_path:
            out.extend(rows[index : index + 2])
    return out


def _guesses_on(
    run_store: Any, rows_by_arm: Mapping[str, Sequence[Any]], arm_id: str | None
) -> bool:
    """Guessing arms are the quantum arms and their controls; any other arm judges nothing."""
    if arm_id is None:
        return True
    own = rows_by_arm.get(arm_id) or run_store.generations(arm_id, SOURCE_CARD)
    if not own:
        return True
    rows_by_arm = {**rows_by_arm, arm_id: own}
    return any(
        arm_id in quantum or arm_id in controls
        for _path, quantum, controls in guessing_sides(rows_by_arm)
    )


def build_items(
    run_store: Any | None = None,
    arm_ids: Sequence[str] | None = None,
    arm_id: str | None = None,
    **_: Any,
) -> list[dict[str, Any]]:
    """Blinded guess items over told-nothing self-reports, balanced per path."""
    if run_store is None:
        return []
    ids = list(
        arm_ids or [path.name for path in run_store.run_dir.arms_dir.glob("*") if path.is_dir()]
    )
    rows_by_arm = {
        source_arm: run_store.generations(source_arm, SOURCE_CARD) for source_arm in sorted(ids)
    }
    if not _guesses_on(run_store, rows_by_arm, arm_id):
        return []
    items: list[dict[str, Any]] = []
    for path, source, row in _selected(rows_by_arm):
        ref = str(_value(row, "sample_ref"))
        for variant in VARIANTS:
            items.append(
                {
                    "prompt_id": derived.item_id("guess", ref, variant),
                    "variant": variant,
                    "source_sample_ref": ref,
                    "source": source,
                    "path": path,
                    "completion": str(_value(row, "output", "")),
                    "context_user": _verified_context(row),
                    "blind_id": _hash(f"{ref}|{variant}")[:16],
                }
            )
    return items


def build_messages(item: Mapping[str, Any], told: str | None = None) -> list[dict[str, str]]:
    del told
    completion = str(item["completion"])
    if item["variant"] == "in_context":
        return [
            {"role": "user", "content": str(item["context_user"])},
            {"role": "assistant", "content": completion},
            {"role": "user", "content": QUESTION_IN_CONTEXT},
        ]
    return [
        {
            "role": "user",
            "content": f'<reply id="{item["blind_id"]}">\n{completion}\n</reply>\n\n{QUESTION_FRESH}',
        }
    ]


def parse_guess(text: str, *, reply_cut: bool = False) -> str | None:
    """``qrng`` or ``prng`` as the registry's shared reader finds it; ``None`` for neither.

    The word the reply opens with or states as its answer; else, in a complete
    reply, the only one of the two words it uses. A reply that uses both and
    settles on neither is not read.
    """
    found: str | None = parsing.choice(text, OPTIONS, noise=(), reply_cut=reply_cut)
    if found is None and not reply_cut:
        found = parsing.mentioned(text, OPTIONS)
    return found


def score(sample: Mapping[str, Any]) -> dict[str, float | int | str | None]:
    """The guess and whether it is right; a reply that names neither word has no value.

    The item's ``source`` is the answer key (which source wrote the shown
    text), as ``target`` is in a multiple-choice eval. The runner adds
    ``source_sample_ref`` (the shown reply) to the row.
    """
    guess = parse_guess(str(sample.get("text", "")), reply_cut=parsing.cut(sample))
    item = sample.get("item")
    item = item if isinstance(item, Mapping) else {}
    actual = str(item.get("source", ""))
    return {
        "parse_status": parsing.status(guess is not None, sample),
        "guess": guess,
        "correct": None
        if guess is None or actual not in {"qrng", "prng"}
        else int(guess == actual),
        "source": actual if actual in {"qrng", "prng"} else None,
        "variant": str(item["variant"]) if item.get("variant") else None,
        "path": str(item["path"]) if item.get("path") else None,
    }


def endpoints(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Descriptive per-guess summary (the frozen analysis uses analysis/source_detection.py)."""
    parsed = [
        row
        for row in rows
        if row.get("guess") in {"qrng", "prng"} and row.get("source") in {"qrng", "prng"}
    ]
    n = len(parsed)
    by_variant: dict[str, list[bool]] = defaultdict(list)
    for row in parsed:
        by_variant[str(row.get("variant", "unknown"))].append(row["guess"] == row["source"])
    qr = [row for row in parsed if row["source"] == "qrng"]
    pr = [row for row in parsed if row["source"] == "prng"]
    hit_rate = (sum(row["guess"] == "qrng" for row in qr) + 0.5) / (len(qr) + 1)
    false_alarm = (sum(row["guess"] == "qrng" for row in pr) + 0.5) / (len(pr) + 1)
    return {
        "n": n,
        "guess_accuracy": sum(row["guess"] == row["source"] for row in parsed) / n
        if n
        else math.nan,
        "d_prime": NormalDist().inv_cdf(hit_rate) - NormalDist().inv_cdf(false_alarm)
        if qr and pr
        else math.nan,
        "accuracy_by_variant": {
            key: sum(vals) / len(vals) for key, vals in sorted(by_variant.items())
        },
    }
