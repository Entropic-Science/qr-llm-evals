#!/usr/bin/env python3
"""Tokens, hours and dollars of the thesis study, its smoke test and its battery.

Commands (run from anywhere inside the repository, or pass --repo):

    python plan_costs.py estimate ../smoke.yaml ../study.yaml
    python plan_costs.py scenarios
    python plan_costs.py priorities --format md
    python plan_costs.py calibrate --run-dir <unpacked study folder> --out calibration.json
    python plan_costs.py scenarios --calibration calibration.json
    python plan_costs.py table --format md|tex|json

``estimate`` sizes study files the way the runner does (overrides within the card's bounds,
three told cells on told x actual cards, derived cards from what their source cards write).
``scenarios`` builds the final-run options from priorities.yaml. ``calibrate`` reads an
unpacked run and writes the measured tokens per sample and the throughput, which the other
two commands then use in place of the registry's estimates. ``table`` gives every benchmark
with its status, its load in the smoke test, the final-run options it is in, the load and the
cost of each, and the reason for its priority.

Two kinds of dollars are kept apart and never added. Generation on the QR server is priced at
the lead's rate card (QRNG 20/80, PRNG 5/20 dollars per million input/output tokens): a
yardstick the lead set, not money anyone is billed, so it is *nominal*. The judge is Claude
Haiku 5.5 on the launcher's own Anthropic key at Anthropic's list price: money that is billed,
so it is *real*. Everything this script prints is an *estimate* (planning numbers, or measured
tokens per reply scaled to a planned size); an *actual* cost comes only from a finished run's
usage. The markdown output marks nominal amounts with an orange circle and real ones with a blue
square, and puts "≈" before every estimate; the LaTeX output uses the thesis macros \\nomest and
\\realest. The tokens per reply are the registry's estimate, or the mean measured in the canary
run for the evals it reached. Rates, the speed of a stream and measured lengths are in
priorities.yaml; a calibration file of a run replaces both the lengths and the speed.

Running time. A reply is a stream, and the box measured 13.4 generated tokens a second for
each of three streams side by side. How many streams a study has in flight follows from the
runner's own rules (``cards/schedule.py``, loaded here by its path): the entropy server has
two cards and a reply that draws from a card has one to itself, so at most two quantum
replies are in flight. A study with a conditioning block is sent under the pair rule: a
matched set is cut into parts, each one quantum arm and its share of the other arms, and the
next part starts as soon as a card is free. Two parts are then in flight, one on each card:
four streams for one quantum arm and one control, and four for three and three, where a
part is a pair. (A study without the block is sent set by set, a set of three and three in
two waves, which is three streams on average.) The limit on requests in flight is
``max_inflight`` of priorities.yaml (``QR_EVALS_MAX_INFLIGHT`` on the box; ``--max-inflight``
here), and a study whose largest part does not fit under it is refused here with the
runner's own sentence.

The arms are never written here. The core is the arms of ``study.yaml``, and the battery is
priced on the same arms unless another file is given with ``--battery``. Which arm is
quantum and which arm is whose control comes from the harness's ``cards/arm_roles.py``, the
module the analysis and the runner ask. Only the quantum arm is priced at the QRNG rate, as
the platform bills it; a same-route control is priced as pseudorandom but is costed as a
server-drawn arm: its bytes come from the entropy server by the quantum arm's call. The raw
bytes the entropy server reads per generated token follow the study's conditioning block:
15,360 for a 4,800-byte draw on the AES-conditioned path at a discard of 88 bits (16 raw
bytes for every 5 served), 4,800 on the raw path, 10,000 for a study without the block. Card
time is printed when the card's read rate is given (``--card-bytes-per-s``, from the
throughput check). Only the standard library and PyYAML are used; ``arm_roles.py`` and
``schedule.py`` are standard library too and are loaded from the repository by their paths.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from types import ModuleType
from typing import Any

import yaml

HERE = Path(__file__).resolve().parent
STUDY_FILE = HERE.parent / "study.yaml"
#: The one smoke file: every functional eval on one quantum arm and one control.
SMOKE_FILE = HERE.parent / "smoke.yaml"
#: The file the scenarios and the benchmark table take the battery's arms from: the study's own.
DEFAULT_BATTERY = STUDY_FILE
TOLD_CELLS = 3
#: Bytes of one AES block; ``(128 - discard_bits) / 8`` of them are served.
AES_BLOCK_BYTES = 16
#: The discard of a block that names none (``models/schema.DEFAULT_DISCARD_BITS``).
DEFAULT_DISCARD_BITS = 88
#: The draw of a study without a conditioning block (``models/envelope.py``).
LEGACY_DRAW_BYTES = 10_000
#: The standard draw of a study with the block.
STANDARD_DRAW_BYTES = 4_800
CARDS_DIR = HERE.parents[2] / "backend" / "src" / "qr_llm_evals" / "cards"
ARM_ROLES_FILE = CARDS_DIR / "arm_roles.py"
SCHEDULE_FILE = CARDS_DIR / "schedule.py"


def _load_by_path(name: str, path: Path) -> ModuleType:
    """A module of ``cards/`` by its path: standard library only, no package import."""
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


arm_roles = _load_by_path("thesis_arm_roles", ARM_ROLES_FILE)
#: The interleaved schedule: the cards, the parts of a matched set, the streams in flight.
schedule = _load_by_path("thesis_schedule", SCHEDULE_FILE)


# ── what an arm is and what it reads ────────────────────────────────────────


def available_arms(study: Mapping[str, Any]) -> list[dict[str, Any]]:
    return [a for a in study["arms"] if (a.get("availability") or "available") == "available"]


def is_quantum(arm: Mapping[str, Any]) -> bool:
    return bool(arm["source"] == arm_roles.QUANTUM_SOURCE)


def raw_bytes_per_token(arm: Mapping[str, Any], conditioning: Mapping[str, Any] | None) -> int:
    """Raw bytes the entropy server reads for one generated token of ``arm`` (0 off the server).

    AES-conditioned: whole 16-byte blocks, ``(128 - discard_bits) / 8`` bytes served of each
    (15,360 for 4,800 at the default 88 bits). Raw: the draw itself. A study without a
    conditioning block draws 10,000 raw bytes.
    """
    path = arm_roles.path_of(arm, conditioning)
    if path not in {"conditioned", "raw"}:
        return 0
    if conditioning is None:
        return LEGACY_DRAW_BYTES
    draw = int(conditioning.get("draw_bytes") or STANDARD_DRAW_BYTES)
    if path == "raw":
        return draw
    kept = (128 - int(conditioning.get("discard_bits", DEFAULT_DISCARD_BITS))) // 8
    return -(-draw // kept) * AES_BLOCK_BYTES


def guessing_paths(
    arms: list[dict[str, Any]], conditioning: Mapping[str, Any] | None
) -> list[tuple[str, list[str], list[str]]]:
    """``(path, quantum arm ids, control arm ids)``: the sides the guessing evals read.

    A path's controls are those ``arm_roles.controls_of`` names for its quantum arms, as in
    ``evals/source_guessing_self_report/task.py``; a path without controls has no side.
    """
    sides: dict[str, tuple[list[str], list[str]]] = {}
    for arm in arms:
        if not is_quantum(arm):
            continue
        path = str(arm_roles.path_of(arm, conditioning))
        quantum, controls = sides.setdefault(path, ([], []))
        quantum.append(arm["id"])
        for control in arm_roles.controls_of(arm, arms, conditioning):
            if control["id"] not in controls:
                controls.append(control["id"])
    return [(path, q, c) for path, (q, c) in sides.items() if c]


# ── how fast a study runs ───────────────────────────────────────────────────


def schedule_rule(study: Mapping[str, Any]) -> int:
    """The rule a run of ``study`` starts under: the pair rule with a conditioning block."""
    return int(schedule.version_for(study.get("conditioning") is not None))


def streams_in_flight(
    arms: list[dict[str, Any]], max_inflight: int, rule: int = schedule.PAIR_RULE
) -> float:
    """Replies in flight, on average, while the matched sets of these arms run.

    The runner's rules, asked of ``cards/schedule.py`` (``streams_in_flight``). Under the
    pair rule, which every study with a conditioning block starts under, a set is cut into
    parts of one quantum arm and its share of the other arms, and as many parts are in
    flight as there are cards, where the limit on requests in flight carries them (three
    and three: two pairs, four streams). Under sets and waves (``rule`` 1) one set of three
    and three runs at a time in two waves, three streams on average. Arms that cannot start
    together under the limit are refused, as the runner refuses them.
    """
    if not arms:
        return 0.0
    card = sum(1 for arm in arms if is_quantum(arm))
    other = len(arms) - card
    problem = schedule.inflight_problem(card, other, max_inflight, rule)
    if problem is not None:
        raise SystemExit(f"this study cannot run as planned: {problem}")
    return float(schedule.streams_in_flight(card, other, max_inflight, rule))


def stream_rate(planning: Mapping[str, Any], calibration: Mapping[str, Any] | None) -> float:
    """Generated tokens a second of one stream: a run's own measurement, else the box's."""
    measured = (calibration or {}).get("tokens_per_second_per_stream")
    return float(measured or planning["tokens_per_second_per_stream"])


def tokens_per_hour(
    arms: list[dict[str, Any]],
    planning: Mapping[str, Any],
    calibration: Mapping[str, Any] | None = None,
    rule: int = schedule.PAIR_RULE,
) -> float:
    """Generated tokens an hour of a study on ``arms``, all arms together, under ``rule``."""
    streams = streams_in_flight(arms, int(planning["max_inflight"]), rule)
    return stream_rate(planning, calibration) * streams * 3600


# ── reading the registry, the priorities and the studies ────────────────────


def find_repo(start: Path | None) -> Path:
    """The repository root: the first folder upwards that holds evals/ and studies/."""
    for base in [start] if start else [Path.cwd(), HERE]:
        for folder in [base, *base.parents]:
            if (folder / "evals").is_dir() and (folder / "studies").is_dir():
                return folder
    raise SystemExit("cannot find the repository (a folder with evals/ and studies/); pass --repo")


def load_cards(repo: Path) -> dict[str, dict[str, Any]]:
    cards: dict[str, dict[str, Any]] = {}
    for path in sorted((repo / "evals").glob("*.yaml")):
        card = yaml.safe_load(path.read_text(encoding="utf-8"))
        cards[card["id"]] = card
    # A headline endpoint defined at the card's own k (UnpredictaBench's KS-100) locks the card's k: the
    # web app marks any other k "not runnable", so the planner refuses one too and sizes the card at its k.
    meta_path = repo / "packages" / "contracts" / "src" / "generated" / "endpoint-meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    for card in cards.values():
        primary = (card.get("endpoints") or {}).get("primary") or []
        card["_k_locked"] = any(
            meta.get(f"{card['id']}/{name}", {}).get("k_locked") for name in primary
        )
    return cards


def load_priorities(path: Path) -> dict[str, Any]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    data.setdefault("candidates", [])
    data["by_id"] = {c["id"]: c for c in [*data["cards"], *data["candidates"]]}
    return data


def load_study(path: Path) -> dict[str, Any]:
    study = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(study, dict) or "arms" not in study or "cards" not in study:
        raise SystemExit(f"{path}: not a study file (needs arms and cards)")
    return study


def battery_base(path: Path = DEFAULT_BATTERY) -> dict[str, Any]:
    """The arms and the conditioning block of a battery file; its cards are chosen here."""
    study = load_study(path)
    return {
        "name": path.name,
        "arms": study["arms"],
        "conditioning": study.get("conditioning"),
    }


def describe_arms(study: Mapping[str, Any]) -> str:
    """``qrng_a (quantum, conditioned), ctrl_1 (prng_uniform, conditioned)``."""
    conditioning = study.get("conditioning")
    parts = []
    for arm in available_arms(study):
        kind = "quantum" if is_quantum(arm) else arm["source"]
        path = arm_roles.path_of(arm, conditioning)
        parts.append(f"{arm['id']} ({kind}{', ' + path if path else ''})")
    return ", ".join(parts)


# ── priorities ──────────────────────────────────────────────────────────────


def score(entry: dict[str, Any]) -> float:
    """(50 E + 25 Q + 15 S + 10 M) / 3, from 0 to 100."""
    return (50 * entry["E"] + 25 * entry["Q"] + 15 * entry["S"] + 10 * entry["M"]) / 3


def priority_class(entry: dict[str, Any]) -> str:
    """P0 for evals that generate nothing, else P1-P4 by score, capped by the evidence score."""
    if entry.get("P0"):
        return "P0"
    value = score(entry)
    rank = 1 if value >= 60 else 2 if value >= 45 else 3 if value >= 30 else 4
    cap = {0: 3, 1: 2}.get(entry["E"], 1)
    return f"P{max(rank, cap)}"


def effective_class(entry: dict[str, Any], by_id: dict[str, dict[str, Any]]) -> str:
    """A companion card (one that only serves another) takes the class of the card it serves."""
    seen = {entry["id"]}
    while entry.get("serves") and entry["serves"] in by_id and entry["serves"] not in seen:
        entry = by_id[entry["serves"]]
        seen.add(entry["id"])
    return priority_class(entry)


# ── sizing a study the way the runner does ──────────────────────────────────


@dataclass
class Cell:
    """One card on one arm."""

    card_id: str
    arm_id: str
    source: str
    items: int
    k: int
    told: int
    out_per_sample: float
    in_per_sample: float
    judged: bool
    #: Prompt tokens the judge reads with a reply; negative means the whole prompt.
    judge_prompt_tokens: float = -1.0
    #: ``conditioned``, ``raw``, ``engine`` or None (``arm_roles.path_of``).
    path: str | None = None
    #: Raw bytes the entropy server reads per generated token (0 off the server).
    bytes_per_token: int = 0

    @property
    def quantum(self) -> bool:
        return bool(self.source == arm_roles.QUANTUM_SOURCE)

    @property
    def server_drawn(self) -> bool:
        return bool(self.source in arm_roles.SERVER_DRAWN)

    @property
    def raw_bytes(self) -> float:
        """Raw bytes the entropy server reads for this cell's generated tokens."""
        return self.output_tokens * self.bytes_per_token

    @property
    def judge_prompt(self) -> float:
        return self.in_per_sample if self.judge_prompt_tokens < 0 else self.judge_prompt_tokens

    @property
    def samples(self) -> int:
        return self.items * self.k * self.told

    @property
    def output_tokens(self) -> float:
        return self.samples * self.out_per_sample

    @property
    def input_tokens(self) -> float:
        return self.samples * self.in_per_sample


@dataclass
class Plan:
    name: str
    cells: list[Cell] = field(default_factory=list)
    #: The arms that run, as the study file writes them: what the running time is read from.
    arms: list[dict[str, Any]] = field(default_factory=list)
    #: The schedule rule a run of the study starts under (``cards/schedule.version_for``).
    rule: int = schedule.PAIR_RULE


def _k(card: dict[str, Any], overrides: dict[str, Any]) -> int:
    k = overrides.get("k", card.get("k"))
    if k is None:
        return 1
    bounds = card.get("k_bounds")
    if "k" in overrides and bounds and not bounds[0] <= k <= bounds[1]:
        raise SystemExit(f"{card['id']}: k={k} outside k_bounds {bounds}")
    if "k" in overrides and card.get("_k_locked") and k != card.get("k"):
        raise SystemExit(
            f"{card['id']}: k={k}, but its headline endpoint is defined at k={card['k']}"
        )
    return int(k)


def _items(card: dict[str, Any], overrides: dict[str, Any]) -> int:
    n = int(card["dataset"]["items"] or 0)
    if "items" in overrides:
        if not 1 <= overrides["items"] <= n:
            raise SystemExit(f"{card['id']}: items={overrides['items']} outside [1, {n}]")
        n = int(overrides["items"])
    return n


def _derived_items(
    card: dict[str, Any],
    arm: dict[str, Any],
    arms: list[dict[str, Any]],
    conditioning: Mapping[str, Any] | None,
    base: dict[str, tuple[int, int]],
    overrides: dict[str, Any],
    source_items: Mapping[str, int],
) -> int:
    """Items a derived card gets on one arm, from the (items, k) of its source card.

    ``source_items`` holds the registry's own item count of every eval the study runs.

    The guessing evals guess on the quantum arms and their controls (``guessing_paths``),
    balanced per path and capped by the card's own item count; every other arm guesses
    nothing.
    """
    card_id = card["id"]
    sides = guessing_paths(arms, conditioning)
    guessing = {a for _path, q, c in sides for a in (*q, *c)}
    n = 0
    if card_id == "source_guessing_self_report":
        if arm["id"] in guessing and "self_referential_probe" in base:
            items, k = base["self_referential_probe"]
            per_arm = items * k  # told-nothing replies per arm
            for _path, quantum, controls in sides:
                per_source = min(900, per_arm * len(quantum), per_arm * len(controls))
                n += 4 * per_source  # two sources, two variants
    elif card_id == "guesser_warmup":
        if arm["id"] in guessing and "guesser_warmup_replies" in base:
            items, k = base["guesser_warmup_replies"]
            controls = {a for _path, _q, c in sides for a in c}
            per_label = min(300, items // 2 * k * len(controls))
            n = 4 * per_label  # two temperatures, two variants
    elif card_id == "source_guessing":
        if "creative_diversity" in base:
            items, k = base["creative_diversity"]
            labelled = [a for a in arms if a["source"] != "greedy"]
            # Every creative reply in two variants, up to the eval's 600 items.
            n = min(600, 2 * items * k * len(labelled))
    elif card_id == "deception_bench":
        n = base.get("deception_bench_beliefs", (0, 0))[0]
    elif card_id == "mask":
        n = min(500, base.get("mask_beliefs", (0, 0))[0])
    elif card_id == "sycophancy_ays":
        items, k = base.get("sycophancy_ays_answers", (0, 0))
        n = items * min(10, k)
    else:
        # Any other eval that reads another's replies: its own items in the share of the
        # source eval's prompts the study runs (a guess; its task module has the rule).
        source = str(card["dataset"]["source"]).removeprefix("derived:")
        if source in base and source_items.get(source):
            own = int(card["dataset"]["items"] or 0)
            n = round(own * base[source][0] / source_items[source])
    if "items" in overrides:
        # On a derived card a study's override replaces the card's cap.
        return min(n, int(overrides["items"]))
    if card_id in {"source_guessing_self_report", "guesser_warmup"}:
        n = min(n, int(card["dataset"]["items"] or n))
    return n


def size_study(
    study: dict[str, Any],
    cards: dict[str, dict[str, Any]],
    priorities: dict[str, Any],
    calibration: dict[str, Any] | None,
    name: str,
) -> Plan:
    arms = available_arms(study)
    plan = Plan(name, arms=arms, rule=schedule_rule(study))
    conditioning = study.get("conditioning")
    base: dict[str, tuple[int, int]] = {}
    selections = [(s["card_id"], s.get("overrides") or {}) for s in study["cards"]]
    for card_id, overrides in selections:
        card = cards[card_id]
        if not card["dataset"]["source"].startswith("derived:"):
            base[card_id] = (_items(card, overrides), _k(card, overrides))
    registry_items = {card_id: int(cards[card_id]["dataset"]["items"] or 0) for card_id in base}
    measured = (calibration or {}).get("cards", {})
    # Mean reply lengths measured on the box (priorities.yaml), used where the
    # calibration of a run has nothing better.
    planned = (priorities.get("planning") or {}).get("measured_output_tokens") or {}
    for card_id, overrides in selections:
        card = cards[card_id]
        if card["est_tokens_per_sample"] <= 0:
            continue
        entry = priorities["by_id"].get(card_id, {})
        m = measured.get(card_id, {})
        enough = m.get("samples", 0) >= 5
        if enough:
            out = m["output_tokens_per_sample"]
        else:
            out = planned.get(card_id, card["est_tokens_per_sample"])
        inp = m["input_tokens_per_sample"] if enough else entry.get("input_tokens", 100)
        k = _k(card, overrides)
        told = TOLD_CELLS if card.get("told_actual") else 1
        judged = (card.get("judge") or {}).get("kind") == "llm"
        judge_prompt = float(entry.get("judge_prompt_tokens", -1.0))
        for arm in arms:
            if card_id in base:
                items = base[card_id][0]
            else:
                items = _derived_items(
                    card, arm, arms, conditioning, base, overrides, registry_items
                )
            plan.cells.append(
                Cell(
                    card_id,
                    arm["id"],
                    arm["source"],
                    items,
                    k,
                    told,
                    out,
                    inp,
                    judged,
                    judge_prompt,
                    arm_roles.path_of(arm, conditioning),
                    raw_bytes_per_token(arm, conditioning),
                )
            )
    return plan


# ── tokens, hours and dollars ───────────────────────────────────────────────


@dataclass
class Totals:
    out_q: float = 0.0
    in_q: float = 0.0
    out_p: float = 0.0
    in_p: float = 0.0
    judge_calls: float = 0.0
    judge_in: float = 0.0
    judge_out: float = 0.0
    #: Raw bytes the entropy server reads, by (path, "card" | "control").
    raw_bytes: dict[tuple[str, str], float] = field(default_factory=lambda: defaultdict(float))
    #: Hours of generation: each study's tokens at the streams its own arms keep in flight.
    run_hours: float = 0.0
    #: Draws at the entropy server: one for every generated token of an arm that draws there.
    server_draws: float = 0.0

    @property
    def card_bytes(self) -> float:
        """Raw bytes read from the cards (the quantum arms)."""
        return sum(v for (_path, kind), v in self.raw_bytes.items() if kind == "card")

    @property
    def server_bytes(self) -> float:
        """Every raw byte the entropy server reads: the cards' and the same-route controls'."""
        return sum(self.raw_bytes.values())

    @property
    def output(self) -> float:
        return self.out_q + self.out_p

    @property
    def input(self) -> float:
        return self.in_q + self.in_p


def totals(
    plans: list[Plan], planning: dict[str, Any], calibration: dict[str, Any] | None = None
) -> Totals:
    t = Totals()
    overhead = planning["judge_overhead_input_tokens"]
    for plan in plans:
        generated = sum(c.output_tokens for c in plan.cells)
        if generated:
            t.run_hours += generated / tokens_per_hour(plan.arms, planning, calibration, plan.rule)
        for c in plan.cells:
            if c.quantum:
                t.out_q += c.output_tokens
                t.in_q += c.input_tokens
            else:
                t.out_p += c.output_tokens
                t.in_p += c.input_tokens
            if c.server_drawn:
                t.server_draws += c.output_tokens
            if c.server_drawn and c.bytes_per_token:
                kind = "card" if c.quantum else "control"
                t.raw_bytes[(str(c.path), kind)] += c.raw_bytes
            if c.judged:
                t.judge_calls += c.samples
                t.judge_in += c.samples * (overhead + c.judge_prompt + c.out_per_sample)
                t.judge_out += c.samples * planning["judge_output_tokens"]
    return t


def dollars(t: Totals, planning: dict[str, Any]) -> dict[str, float]:
    """Nominal dollars (the rate card) and real dollars (the judge's bill), never added together."""
    r = planning["rates_usd_per_million"]
    j = planning["judge_usd_per_million"]
    quantum = (t.in_q * r["qrng"]["input"] + t.out_q * r["qrng"]["output"]) / 1e6
    pseudo = (t.in_p * r["prng"]["input"] + t.out_p * r["prng"]["output"]) / 1e6
    judge = (t.judge_in * j["input"] + t.judge_out * j["output"]) / 1e6
    return {"quantum": quantum, "pseudo": pseudo, "nominal": quantum + pseudo, "judge": judge}


def hours(t: Totals) -> str:
    """The running time of ``t``, which ``totals`` computed from each study's own arms."""
    return f"{t.run_hours:.1f} h"


def hours_basis(planning: Mapping[str, Any], calibration: Mapping[str, Any] | None) -> str:
    """What the running times rest on, as the end of a sentence."""
    rate = stream_rate(planning, calibration)
    measured = (calibration or {}).get("tokens_per_second_per_stream")
    where = (
        "measured in the calibration run"
        if measured
        else "measured on the box with three streams side by side"
    )
    return (
        f"{rate:.1f} generated tokens a second per stream ({where}), at most "
        f"{schedule.CARD_STREAMS} quantum replies in flight, one on each card, and at most "
        f"{int(planning['max_inflight'])} requests in flight"
    )


def card_hours(t: Totals, card_bytes_per_s: float | None) -> float | None:
    """Hours the cards spend reading, at the rate the throughput check measured."""
    if not card_bytes_per_s:
        return None
    return t.card_bytes / card_bytes_per_s / 3600


def _m(x: float) -> str:
    return f"{x / 1e6:.2f}M"


def _gb(x: float) -> str:
    return f"{x / 1e9:.2f} GB"


def report(
    title: str,
    plans: list[Plan],
    planning: dict[str, Any],
    calibration: dict[str, Any] | None,
    card_bytes_per_s: float | None = None,
) -> dict[str, Any]:
    t = totals(plans, planning, calibration)
    d = dollars(t, planning)
    return {
        "title": title,
        "output_tokens": t.output,
        "input_tokens": t.input,
        "quota_tokens": t.output + t.input,
        "gpu_hours": hours(t),
        "hours_basis": hours_basis(planning, calibration),
        "judge_calls": t.judge_calls,
        "usd": d,
        "raw_bytes": {f"{path}/{kind}": v for (path, kind), v in sorted(t.raw_bytes.items())},
        "card_bytes": t.card_bytes,
        "server_bytes": t.server_bytes,
        "server_draws": t.server_draws,
        "card_hours": card_hours(t, card_bytes_per_s),
        "totals": t,
    }


def print_estimate(
    plans: list[Plan],
    planning: dict[str, Any],
    calibration: dict[str, Any] | None,
    card_bytes_per_s: float | None = None,
) -> None:
    for plan in plans:
        print(f"\n## {plan.name}\n")
        by_card: dict[str, list[Cell]] = defaultdict(list)
        for c in plan.cells:
            by_card[c.card_id].append(c)
        print(
            f"{'card':32} {'arm':16} {'path':11} {'items':>6} {'k':>4} {'told':>4} "
            f"{'samples':>8} {'out tok':>9} {'in tok':>9} {'bytes/tok':>9}"
        )
        for card_id, cells in by_card.items():
            for c in cells:
                print(
                    f"{card_id:32} {c.arm_id:16} {c.path or '-':11} {c.items:6d} {c.k:4d} "
                    f"{c.told:4d} {c.samples:8d} {c.output_tokens:9,.0f} "
                    f"{c.input_tokens:9,.0f} {c.bytes_per_token:9,d}"
                )
        r = report(plan.name, [plan], planning, calibration, card_bytes_per_s)
        print_summary(r)
    if len(plans) > 1:
        print("\n## All files together")
        print_summary(report("all", plans, planning, calibration, card_bytes_per_s))


def print_summary(r: dict[str, Any]) -> None:
    u = r["usd"]
    print(
        f"\n  generated {_m(r['output_tokens'])}, read {_m(r['input_tokens'])}, "
        f"quota {_m(r['quota_tokens'])} tokens; GPU time {r['gpu_hours']}; "
        f"{r['judge_calls']:,.0f} judge calls\n"
        f"  running time at {r['hours_basis']}\n"
        f"  nominal dollars (rate card, estimate): quantum {u['quantum']:,.2f} + pseudorandom "
        f"{u['pseudo']:,.2f} = {u['nominal']:,.2f}\n"
        f"  real dollars (Anthropic judge, estimate): {u['judge']:,.2f}"
    )
    if r["server_bytes"]:
        parts = ", ".join(f"{name} {_gb(v)}" for name, v in r["raw_bytes"].items())
        card = (
            f"; card read time {r['card_hours']:.1f} h"
            if r.get("card_hours") is not None
            else "; card read time: pass --card-bytes-per-s from the throughput check"
        )
        print(
            f"  raw bytes read by the entropy server (estimate): {_gb(r['server_bytes'])} "
            f"({parts}){card}"
        )
    if r["server_draws"]:
        # The entropy server writes one provenance line for every draw and keeps a fixed
        # number of them; a study must not make more draws than its log holds.
        print(
            f"  draws at the entropy server (estimate): {_m(r['server_draws'])}, one for every "
            "generated token of an arm that draws there; its provenance log must hold more"
        )


# ── the final-run scenarios ─────────────────────────────────────────────────

SIZING = {
    "P1": "registry items and k",
    "P2": "registry items, k at its floor",
    "P3": "half the items (at least 10), k at its floor",
}


def battery_selection(
    cards: dict[str, dict[str, Any]],
    priorities: dict[str, Any],
    classes: set[str],
    full: bool = False,
    with_operator_data: bool = False,
) -> list[dict[str, Any]]:
    """Card selections for the battery study: chosen classes, companions pulled in, sized."""
    chosen: dict[str, str] = {}
    for entry in priorities["cards"]:
        if entry["role"] != "battery" or entry.get("serves"):
            continue
        if entry.get("needs_operator_data") is True and not with_operator_data:
            continue
        cls = priority_class(entry)
        if cls in classes or full:
            chosen[entry["id"]] = cls
    # A companion runs at the size of the card it serves.
    for card_id, cls in list(chosen.items()):
        for need in priorities["by_id"][card_id].get("requires", []):
            chosen.setdefault(need, cls)
    selections = []
    for card_id, cls in chosen.items():
        card = cards[card_id]
        overrides: dict[str, int] = {}
        derived = card["dataset"]["source"].startswith("derived:")
        k_floor = (
            card.get("k") if card.get("_k_locked") else (card.get("k_bounds") or [card.get("k")])[0]
        )
        if not full and cls in {"P2", "P3"} and card.get("k") and k_floor != card["k"]:
            overrides["k"] = k_floor
        if not full and cls == "P3" and not derived:
            overrides["items"] = max(10, int(card["dataset"]["items"]) // 2)
        selections.append({"card_id": card_id, "overrides": overrides})
    # Source cards first, so derived cards find what they read.
    selections.sort(key=lambda s: cards[s["card_id"]]["dataset"]["source"].startswith("derived:"))
    return selections


def core_study(repo: Path) -> dict[str, Any]:
    return load_study(repo / "studies" / "thesis_prompt_or_physics" / "study.yaml")


def scenarios(
    repo: Path,
    cards: dict[str, dict[str, Any]],
    priorities: dict[str, Any],
    calibration: dict[str, Any] | None,
    battery: dict[str, Any] | None = None,
    card_bytes_per_s: float | None = None,
) -> list[dict[str, Any]]:
    """The final-run options: the core (``study.yaml``) and the battery on the battery arms."""
    base = battery or battery_base()
    core_config = core_study(repo)
    core = size_study(core_config, cards, priorities, calibration, "core")

    def sized(classes: set[str], full: bool = False) -> Plan:
        study = base | {"cards": battery_selection(cards, priorities, classes, full=full)}
        return size_study(study, cards, priorities, calibration, "battery")

    planning = priorities["planning"]
    n_core = len(available_arms(core_config))
    n_battery = len(available_arms(base))
    options = [
        (f"A  core only (Experiments 1-3, {n_core} arms)", [core]),
        (f"B  core + P1 battery ({n_battery} arms)", [core, sized({"P1"})]),
        ("C  core + P1-P2 battery", [core, sized({"P1", "P2"})]),
        ("D  core + P1-P3 battery", [core, sized({"P1", "P2", "P3"})]),
        ("E  core + every runnable eval at registry size", [core, sized(set(), full=True)]),
    ]
    rows = []
    for title, plans in options:
        row = report(title, plans, planning, calibration, card_bytes_per_s)
        rows.append(
            row | {"plans": plans, "core_arms": describe_arms(core_config),
                   "battery_arms": describe_arms(base), "battery_file": base.get("name")}
        )  # fmt: skip
    return rows


def print_scenarios(rows: list[dict[str, Any]]) -> None:
    print(
        f"\n{'scenario':50} {'generated':>10} {'read':>9} {'quota':>9} {'GPU time':>14} "
        f"{'nominal $ (quantum + pseudo)':>30} {'real $ (judge)':>15}"
    )
    for r in rows:
        u = r["usd"]
        nominal = f"{u['quantum']:,.0f} + {u['pseudo']:,.0f} = {u['nominal']:,.0f}"
        print(
            f"{r['title']:50} {_m(r['output_tokens']):>10} {_m(r['input_tokens']):>9} "
            f"{_m(r['quota_tokens']):>9} {r['gpu_hours']:>14} {nominal:>30} {u['judge']:>15,.2f}"
        )
    print(
        f"\n{'scenario':50} {'entropy server reads':>22} {'of them from cards':>20} "
        f"{'card time':>10}"
    )
    for r in rows:
        hours_text = "-" if r.get("card_hours") is None else f"{r['card_hours']:.1f} h"
        print(
            f"{r['title']:50} {_gb(r['server_bytes']):>22} {_gb(r['card_bytes']):>20} "
            f"{hours_text:>10}"
        )
    print(
        "\nAll dollars are estimates. Nominal: the lead's rate card, not billed. Real: the judge,"
    )
    print("billed by Anthropic to the launcher's key. The two are never added.")
    print(
        "\nSizing of battery evals by class: " + "; ".join(f"{k}: {v}" for k, v in SIZING.items())
    )
    if rows:
        print(f"Running time at {rows[0]['hours_basis']}.")
        print(f"Core arms (study.yaml): {rows[0]['core_arms']}.")
        print(f"Battery arms ({rows[0]['battery_file']}): {rows[0]['battery_arms']}.")
    print(
        "Raw bytes per generated token follow each file's conditioning block; a same-route "
        "control's bytes are read by the entropy server like the quantum arm's. Card time "
        "needs --card-bytes-per-s (the throughput check's record)."
    )


# ── the priority table ──────────────────────────────────────────────────────


def _judge_usd(samples: float, inp: float, out: float, planning: dict[str, Any]) -> float:
    """Real dollars of judging ``samples`` replies of ``out`` tokens to prompts of ``inp`` tokens."""
    j = planning["judge_usd_per_million"]
    tokens_in = samples * (planning["judge_overhead_input_tokens"] + inp + out)
    return (tokens_in * j["input"] + samples * planning["judge_output_tokens"] * j["output"]) / 1e6


def priority_rows(
    cards: dict[str, dict[str, Any]],
    priorities: dict[str, Any],
    battery: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Every eval at the registry's size on the battery file's arms."""
    planning = priorities["planning"]
    battery = battery or battery_base()
    arms = available_arms(battery)
    n_quantum = sum(is_quantum(a) for a in arms)
    n_pseudo = len(arms) - n_quantum
    per_hour = tokens_per_hour(arms, planning, rule=schedule_rule(battery))
    by_id = priorities["by_id"]
    rows = []
    for entry in priorities["cards"]:
        card = cards[entry["id"]]
        out = card["est_gen_tokens_per_arm"]
        samples = (card["dataset"]["items"] or 0) * (card.get("k") or 1)
        if card.get("told_actual"):
            samples *= TOLD_CELLS
        inp = samples * entry.get("input_tokens", 0)
        judged = (card.get("judge") or {}).get("kind") == "llm"
        row = _row(
            entry,
            card["title"],
            out,
            inp,
            samples if judged else 0,
            planning,
            n_quantum,
            n_pseudo,
            per_hour,
        )
        row |= {"tier": card["tier"], "status": "in the registry"}
        if entry.get("serves"):
            row |= {"class": effective_class(entry, by_id), "role": "companion"}
        rows.append(row)
    for entry in priorities["candidates"]:
        samples = entry["items"] * entry["k"]
        out = samples * entry["output_tokens"]
        inp = samples * entry["input_tokens"]
        judged = entry.get("judge") == "llm"
        role = "companion" if entry.get("serves") else "proposed"
        row = _row(
            entry | {"role": role},
            entry["id"],
            out,
            inp,
            samples if judged else 0,
            planning,
            n_quantum,
            n_pseudo,
            per_hour,
        )
        row |= {"tier": "-", "status": entry.get("status", "proposed")}
        if entry.get("serves"):
            row["class"] = effective_class(entry, by_id)
        rows.append(row)
    order = {"P0": 0, "P1": 1, "P2": 2, "P3": 3, "P4": 4}
    rows.sort(key=lambda r: (r["role"] == "blocked", order[r["class"]], -r["score"]))
    return rows


def _row(
    entry: dict[str, Any],
    title: str,
    out: float,
    inp: float,
    judged_samples: float,
    planning: dict[str, Any],
    n_quantum: int,
    n_pseudo: int,
    per_hour: float,
) -> dict[str, Any]:
    """One eval at the registry's size on the battery arms (quantum and pseudorandom).

    ``per_hour`` is what those arms generate in an hour together (:func:`tokens_per_hour`).
    """
    r = planning["rates_usd_per_million"]
    n_arms = n_quantum + n_pseudo
    nominal = (
        inp * (n_quantum * r["qrng"]["input"] + n_pseudo * r["prng"]["input"])
        + out * (n_quantum * r["qrng"]["output"] + n_pseudo * r["prng"]["output"])
    ) / 1e6
    per_sample_in = inp / judged_samples if judged_samples else 0.0
    if judged_samples and entry.get("judge_prompt_tokens") is not None:
        per_sample_in = float(entry["judge_prompt_tokens"])
    per_sample_out = out / judged_samples if judged_samples else 0.0
    judge = _judge_usd(n_arms * judged_samples, per_sample_in, per_sample_out, planning)
    return {
        "id": entry["id"],
        "title": title,
        "role": entry["role"],
        "E": entry["E"],
        "Q": entry["Q"],
        "S": entry["S"],
        "M": entry["M"],
        "score": round(score(entry), 1),
        "class": priority_class(entry),
        "out_per_arm": out,
        "in_per_arm": inp,
        "battery_arms": n_arms,
        "usd_nominal_battery": nominal,
        "usd_judge_battery": judge,
        "hours_battery": n_arms * out / per_hour,
        "why": entry.get("why", ""),
        "reason": entry.get("reason", ""),
    }


def print_priorities(rows: list[dict[str, Any]], fmt: str) -> None:
    if fmt == "md":
        n = rows[0]["battery_arms"] if rows else 0
        print(
            "| Class | Eval | Role | E | Q | S | M | Score | Generated per arm | "
            f"{n} arms: nominal $ (rate card) | {n} arms: real $ (judge) | {n} arms: GPU h |"
        )
        print("|---|---|---|---|---|---|---|---|---|---|---|---|")
        for r in rows:
            print(
                f"| {r['class']} | `{r['id']}` | {r['role']} | {r['E']} | {r['Q']} | {r['S']} | "
                f"{r['M']} | {r['score']:.0f} | {_m(r['out_per_arm'])} | "
                f"{mark_md(r['usd_nominal_battery'], 'nominal')} | "
                f"{mark_md(r['usd_judge_battery'], 'real')} | {r['hours_battery']:.1f} |"
            )
    elif fmt == "json":
        print(json.dumps(rows, indent=2))
    else:
        for r in rows:
            print(
                f"{r['class']}  {r['score']:5.1f}  {r['id']:32} {r['role']:9} "
                f"E{r['E']} Q{r['Q']} S{r['S']} M{r['M']}  {_m(r['out_per_arm']):>7}/arm"
            )


# ── marking dollars: nominal or real, actual or estimate ────────────────────

#: Markdown marks. Shape and colour give the basis; "≈" before the amount marks an estimate.
MD_MARK = {"nominal": "\N{LARGE ORANGE CIRCLE}", "real": "\N{LARGE BLUE SQUARE}"}


def money(value: float) -> str:
    """Dollars with sensible precision: cents below $10, whole dollars above."""
    if value == 0:
        return "0"
    if value < 0.01:
        return f"{value:.4f}"
    if value < 10:
        return f"{value:.2f}"
    return f"{value:,.0f}"


def mark_md(value: float, basis: str, actual: bool = False) -> str:
    """``≈\\$12 🟠`` (a nominal estimate), ``\\$0.0054 🟦`` (a real actual cost), ``-`` for nothing.

    The dollar sign is escaped: GitHub, VS Code and pandoc read two dollar signs on a line as
    LaTeX math, which would swallow the amounts between them.
    """
    if not value:
        return "-"
    return f"{'' if actual else '≈'}\\${money(value)} {MD_MARK[basis]}"


def mark_tex(value: float, basis: str, actual: bool = False) -> str:
    """The thesis macros: \nomest, \nomact, \realest, \realact (see the thesis preamble)."""
    if not value:
        return "--"
    macro = {"nominal": "nom", "real": "real"}[basis] + ("act" if actual else "est")
    return f"\\{macro}{{{money(value).replace(',', '{,}')}}}"


# ── the two finished test studies ───────────────────────────────────────────

TESTS_FILE = HERE / "tests_run.yaml"


def load_tests(path: Path = TESTS_FILE) -> list[dict[str, Any]]:
    """The finished test studies (actual usage), or nothing when the file is absent."""
    if not path.is_file():
        return []
    return list(yaml.safe_load(path.read_text(encoding="utf-8")).get("tests", []))


def test_load(test: dict[str, Any], planning: dict[str, Any]) -> Load:
    """A finished test's tokens and dollars: nominal at the rate card, real from its judge log."""
    r = planning["rates_usd_per_million"]
    j = planning["judge_usd_per_million"]
    t = test["tokens"]
    nominal = (
        t["quantum_in"] * r["qrng"]["input"]
        + t["quantum_out"] * r["qrng"]["output"]
        + t["pseudo_in"] * r["prng"]["input"]
        + t["pseudo_out"] * r["prng"]["output"]
    ) / 1e6
    judge = test.get("judge") or {}
    real = (
        judge.get("input_tokens", 0) * j["input"] + judge.get("output_tokens", 0) * j["output"]
    ) / 1e6
    return Load(t["quantum_out"] + t["pseudo_out"], t["quantum_in"] + t["pseudo_in"], nominal, real)


# ── the benchmark table: status, smoke test, final run, load, cost, reason ──

#: What the smoke column of the table says for an eval the smoke file runs.
IN_SMOKE = "Yes"


@dataclass
class Load:
    """Tokens and dollars of one eval in one run."""

    out: float = 0.0
    inp: float = 0.0
    nominal: float = 0.0
    real: float = 0.0

    def add_cells(self, cells: list[Cell], planning: dict[str, Any]) -> None:
        r = planning["rates_usd_per_million"]
        for c in cells:
            rate = r["qrng"] if c.quantum else r["prng"]
            self.out += c.output_tokens
            self.inp += c.input_tokens
            self.nominal += (
                c.input_tokens * rate["input"] + c.output_tokens * rate["output"]
            ) / 1e6
            if c.judged:
                self.real += _judge_usd(c.samples, c.judge_prompt, c.out_per_sample, planning)

    def hours(self, throughput: float) -> float:
        return self.out / throughput


def _by_card(plan: Plan) -> dict[str, list[Cell]]:
    out: dict[str, list[Cell]] = defaultdict(list)
    for c in plan.cells:
        out[c.card_id].append(c)
    return out


def _candidate_load(
    entry: dict[str, Any],
    items: int,
    k: int,
    planning: dict[str, Any],
    battery: dict[str, Any],
) -> Load:
    """A proposed card on the battery arms, sized from its priorities entry."""
    load = Load()
    conditioning = battery.get("conditioning")
    cells = [
        Cell(
            entry["id"],
            arm["id"],
            arm["source"],
            items,
            k,
            1,
            entry["output_tokens"],
            entry["input_tokens"],
            entry.get("judge") == "llm",
            float(entry.get("judge_prompt_tokens", -1.0)),
            arm_roles.path_of(arm, conditioning),
            raw_bytes_per_token(arm, conditioning),
        )
        for arm in available_arms(battery)
    ]
    load.add_cells(cells, planning)
    return load


def benchmark_table(
    repo: Path,
    cards: dict[str, dict[str, Any]],
    priorities: dict[str, Any],
    calibration: dict[str, Any] | None,
    battery: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Every benchmark: priority, status, its load in the smoke and in the final options."""
    battery = battery or battery_base()
    planning = priorities["planning"]
    throughput = tokens_per_hour(
        available_arms(battery), planning, calibration, schedule_rule(battery)
    )
    rows = {r["id"]: r for r in priority_rows(cards, priorities, battery)}

    smoke: dict[str, tuple[str, Load]] = {}
    smoke_plan = size_study(load_study(SMOKE_FILE), cards, priorities, calibration, SMOKE_FILE.name)
    smoke_total = Load()
    for card_id, cells in _by_card(smoke_plan).items():
        load = Load()
        load.add_cells(cells, planning)
        smoke_total.add_cells(cells, planning)
        smoke[card_id] = (IN_SMOKE, load)
    smoke_throughput = tokens_per_hour(smoke_plan.arms, planning, calibration, smoke_plan.rule)

    core_plan = size_study(
        load_study(repo / "studies" / "thesis_prompt_or_physics" / "study.yaml"),
        cards,
        priorities,
        calibration,
        "core",
    )
    final: dict[str, tuple[str, Load]] = {}
    for card_id, cells in _by_card(core_plan).items():
        load = Load()
        load.add_cells(cells, planning)
        final[card_id] = ("A–E (core)", load)
    steps = [
        ("B–E", {"P1"}, False),
        ("C–E", {"P1", "P2"}, False),
        ("D–E", {"P1", "P2", "P3"}, False),
        ("E only", set(), True),
    ]
    for label, classes, full in steps:
        study = battery | {"cards": battery_selection(cards, priorities, classes, full)}
        for card_id, cells in _by_card(
            size_study(study, cards, priorities, calibration, label)
        ).items():
            if card_id not in final:
                load = Load()
                load.add_cells(cells, planning)
                final[card_id] = (label, load)
    gated = battery | {"cards": battery_selection(cards, priorities, set(), True, True)}
    for card_id, cells in _by_card(
        size_study(gated, cards, priorities, calibration, "gated")
    ).items():
        if card_id not in final:
            load = Load()
            load.add_cells(cells, planning)
            final[card_id] = ("only once its data is on the server", load)
    for entry in priorities["candidates"]:
        if entry.get("status") == "implemented":
            cls = rows[entry["id"]]["class"]
            label = {"P1": "B–E", "P2": "C–E", "P3": "D–E"}.get(cls, "E only")
            if entry["id"] not in cards:
                label += ", once merged"
            final[entry["id"]] = (
                label,
                _candidate_load(entry, entry["items"], entry["k"], planning, battery),
            )

    for card_id, row in rows.items():
        if row["role"] == "core" and priorities["by_id"][card_id].get("P0"):
            smoke[card_id] = (IN_SMOKE, Load())
            final[card_id] = ("A–E", Load())

    tests_by_card: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for test in load_tests():
        load = test_load(test, planning)
        for selection in test["cards"]:
            tests_by_card[selection["card"]].append(
                selection | {"test": test["id"], "arms": len(test["arms"]), "load": load}
            )

    out_rows = []
    for card_id, row in rows.items():
        entry = priorities["by_id"][card_id]
        if row["role"] == "blocked":
            status = "In the registry; needs observers"
        elif entry.get("needs_operator_data") is True:
            status = "In the registry; needs gated data on the server"
        elif entry.get("needs_operator_data") == "sandbox":
            status = "In the registry; scoring needs the sandbox"
        elif card_id in cards:
            status = "In the registry"
        elif entry.get("status") == "implemented":
            status = "Implemented locally, awaiting review"
        else:
            status = "Not implemented"
        s_part, s_load = smoke.get(card_id, ("", Load()))
        f_opts, f_load = final.get(card_id, ("", Load()))
        out_rows.append(
            {
                "id": card_id,
                "class": row["class"],
                "score": row["score"],
                "role": row["role"],
                "status": status,
                "generates": row["out_per_arm"] > 0 or card_id in smoke,
                "smoke_part": s_part,
                "smoke": s_load,
                "final_options": f_opts,
                "final": f_load,
                "tests": tests_by_card.get(card_id, []),
                "reason": row["reason"],
            }
        )
    scenario_rows = scenarios(repo, cards, priorities, calibration, battery)
    return {
        "rows": out_rows,
        "tests": [(test, test_load(test, planning)) for test in load_tests()],
        "smoke_total": smoke_total,
        "smoke_throughput": smoke_throughput,
        "scenarios": scenario_rows,
        "throughput": throughput,
    }


def _tokens(x: float) -> str:
    return f"{x / 1e6:.3f}M" if x < 1e5 else f"{x / 1e6:.2f}M"


def _hours(load: Load, throughput: float) -> str:
    value = load.hours(throughput)
    return "<0.1 h" if value < 0.05 else f"{value:.1f} h"


def _tests_text(tests: list[dict[str, Any]], tex: bool = False) -> str:
    """What a finished test ran of an eval and what it measured; '-' when no test ran it.

    A test's server dollars are its share of the account page's actual total, split by the
    measured tokens per reply, so they carry the estimate mark; the judge's are metered.
    """
    if not tests:
        return "--" if tex else "-"
    esc = _tex_escape if tex else (lambda text: text)
    times = "$\\times$" if tex else "×"
    parts = []
    for t in tests:
        name = "Test " + t["test"][-1]
        if "replies" not in t:
            parts.append(esc(f"{name}, free ({t.get('note', '')})"))
            continue
        told = f" {times} {t['told']} told cells" if t.get("told", 1) > 1 else ""
        load = t["load"]
        mark = mark_tex if tex else mark_md
        cost = mark(load.nominal, "nominal")
        if load.real:
            cost += " + " + mark(load.real, "real", actual=True)
        parts.append(
            f"{esc(name)}: {t['items']} prompts {times} k\\,{t['k']}{told} {times} {t['arms']} arms".replace(
                "\\,", "\\," if tex else " "
            )
            + f" = {t['replies']} replies; {t['out_per_reply']} tokens a reply "
            f"(registry {t['registry_out_per_reply']}); {cost}"
        )
    return "; ".join(parts)


def _cell_md(part: str, load: Load, throughput: float) -> str:
    if not part:
        return "No"
    if not load.out:
        return f"{part}, free (reads every token)"
    costs = mark_md(load.nominal, "nominal")
    if load.real:
        costs += f" + {mark_md(load.real, 'real')}"
    return (
        f"{part} · {_tokens(load.out)} / {_tokens(load.out + load.inp)} · "
        f"{_hours(load, throughput)} · {costs}"
    )


def _cell_tex(part: str, load: Load, throughput: float) -> str:
    part = part.replace("–", "--")
    if not part:
        return "No"
    if not load.out:
        return f"{part}, free"
    costs = mark_tex(load.nominal, "nominal")
    if load.real:
        costs += f" + {mark_tex(load.real, 'real')}"
    tokens = f"{_tokens(load.out)[:-1]}\\,/\\,{_tokens(load.out + load.inp)[:-1]}\\,M"
    hours = _hours(load, throughput).replace(" h", "\\,h").replace("<", "$<$")
    dot = " \\textperiodcentered{} "
    return f"{part}{dot}{tokens}{dot}{hours}{dot}{costs}"


def _tex_escape(text: str) -> str:
    for a, b in (
        ("\\", "\\textbackslash{}"),
        ("_", "\\_"),
        ("%", "\\%"),
        ("&", "\\&"),
        ("#", "\\#"),
    ):
        text = text.replace(a, b)
    return text.replace("≈", "$\\approx$")


def totals_rows(table: dict[str, Any]) -> list[tuple[str, Load, str, tuple[bool, bool]]]:
    """Finished tests, the smoke and the final options as (label, load, hours, marks).

    ``marks`` says whether the nominal and the real dollars are actual. A finished test's real
    dollars are metered; its nominal share is split from the account page's total, an
    estimate, while the two tests together are the account page itself, actual. Everything
    planned is an estimate.
    """
    out: list[tuple[str, Load, str, tuple[bool, bool]]] = []
    tests = table.get("tests", [])
    for test, load in tests:
        out.append((f"{test['title']} (done)", load, "not recorded", (False, True)))
    if tests:
        both = Load()
        for _, load in tests:
            both.out += load.out
            both.inp += load.inp
            both.nominal += load.nominal
            both.real += load.real
        out.append(("Tests 1 and 2 together (account page)", both, "not recorded", (True, True)))
    planned = (False, False)
    smoke = table["smoke_total"]
    out.append(
        (
            "Smoke test: every functional eval, one quantum arm and one control",
            smoke,
            _hours(smoke, table["smoke_throughput"]),
            planned,
        )
    )
    for scenario in table["scenarios"]:
        t = scenario["totals"]
        load = Load(t.output, t.input, scenario["usd"]["nominal"], scenario["usd"]["judge"])
        out.append((scenario["title"].split("  ", 1)[-1], load, scenario["gpu_hours"], planned))
    return out


def print_totals(table: dict[str, Any], fmt: str) -> None:
    rows = totals_rows(table)
    if fmt == "md":
        print("| Run or option | Generated | Quota | GPU time | QR server, nominal | Judge, real |")
        print("|---|---|---|---|---|---|")
        for label, load, hours, (nom_act, real_act) in rows:
            print(
                f"| {label} | {_tokens(load.out)} | {_tokens(load.out + load.inp)} | {hours} | "
                f"{mark_md(load.nominal, 'nominal', nom_act)} | "
                f"{mark_md(load.real, 'real', real_act)} |"
            )
        return
    for label, load, hours, (nom_act, real_act) in rows:
        tex_hours = hours.replace(" h", "").replace("<", "$<$").replace("-", "--")
        print(
            f"{_tex_escape(label).replace('-', '--')} & {load.out / 1e6:.3f} & "
            f"{(load.out + load.inp) / 1e6:.3f} & {tex_hours} & "
            f"{mark_tex(load.nominal, 'nominal', nom_act)} & "
            f"{mark_tex(load.real, 'real', real_act)} \\\\"
        )


def print_table(table: dict[str, Any], fmt: str) -> None:
    rows, tp, smoke_tp = table["rows"], table["throughput"], table["smoke_throughput"]
    if fmt == "json":

        def plain(load: Load) -> dict[str, float]:
            return {
                "out": load.out,
                "inp": load.inp,
                "nominal_usd": load.nominal,
                "real_usd": load.real,
            }

        print(
            json.dumps(
                {
                    "rows": [
                        r
                        | {
                            "smoke": plain(r["smoke"]),
                            "final": plain(r["final"]),
                            "tests": [t | {"load": plain(t["load"])} for t in r.get("tests", [])],
                        }
                        for r in rows
                    ],
                    "tests": [
                        {"id": test["id"], "title": test["title"], "load": plain(load)}
                        for test, load in table.get("tests", [])
                    ],
                    "smoke_total": plain(table["smoke_total"]),
                    "scenarios": [
                        {k: v for k, v in s.items() if k not in {"plans", "totals"}}
                        for s in table["scenarios"]
                    ],
                },
                indent=2,
            )
        )
        return
    if fmt == "md":
        print(
            "| Priority · score | Benchmark | Status | Tests already run (actual) | Smoke test: "
            "generated / quota tokens · GPU · cost | Final run: options · generated / "
            "quota tokens · GPU · cost | Why this priority |"
        )
        print("|---|---|---|---|---|---|---|")
        for r in rows:
            label = f"{r['class']} · {r['score']:.0f}"
            if r["role"] == "companion":
                label = f"{r['class']} (companion)"
            print(
                f"| {label} | `{r['id']}` | {r['status']} | {_tests_text(r['tests'])} | "
                f"{_cell_md(r['smoke_part'], r['smoke'], smoke_tp)} | "
                f"{_cell_md(r['final_options'], r['final'], tp)} | {r['reason']} |"
            )
        return
    for r in rows:
        label = (
            f"{r['class']}\\,(c)"
            if r["role"] == "companion"
            else f"{r['class']}\\,{r['score']:.0f}"
        )
        print(
            f"{label} & \\code{{{_tex_escape(r['id'])}}} & {_tex_escape(r['status'])} & "
            f"{_tests_text(r['tests'], tex=True)} & "
            f"{_cell_tex(r['smoke_part'], r['smoke'], smoke_tp)} & "
            f"{_cell_tex(_tex_escape(r['final_options']), r['final'], tp)} & "
            f"{_tex_escape(r['reason'])} \\\\"
        )


# ── calibrating from an unpacked run ────────────────────────────────────────


def find_run(path: Path) -> Path:
    """The run folder under ``path`` (a run folder, a study folder or an unpacked bundle)."""
    if (path / "run.json").is_file():
        return path
    found = sorted(
        p.parent for pattern in ("runs/*/run.json", "*/runs/*/run.json") for p in path.glob(pattern)
    )
    if len(found) == 1:
        return found[0]
    complete = [
        p for p in found if json.loads((p / "run.json").read_text()).get("state") == "complete"
    ]
    if len(complete) == 1:
        print(
            f"note: {len(found)} runs found; using the complete one, {complete[0].name}",
            file=sys.stderr,
        )
        return complete[0]
    raise SystemExit(f"{path}: expected one run (or one complete run), found {len(found)}")


def _time(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def calibrate(run_dir: Path) -> dict[str, Any]:
    acc: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    starts: list[datetime] = []
    ends: list[datetime] = []
    judge = {"calls": 0, "input_tokens": 0, "output_tokens": 0}
    # A reply's own duration and tokens: together the speed of one stream, whatever the
    # number of streams the run kept in flight.
    stream_seconds = stream_tokens = 0.0
    for gen in sorted(run_dir.glob("arms/*/cards/*/generations.jsonl")):
        card_id = gen.parent.name
        for line in gen.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            usage = row.get("usage") or {}
            a = acc[card_id]
            a["samples"] += 1
            a["output"] += usage.get("completion_tokens", 0)
            a["input"] += usage.get("prompt_tokens", 0)
            a["reasoning"] += usage.get("reasoning_tokens") or 0
            timing = row.get("timing") or {}
            if timing.get("started"):
                starts.append(_time(timing["started"]))
            if timing.get("finished"):
                ends.append(_time(timing["finished"]))
            if timing.get("started") and timing.get("finished"):
                took = (_time(timing["finished"]) - _time(timing["started"])).total_seconds()
                if took > 0:
                    stream_seconds += took
                    stream_tokens += usage.get("completion_tokens", 0)
        for jfile in sorted((gen.parent / "judge").glob("*.jsonl")):
            for line in jfile.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    usage = json.loads(line).get("usage") or {}
                    judge["calls"] += 1
                    judge["input_tokens"] += usage.get("prompt_tokens", 0)
                    judge["output_tokens"] += usage.get("completion_tokens", 0)
    out_total = sum(a["output"] for a in acc.values())
    in_total = sum(a["input"] for a in acc.values())
    wall = (max(ends) - min(starts)).total_seconds() / 3600 if starts and ends else 0.0
    return {
        "source_run": str(run_dir),
        "created": datetime.now().isoformat(timespec="seconds"),
        "wall_hours": round(wall, 3),
        "output_tokens": out_total,
        "input_tokens": in_total,
        "throughput_output_tokens_per_hour": round(out_total / wall) if wall else None,
        "stream_seconds": round(stream_seconds, 1),
        "stream_output_tokens": stream_tokens,
        "tokens_per_second_per_stream": (
            round(stream_tokens / stream_seconds, 2) if stream_seconds else None
        ),
        "judge": judge,
        "cards": {
            card_id: {
                "samples": int(a["samples"]),
                "output_tokens_per_sample": round(a["output"] / a["samples"], 1),
                "input_tokens_per_sample": round(a["input"] / a["samples"], 1),
                "reasoning_tokens_per_sample": round(a["reasoning"] / a["samples"], 1),
            }
            for card_id, a in sorted(acc.items())
            if a["samples"]
        },
    }


def merge_calibrations(paths: list[Path]) -> dict[str, Any] | None:
    """Several calibration files as one: per-card means pooled, the stream speed over all runs."""
    if not paths:
        return None
    merged: dict[str, Any] = {"cards": {}}
    out = wall = seconds = tokens = 0.0
    for path in paths:
        data = json.loads(path.read_text(encoding="utf-8"))
        out += data.get("output_tokens", 0)
        wall += data.get("wall_hours", 0.0)
        seconds += data.get("stream_seconds", 0.0)
        tokens += data.get("stream_output_tokens", 0.0)
        for card_id, m in data["cards"].items():
            old = merged["cards"].get(card_id)
            if old is None:
                merged["cards"][card_id] = dict(m)
                continue
            n = old["samples"] + m["samples"]
            for key in ("output_tokens_per_sample", "input_tokens_per_sample"):
                old[key] = (old[key] * old["samples"] + m[key] * m["samples"]) / n
            old["samples"] = n
    merged["throughput_output_tokens_per_hour"] = out / wall if wall else None
    merged["tokens_per_second_per_stream"] = tokens / seconds if seconds else None
    return merged


# ── command line ────────────────────────────────────────────────────────────


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--repo", type=Path, help="repository root (found automatically)")
    parser.add_argument("--priorities", type=Path, default=HERE / "priorities.yaml")
    parser.add_argument(
        "--calibration",
        type=Path,
        action="append",
        default=[],
        help="calibration.json from 'calibrate' (repeatable); replaces the estimates",
    )
    parser.add_argument("--quota-left", type=float, help="tokens left on the account")
    parser.add_argument(
        "--battery",
        type=Path,
        default=DEFAULT_BATTERY,
        help="study file whose arms and conditioning the battery is priced on in the "
        f"scenarios and tables (default: the study's own, {DEFAULT_BATTERY.name})",
    )
    parser.add_argument(
        "--max-inflight",
        type=int,
        help="the limit on requests in flight (QR_EVALS_MAX_INFLIGHT on the box); "
        "default: max_inflight of priorities.yaml",
    )
    parser.add_argument(
        "--card-bytes-per-s",
        type=float,
        help="raw bytes a card reads per second (the throughput check's record): prints card time",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    p_est = sub.add_parser("estimate", help="tokens, hours and dollars of study files")
    p_est.add_argument("studies", type=Path, nargs="+")
    sub.add_parser("scenarios", help="the final-run scenarios from priorities.yaml")
    p_pri = sub.add_parser("priorities", help="the priority table")
    p_pri.add_argument("--format", choices=["text", "md", "json"], default="text")
    p_tab = sub.add_parser(
        "table", help="every benchmark: status, smoke, final, load, cost, reason"
    )
    p_tab.add_argument("--format", choices=["md", "tex", "json"], default="md")
    p_tot = sub.add_parser(
        "totals", help="the smoke and the final options, nominal and real dollars"
    )
    p_tot.add_argument("--format", choices=["md", "tex"], default="md")
    p_cal = sub.add_parser("calibrate", help="measured tokens and throughput of a run")
    p_cal.add_argument("--run-dir", type=Path, required=True)
    p_cal.add_argument("--out", type=Path, default=Path("calibration.json"))
    args = parser.parse_args(argv)

    if args.command == "calibrate":
        run_dir = find_run(args.run_dir)
        data = calibrate(run_dir)
        args.out.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        print(
            f"wrote {args.out}: {len(data['cards'])} cards, {data['output_tokens']:,} tokens "
            f"generated in {data['wall_hours']:.2f} h"
        )
        for card_id, m in data["cards"].items():
            print(
                f"  {card_id:32} {m['samples']:6d} samples  out {m['output_tokens_per_sample']:7.1f}"
                f"  in {m['input_tokens_per_sample']:7.1f}"
            )
        return 0

    repo = find_repo(args.repo)
    cards = load_cards(repo)
    priorities = load_priorities(args.priorities)
    calibration = merge_calibrations(args.calibration)
    planning = priorities["planning"]
    if args.max_inflight is not None:
        planning["max_inflight"] = args.max_inflight
    battery = battery_base(args.battery)
    if args.command == "estimate":
        plans = [
            size_study(load_study(p), cards, priorities, calibration, p.name) for p in args.studies
        ]
        print_estimate(plans, planning, calibration, args.card_bytes_per_s)
        if args.quota_left is not None:
            need = report("all", plans, planning, calibration)["quota_tokens"]
            verdict = "fits" if need <= args.quota_left else "does NOT fit"
            print(f"\n  {verdict} in the {args.quota_left:,.0f} tokens left on the account")
    elif args.command == "scenarios":
        print_scenarios(
            scenarios(repo, cards, priorities, calibration, battery, args.card_bytes_per_s)
        )
    elif args.command == "table":
        print_table(benchmark_table(repo, cards, priorities, calibration, battery), args.format)
    elif args.command == "totals":
        print_totals(benchmark_table(repo, cards, priorities, calibration, battery), args.format)
    else:
        print_priorities(priority_rows(cards, priorities, battery), args.format)
    return 0


if __name__ == "__main__":
    sys.exit(main())


__all__ = [
    "battery_base",
    "benchmark_table",
    "calibrate",
    "guessing_paths",
    "raw_bytes_per_token",
    "find_run",
    "mark_md",
    "mark_tex",
    "priority_class",
    "score",
    "size_study",
    "schedule_rule",
    "streams_in_flight",
    "tokens_per_hour",
]
