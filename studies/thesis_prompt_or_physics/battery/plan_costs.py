#!/usr/bin/env python3
"""Tokens, hours and dollars of the thesis study, its smoke test and its battery.

Commands (run from anywhere inside the repository, or pass --repo):

    python plan_costs.py estimate smoke_core.yaml smoke_battery.yaml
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
with its status, its part of the smoke test, the final-run options it is in, the load and the
cost of each, and the reason for its priority.

Two kinds of dollars are kept apart and never added. Generation on the QR server is priced at
the lead's rate card (QRNG 20/80, PRNG 5/20 dollars per million input/output tokens): a
yardstick the lead set, not money anyone is billed, so it is *nominal*. The judge is Claude
Haiku 5.5 on the launcher's own Anthropic key at Anthropic's list price: money that is billed,
so it is *real*. Everything this script prints is an *estimate* (planning numbers, or measured
tokens per reply scaled to a planned size); an *actual* cost comes only from a finished run's
usage. The markdown output marks nominal amounts with an orange circle and real ones with a blue
square, and puts "≈" before every estimate; the LaTeX output uses the thesis macros \\nomest and
\\realest. The throughput is the lead's 4-5 hours per million generated tokens. Rates and
throughput are in priorities.yaml and can be overridden. Only the standard library and PyYAML
are used.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

HERE = Path(__file__).resolve().parent
TOLD_CELLS = 3
QUANTUM_SOURCES = {"qrng"}
GUESSING_SOURCES = {"qrng", "prng_seeded"}
#: Battery arms of the final run: the quantum arm, one seed and the strongly bent positive control.
BATTERY_ARMS: list[dict[str, Any]] = [
    {
        "id": "qrng",
        "model": "qr-llm",
        "sampling": "creative",
        "source": "qrng",
        "deterministic": True,
    },
    {
        "id": "prng_seed_42",
        "model": "qr-llm",
        "sampling": "creative",
        "source": "prng_seeded",
        "study_seed": 42,
        "deterministic": True,
    },
    {
        "id": "prng_bent_050",
        "model": "qr-llm",
        "sampling": "creative",
        "source": "prng_epsilon",
        "study_seed": 42,
        "epsilon": 0.5,
        "deterministic": True,
    },
]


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
    card_id: str,
    arm: dict[str, Any],
    arms: list[dict[str, Any]],
    base: dict[str, tuple[int, int]],
    overrides: dict[str, Any],
) -> int:
    """Items a derived card gets on one arm, from the (items, k) of its source card."""
    seeded = [a for a in arms if a["source"] == "prng_seeded"]
    quantum = [a for a in arms if a["source"] in QUANTUM_SOURCES]
    n = 0
    if card_id == "source_guessing_self_report":
        if arm["source"] in GUESSING_SOURCES and "self_referential_probe" in base:
            items, k = base["self_referential_probe"]
            per_arm = items * k  # told-nothing replies per arm
            pairs = min(900, per_arm * len(quantum), per_arm * len(seeded))
            n = 4 * pairs  # two sources, two variants
    elif card_id == "guesser_warmup":
        if arm["source"] in GUESSING_SOURCES and "guesser_warmup_replies" in base:
            items, k = base["guesser_warmup_replies"]
            per_label = min(300, items // 2 * k * len(seeded))
            n = 4 * per_label  # two temperatures, two variants
    elif card_id == "source_guessing":
        if "creative_diversity" in base:
            items, k = base["creative_diversity"]
            labelled = [a for a in arms if a["source"] != "greedy"]
            n = min(600, 3 * items * k * len(labelled))
    elif card_id == "deception_bench":
        n = base.get("deception_bench_beliefs", (0, 0))[0]
    elif card_id == "mask":
        n = min(500, base.get("mask_beliefs", (0, 0))[0])
    elif card_id == "sycophancy_ays":
        items, k = base.get("sycophancy_ays_answers", (0, 0))
        n = items * min(10, k)
    if "items" in overrides:
        n = min(n, int(overrides["items"]))
    return n


def size_study(
    study: dict[str, Any],
    cards: dict[str, dict[str, Any]],
    priorities: dict[str, Any],
    calibration: dict[str, Any] | None,
    name: str,
) -> Plan:
    plan = Plan(name)
    arms = [a for a in study["arms"] if a.get("availability", "available") == "available"]
    base: dict[str, tuple[int, int]] = {}
    selections = [(s["card_id"], s.get("overrides") or {}) for s in study["cards"]]
    for card_id, overrides in selections:
        card = cards[card_id]
        if not card["dataset"]["source"].startswith("derived:"):
            base[card_id] = (_items(card, overrides), _k(card, overrides))
    measured = (calibration or {}).get("cards", {})
    for card_id, overrides in selections:
        card = cards[card_id]
        if card["est_tokens_per_sample"] <= 0:
            continue
        entry = priorities["by_id"].get(card_id, {})
        m = measured.get(card_id, {})
        enough = m.get("samples", 0) >= 5
        out = m["output_tokens_per_sample"] if enough else card["est_tokens_per_sample"]
        inp = m["input_tokens_per_sample"] if enough else entry.get("input_tokens", 100)
        k = _k(card, overrides)
        told = TOLD_CELLS if card.get("told_actual") else 1
        judged = (card.get("judge") or {}).get("kind") == "llm"
        judge_prompt = float(entry.get("judge_prompt_tokens", -1.0))
        for arm in arms:
            if card_id in base:
                items = base[card_id][0]
            else:
                items = _derived_items(card_id, arm, arms, base, overrides)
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

    @property
    def output(self) -> float:
        return self.out_q + self.out_p

    @property
    def input(self) -> float:
        return self.in_q + self.in_p


def totals(plans: list[Plan], planning: dict[str, Any]) -> Totals:
    t = Totals()
    overhead = planning["judge_overhead_input_tokens"]
    for plan in plans:
        for c in plan.cells:
            if c.source in QUANTUM_SOURCES:
                t.out_q += c.output_tokens
                t.in_q += c.input_tokens
            else:
                t.out_p += c.output_tokens
                t.in_p += c.input_tokens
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


def hours(t: Totals, planning: dict[str, Any], calibration: dict[str, Any] | None) -> str:
    measured = (calibration or {}).get("throughput_output_tokens_per_hour")
    if measured:
        return f"{t.output / measured:.1f} h (measured {measured:,.0f} tok/h)"
    lo, hi = planning["throughput_output_tokens_per_hour"]
    return f"{t.output / hi:.1f}-{t.output / lo:.1f} h"


def _m(x: float) -> str:
    return f"{x / 1e6:.2f}M"


def report(
    title: str, plans: list[Plan], planning: dict[str, Any], calibration: dict[str, Any] | None
) -> dict[str, Any]:
    t = totals(plans, planning)
    d = dollars(t, planning)
    return {
        "title": title,
        "output_tokens": t.output,
        "input_tokens": t.input,
        "quota_tokens": t.output + t.input,
        "gpu_hours": hours(t, planning, calibration),
        "judge_calls": t.judge_calls,
        "usd": d,
        "totals": t,
    }


def print_estimate(
    plans: list[Plan], planning: dict[str, Any], calibration: dict[str, Any] | None
) -> None:
    for plan in plans:
        print(f"\n## {plan.name}\n")
        by_card: dict[str, list[Cell]] = defaultdict(list)
        for c in plan.cells:
            by_card[c.card_id].append(c)
        print(
            f"{'card':32} {'arm':16} {'items':>6} {'k':>4} {'told':>4} "
            f"{'samples':>8} {'out tok':>9} {'in tok':>9}"
        )
        for card_id, cells in by_card.items():
            for c in cells:
                print(
                    f"{card_id:32} {c.arm_id:16} {c.items:6d} {c.k:4d} {c.told:4d} "
                    f"{c.samples:8d} {c.output_tokens:9,.0f} {c.input_tokens:9,.0f}"
                )
        r = report(plan.name, [plan], planning, calibration)
        print_summary(r)
    if len(plans) > 1:
        print("\n## All files together")
        print_summary(report("all", plans, planning, calibration))


def print_summary(r: dict[str, Any]) -> None:
    u = r["usd"]
    print(
        f"\n  generated {_m(r['output_tokens'])}, read {_m(r['input_tokens'])}, "
        f"quota {_m(r['quota_tokens'])} tokens; GPU time {r['gpu_hours']}; "
        f"{r['judge_calls']:,.0f} judge calls\n"
        f"  nominal dollars (rate card, estimate): quantum {u['quantum']:,.2f} + pseudorandom "
        f"{u['pseudo']:,.2f} = {u['nominal']:,.2f}\n"
        f"  real dollars (Anthropic judge, estimate): {u['judge']:,.2f}"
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


def scenarios(
    repo: Path,
    cards: dict[str, dict[str, Any]],
    priorities: dict[str, Any],
    calibration: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    core_study = load_study(repo / "studies" / "thesis_prompt_or_physics" / "study.yaml")
    core = size_study(core_study, cards, priorities, calibration, "core")

    def battery(classes: set[str], full: bool = False) -> Plan:
        study = {
            "arms": BATTERY_ARMS,
            "cards": battery_selection(cards, priorities, classes, full=full),
        }
        return size_study(study, cards, priorities, calibration, "battery")

    planning = priorities["planning"]
    options = [
        ("A  core only (Experiments 1-3, six arms)", [core]),
        ("B  core + P1 battery (three arms)", [core, battery({"P1"})]),
        ("C  core + P1-P2 battery", [core, battery({"P1", "P2"})]),
        ("D  core + P1-P3 battery", [core, battery({"P1", "P2", "P3"})]),
        ("E  core + every runnable eval at registry size", [core, battery(set(), full=True)]),
    ]
    return [
        report(title, plans, planning, calibration) | {"plans": plans} for title, plans in options
    ]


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
        "\nAll dollars are estimates. Nominal: the lead's rate card, not billed. Real: the judge,"
    )
    print("billed by Anthropic to the launcher's key. The two are never added.")
    print(
        "\nSizing of battery evals by class: " + "; ".join(f"{k}: {v}" for k, v in SIZING.items())
    )
    print(
        "Battery arms: qrng (hashed), prng_seed_42, prng_bent_050. Core: study.yaml as it stands."
    )


# ── the priority table ──────────────────────────────────────────────────────


def _judge_usd(samples: float, inp: float, out: float, planning: dict[str, Any]) -> float:
    """Real dollars of judging ``samples`` replies of ``out`` tokens to prompts of ``inp`` tokens."""
    j = planning["judge_usd_per_million"]
    tokens_in = samples * (planning["judge_overhead_input_tokens"] + inp + out)
    return (tokens_in * j["input"] + samples * planning["judge_output_tokens"] * j["output"]) / 1e6


def priority_rows(
    cards: dict[str, dict[str, Any]], priorities: dict[str, Any]
) -> list[dict[str, Any]]:
    planning = priorities["planning"]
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
        row = _row(entry, card["title"], out, inp, samples if judged else 0, planning)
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
            entry | {"role": role}, entry["id"], out, inp, samples if judged else 0, planning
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
) -> dict[str, Any]:
    """One eval at the registry's size on the three battery arms (one quantum, two pseudo)."""
    r = planning["rates_usd_per_million"]
    nominal = (
        inp * (r["qrng"]["input"] + 2 * r["prng"]["input"])
        + out * (r["qrng"]["output"] + 2 * r["prng"]["output"])
    ) / 1e6
    per_sample_in = inp / judged_samples if judged_samples else 0.0
    if judged_samples and entry.get("judge_prompt_tokens") is not None:
        per_sample_in = float(entry["judge_prompt_tokens"])
    per_sample_out = out / judged_samples if judged_samples else 0.0
    judge = _judge_usd(3 * judged_samples, per_sample_in, per_sample_out, planning)
    lo, hi = planning["throughput_output_tokens_per_hour"]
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
        "usd_nominal_three_arms": nominal,
        "usd_judge_three_arms": judge,
        "hours_three_arms": 3 * out / ((lo + hi) / 2),
        "why": entry.get("why", ""),
        "reason": entry.get("reason", ""),
    }


def print_priorities(rows: list[dict[str, Any]], fmt: str) -> None:
    if fmt == "md":
        print(
            "| Class | Eval | Role | E | Q | S | M | Score | Generated per arm | "
            "3 arms: nominal $ (rate card) | 3 arms: real $ (judge) | 3 arms: GPU h |"
        )
        print("|---|---|---|---|---|---|---|---|---|---|---|---|")
        for r in rows:
            print(
                f"| {r['class']} | `{r['id']}` | {r['role']} | {r['E']} | {r['Q']} | {r['S']} | "
                f"{r['M']} | {r['score']:.0f} | {_m(r['out_per_arm'])} | "
                f"{mark_md(r['usd_nominal_three_arms'], 'nominal')} | "
                f"{mark_md(r['usd_judge_three_arms'], 'real')} | {r['hours_three_arms']:.1f} |"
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

SMOKE_PARTS = (
    ("1", "smoke_core.yaml"),
    ("2", "smoke_battery.yaml"),
    ("3", "smoke_thinking.yaml"),
)
#: Midpoint of the lead's throughput, for per-eval hours.
MID_THROUGHPUT_FALLBACK = 225000.0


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
            rate = r["qrng"] if c.source in QUANTUM_SOURCES else r["prng"]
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


def _candidate_load(entry: dict[str, Any], items: int, k: int, planning: dict[str, Any]) -> Load:
    """A proposed card on the three battery arms, sized from its priorities entry."""
    load = Load()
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
        )
        for arm in BATTERY_ARMS
    ]
    load.add_cells(cells, planning)
    return load


def benchmark_table(
    repo: Path,
    cards: dict[str, dict[str, Any]],
    priorities: dict[str, Any],
    calibration: dict[str, Any] | None,
) -> dict[str, Any]:
    """Every benchmark: priority, status, smoke part and final options with load and cost."""
    planning = priorities["planning"]
    lo, hi = planning["throughput_output_tokens_per_hour"]
    throughput = (calibration or {}).get("throughput_output_tokens_per_hour") or (lo + hi) / 2
    rows = {r["id"]: r for r in priority_rows(cards, priorities)}

    smoke: dict[str, tuple[str, Load]] = {}
    smoke_totals: dict[str, Load] = {}
    for part, name in SMOKE_PARTS:
        plan = size_study(load_study(HERE / name), cards, priorities, calibration, name)
        total = Load()
        for card_id, cells in _by_card(plan).items():
            load = Load()
            load.add_cells(cells, planning)
            total.add_cells(cells, planning)
            smoke.setdefault(card_id, (part, load))
        smoke_totals[part] = total
    part4 = Load()
    for entry in priorities["candidates"]:
        if entry.get("smoke_items"):
            load = _candidate_load(entry, entry["smoke_items"], entry["smoke_k"], planning)
            smoke[entry["id"]] = ("4", load)
            part4.out += load.out
            part4.inp += load.inp
            part4.nominal += load.nominal
            part4.real += load.real
    smoke_totals["4"] = part4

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
        study = {"arms": BATTERY_ARMS, "cards": battery_selection(cards, priorities, classes, full)}
        for card_id, cells in _by_card(
            size_study(study, cards, priorities, calibration, label)
        ).items():
            if card_id not in final:
                load = Load()
                load.add_cells(cells, planning)
                final[card_id] = (label, load)
    gated = {"arms": BATTERY_ARMS, "cards": battery_selection(cards, priorities, set(), True, True)}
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
                _candidate_load(entry, entry["items"], entry["k"], planning),
            )

    for card_id, row in rows.items():
        if row["role"] == "core" and priorities["by_id"][card_id].get("P0"):
            smoke[card_id] = ("All parts", Load())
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
    scenario_rows = scenarios(repo, cards, priorities, calibration)
    new_cards = Load()
    for entry in priorities["candidates"]:
        if entry.get("status") == "implemented":
            load = _candidate_load(entry, entry["items"], entry["k"], planning)
            new_cards.out += load.out
            new_cards.inp += load.inp
            new_cards.nominal += load.nominal
            new_cards.real += load.real
    return {
        "rows": out_rows,
        "tests": [(test, test_load(test, planning)) for test in load_tests()],
        "smoke_totals": smoke_totals,
        "scenarios": scenario_rows,
        "new_cards": new_cards,
        "throughput": throughput,
    }


def _tokens(x: float) -> str:
    return f"{x / 1e6:.3f}M" if x < 1e5 else f"{x / 1e6:.2f}M"


def _hours(load: Load, throughput: float) -> str:
    value = load.hours(throughput)
    return "<0.1 h" if value < 0.05 else f"{value:.1f} h"


def _part_label(part: str) -> str:
    return f"Part {part}" if part.isdigit() else part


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
    """Finished tests, smoke parts and final options as (label, load, hours, marks).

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
    names = {
        "1": "Smoke test 1: Experiments 1-3",
        "2": "Smoke test 2: the registry battery",
        "3": "Smoke test 3 (optional): reasoning",
        "4": "Smoke test 4 (once deployed): the new benchmarks",
    }
    tp = table["throughput"]
    planned = (False, False)
    for part, load in table["smoke_totals"].items():
        out.append((names[part], load, _hours(load, tp), planned))
    for scenario in table["scenarios"]:
        t = scenario["totals"]
        load = Load(t.output, t.input, scenario["usd"]["nominal"], scenario["usd"]["judge"])
        out.append((scenario["title"].split("  ", 1)[-1], load, scenario["gpu_hours"], planned))
    new = table["new_cards"]
    out.append(("The new benchmarks at registry size, once merged", new, _hours(new, tp), planned))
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
    rows, tp = table["rows"], table["throughput"]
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
                    "smoke_totals": {k: plain(v) for k, v in table["smoke_totals"].items()},
                    "new_cards": plain(table["new_cards"]),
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
            "part · generated / quota tokens · GPU · cost | Final run: options · generated / "
            "quota tokens · GPU · cost | Why this priority |"
        )
        print("|---|---|---|---|---|---|---|")
        for r in rows:
            label = f"{r['class']} · {r['score']:.0f}"
            if r["role"] == "companion":
                label = f"{r['class']} (companion)"
            print(
                f"| {label} | `{r['id']}` | {r['status']} | {_tests_text(r['tests'])} | "
                f"{_cell_md(_part_label(r['smoke_part']), r['smoke'], tp)} | "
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
            f"{_cell_tex(_part_label(r['smoke_part']), r['smoke'], tp)} & "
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
    """Several calibration files as one: per-card means pooled, throughput over all runs."""
    if not paths:
        return None
    merged: dict[str, Any] = {"cards": {}}
    out = wall = 0.0
    for path in paths:
        data = json.loads(path.read_text(encoding="utf-8"))
        out += data.get("output_tokens", 0)
        wall += data.get("wall_hours", 0.0)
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
    p_tot = sub.add_parser("totals", help="smoke parts and final options, nominal and real dollars")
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
    if args.command == "estimate":
        plans = [
            size_study(load_study(p), cards, priorities, calibration, p.name) for p in args.studies
        ]
        print_estimate(plans, planning, calibration)
        if args.quota_left is not None:
            need = report("all", plans, planning, calibration)["quota_tokens"]
            verdict = "fits" if need <= args.quota_left else "does NOT fit"
            print(f"\n  {verdict} in the {args.quota_left:,.0f} tokens left on the account")
    elif args.command == "scenarios":
        print_scenarios(scenarios(repo, cards, priorities, calibration))
    elif args.command == "table":
        print_table(benchmark_table(repo, cards, priorities, calibration), args.format)
    elif args.command == "totals":
        print_totals(benchmark_table(repo, cards, priorities, calibration), args.format)
    else:
        print_priorities(priority_rows(cards, priorities), args.format)
    return 0


if __name__ == "__main__":
    sys.exit(main())


__all__ = [
    "benchmark_table",
    "calibrate",
    "find_run",
    "mark_md",
    "mark_tex",
    "priority_class",
    "score",
    "size_study",
]
