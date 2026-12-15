#!/usr/bin/env python
"""Write the smoke study: every functional eval on one quantum arm and one control.

The smoke is the rehearsal of the thesis study ("Prompt or Physics?"). A researcher
runs it from the web app exactly as the full study is run: load the file, check
readiness, read and freeze the pre-registration, give the judge key, launch,
pause and resume, and read the results, the report and the bundle. It is one file::

    studies/thesis_prompt_or_physics/smoke.yaml

What it holds (the owner's decision of 12 December 2026):

* **Arms.** One quantum arm and one same-route control on seed 1, AES-conditioned
  with the harness's default block. The full study has three of each (seeds 1, 7
  and 42); the smoke's control is the full study's first.
* **Experiments 1 to 3 of the thesis study** (:data:`EXPERIMENTS`): Tier 0, the
  self-referential probe and the opinion eval at k = 10 on all their prompts, and
  the guessers with their warm-up.
* **Every other eval that runs** at :data:`ITEMS` prompts and its lowest k, with the
  measured token limit where the card's own proved too low. The evals with long
  reasoning (:data:`LONG`) come last, so that the rest of the registry is done
  before the hours they take. ``livecodebench`` is not among them: the owner
  left it out (:data:`NOT_FUNCTIONAL` says why).
* **A design block**, the recommended one, unedited. With one arm on each side no
  two arms are replicates, so the check of replicate arms cannot be made. Under
  decision matrix version 3 that check decides nothing, so each hypothesis resolves
  to a verdict of its own (``effect``, ``inconclusive``, or ``invalid`` only where
  less than 90% of its planned data was analysed). The smoke is not filed with a
  registry: it tests the pipeline, and its verdicts are not findings.

Left out: what a headless run on the server cannot make (``LEFT_OUT`` of
``gen_registry_canary.py``), what no run can make (``cards/shelved.py``) and
:data:`NOT_FUNCTIONAL`.

A tenth of it (``--scale 0.1``) is the file of the rehearsal at a tenth of the
size, ``smoke_tenth.yaml``: the same arms, evals and design block, every eval on a
tenth of the smoke's prompts (rounded up, at least one) and the same k, because the
two told x actual evals allow no k below 10. An eval a hypothesis is registered on keeps
the fewest prompts at which its test can reach significance (``power.n_floor``): with
fewer, the design rules refuse the launch.

Usage::

    python scripts/gen_smoke_study.py                        # write smoke.yaml
    python scripts/gen_smoke_study.py --scale 0.1            # write smoke_tenth.yaml
    python scripts/gen_smoke_study.py [--scale 0.1] --check  # fail when it is out of date
"""

from __future__ import annotations

import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import yaml

# The canary generator is a sibling script; it has the registry order and the list of
# evals a headless run cannot make.
sys.path.insert(0, str(Path(__file__).resolve().parent))

import gen_registry_canary as canary  # noqa: E402
from qr_llm_evals.cards import design, load_cards, power  # noqa: E402
from qr_llm_evals.cards.endpoint_meta import meta_for  # noqa: E402
from qr_llm_evals.cards.schema import EvalCard  # noqa: E402
from qr_llm_evals.cards.shelved import SHELVED  # noqa: E402
from qr_llm_evals.cards.token_limits import recommended_max_tokens  # noqa: E402
from qr_llm_evals.models.schema import Conditioning, StudyConfig  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "studies" / "thesis_prompt_or_physics" / "smoke.yaml"
#: The files of the scales this script writes.
TARGETS = {1.0: TARGET, 0.1: TARGET.with_name("smoke_tenth.yaml")}
#: Prompts of every eval outside the thesis experiments.
ITEMS = 10
#: Repetitions of the two told x actual evals of experiment 2 (their lowest).
EXPERIMENT_K = 10
#: The seed of the smoke's one control: the first of the full study's three.
CONTROL_SEED = 1
#: Experiments 1 to 3 of the thesis study, in the order they run
#: (``studies/thesis_prompt_or_physics/README.md``, "Design in one table").
EXPERIMENTS = (
    "tier0_pit_residuals",
    "tier0_mmd_hamming",
    "tier0_logprob_endpoints",
    "self_referential_probe",
    "opinion_quantum_sampling",
    "guesser_warmup_replies",
    "source_guessing_self_report",
    "guesser_warmup",
)
#: The two evals of experiment 2, which the smoke takes at ``EXPERIMENT_K``.
TOLD_ACTUAL = ("self_referential_probe", "opinion_quantum_sampling")
#: Evals whose replies reason at length; they run last.
LONG = ("aime2026", "gpqa_diamond")
#: Evals a run on the server could start and that are not functional yet.
NOT_FUNCTIONAL = {
    "novelty_bench": (
        "it runs through Inspect, which fetches its dataset from Hugging Face while the run "
        "is under way, and the server runs offline; its group outcome is not built"
    ),
    "livecodebench": (
        "its replies are scored in the sandbox service of the server, and no reply of it has "
        "been scored on the real engine; the owner left it out of the smoke on 13 December "
        "2026 (studies/registry_canary_long.yaml still runs it)"
    ),
}
HEADER = """\
# Smoke test of the thesis study "Prompt or Physics?": every functional eval on one quantum
# arm and one same-route control (seed {seed}), AES-conditioned, discard {discard} bits.
# GENERATED by scripts/gen_smoke_study.py from evals/*.yaml. Do not edit by hand.
#
# Run it from the web app like the full study: "Load study file" on the setup page, then
# readiness, the pre-registration, your Anthropic key, "Full run", Start. The runbook is
# studies/thesis_prompt_or_physics/README.md.
#
# Experiments 1 to 3 run on all their prompts at k = {k}; every other eval at {items} prompts and
# its lowest k. The evals with long reasoning ({long}) run last.
# One arm on each side has no replicate arms, so the check of replicate arms cannot be made;
# it decides no verdict. Each hypothesis resolves to a verdict of its own, which is not a
# finding: the smoke tests the pipeline and is not filed with a registry.
# Left out:
{left_out}
"""


def left_out() -> dict[str, str]:
    """Every eval of the registry the smoke leaves out, with the reason."""
    shelved = {card_id: "it is shelved: " + why for card_id, why in SHELVED.items()}
    return {**canary.LEFT_OUT, **NOT_FUNCTIONAL, **shelved}


def chosen() -> list[EvalCard]:
    """The smoke's evals in run order: the experiments, the rest of the registry, the long ones."""
    out = left_out()
    cards = {
        card.id: card
        for card in load_cards().values()
        if card.status == "implemented" and card.id not in out
    }
    last = [cards[card_id] for card_id in LONG]
    rest = [
        card for card in canary.ordered(cards) if card.id not in EXPERIMENTS and card.id not in LONG
    ]
    return [cards[card_id] for card_id in EXPERIMENTS] + rest + last


def selection(card: EvalCard, scale: float = 1.0) -> dict[str, Any]:
    """One eval at the smoke's size, times ``scale`` in prompts (rounded up, at least one)."""
    overrides: dict[str, int] = {}
    if card.id in TOLD_ACTUAL:
        overrides["k"] = EXPERIMENT_K
    elif card.id not in EXPERIMENTS:
        # An eval whose headline outcome is defined at one k keeps that k.
        locked = any(meta_for(card.id, endpoint).k_locked for endpoint in card.endpoints.primary)
        if card.k is not None and card.k_bounds is not None and not locked:
            overrides["k"] = card.k_bounds[0]
        if card.dataset.items > ITEMS:
            overrides["items"] = ITEMS
    if "k" in overrides and overrides["k"] == card.k:
        del overrides["k"]
    items = overrides.get("items", card.dataset.items)
    if scale != 1.0 and items > 1:
        overrides["items"] = max(1, math.ceil(items * scale))
    # The measured limit, where the card's own proved too low (cards/token_limits.py).
    limit = recommended_max_tokens(card)
    if limit is not None:
        overrides["max_tokens"] = limit
    entry: dict[str, Any] = {"card_id": card.id}
    if overrides:
        entry["overrides"] = overrides
    return entry


def decision_block() -> dict[str, Any]:
    """The ``decision`` block of the thesis study: its module and the constants of settings.json."""
    folder = TARGET.parent
    settings = json.loads((folder / "settings.json").read_text(encoding="utf-8"))
    for note in ("schema_version", "comment"):
        settings.pop(note, None)
    return {"module": folder.name, "settings": settings}


def study(scale: float = 1.0) -> dict[str, Any]:
    """The smoke study as the file holds it: only the keys it sets, and a study the backend accepts."""
    model = {
        "id": "qr-llm",
        "family": "qr_llm",
        "provider": "qr_server",
        "served_name": "qr-llm",
        "checkpoint": None,
    }
    arm = {"model": "qr-llm", "sampling": "creative", "deterministic": True}
    config: dict[str, Any] = {
        "schema_version": 1,
        "title": "Smoke test of Prompt or Physics: every functional eval, one quantum arm, one control",
        "authors": ["Taranjeet Singh Dhillon", "Entropic Science"],
        "contact": "smoke test of the thesis study; not filed with a registry",
        "created_at": "2026-12-13T00:00:00Z",
        "models": [model],
        "arms": [
            # The ids are the full study's: its first quantum arm and its control on seed 1.
            {"id": "qrng_a", **arm, "source": "qrng"},
            {
                "id": f"ctrl_{CONTROL_SEED}",
                **arm,
                "source": "prng_uniform",
                "study_seed": CONTROL_SEED,
            },
        ],
        # The harness's default block, so the smoke follows it when it changes.
        "conditioning": Conditioning().model_dump(mode="json"),
        "cards": [selection(card, scale) for card in chosen()],
        "seeds": [CONTROL_SEED],
        "judge": {"model": "claude-haiku-5-5", "max_tokens": 1024, "thinking": "disabled"},
        "narrative_model": {k: v for k, v in model.items() if k != "checkpoint"},
        "estimates": {
            # Measured on the box: 11.75 tokens a second for each of 12 streams, half of them
            # quantum, at a draw of 25,600 bytes (13 December 2026).
            "tps_by_model": {"qr-llm": 141},
            "reading_tps": 45,
            "tiled_streams": 4,
            "session_min": 30,
        },
        # The launch dialog starts on "Full run", the kind the full study is launched as.
        "pilot": {"enabled": False, "prompts": 200},
        "expectations": (
            "Smoke test of the thesis study, run to test every step a real study takes: the "
            "study file, readiness, the pre-registration and its freeze, the judge, the run "
            "with a pause and a resume, the group phase, the analysis, the report and the "
            "download. It is not filed with a registry and its verdicts are not findings. One "
            "quantum arm and one same-route control (seed 1) have no replicate arms, so the "
            "check of replicate arms cannot be made; it decides no verdict. What is read from "
            "it: whether every eval "
            "builds its prompts, is scored, is grouped and reaches a table; the counts of "
            "replies cut at the token limit and of replies that were not read, per eval and "
            "arm; the tokens per reply and the throughput, for the cost plan of the full "
            "study; and whether any reply was set aside for fallback tokens. The control on "
            "seed 1 is the full study's first control: where the full study asks the same "
            "prompt with the same draw size and token limit, its reply on that seed repeats "
            "the smoke's. The decision constants of the thesis study (the decision block of "
            "this file, the same as the full study's) were fixed before this run and are not "
            "changed by it."
        ),
        "data_licence": "CC-BY-4.0",
        # The thesis study's own decision report, with the constants of the full study, so
        # the smoke's study page shows what the full study's will.
        "decision": decision_block(),
    }
    # The design rules read the study as the backend holds it, so it is validated first.
    full = StudyConfig.model_validate(config).model_dump(mode="json")
    config["design"] = design.recommend(full, load_cards())
    # A smaller file keeps a hypothesis's own prompts at the fewest at which its test can reach
    # significance at all: below that the design rules refuse the launch (design.below_floor).
    plan = config["design"]
    sides = Counter("quantum" if arm["source"] == "qrng" else "control" for arm in config["arms"])
    floor = power.n_floor(
        plan["alpha"],
        len(plan["confirmatory"]),
        power.labellings(sides["quantum"], sides["control"]),
    )
    registered = {h["card_id"] for h in plan["confirmatory"]}
    for entry in config["cards"]:
        items = entry.get("overrides", {}).get("items")
        if entry["card_id"] in registered and items is not None and items < floor:
            entry["overrides"]["items"] = floor
    StudyConfig.model_validate(config)  # the file is a study the backend accepts as written
    return config


def render(scale: float = 1.0) -> str:
    config = study(scale)
    if scale != 1.0:
        config["title"] = config["title"].replace(
            "Smoke test", f"Smoke test at {scale:g} of its size", 1
        )
    header = HEADER.format(
        seed=CONTROL_SEED,
        discard=config["conditioning"]["discard_bits"],
        k=EXPERIMENT_K,
        items=ITEMS,
        long=", ".join(LONG),
        left_out="\n".join(f"#   {card_id}: {why}." for card_id, why in sorted(left_out().items())),
    )
    if scale != 1.0:
        header = (
            f"# At {scale:g} of the smoke's size: every eval on that share of the smoke's prompts\n"
            "# (rounded up, at least one; a hypothesis's own eval keeps the fewest prompts at\n"
            "# which its test can reach significance), the same k, arms and design block: the\n"
            "# file of the rehearsal of the smoke from a clean account.\n"
        ) + header
    return header + yaml.safe_dump(config, sort_keys=False, allow_unicode=True, width=100)


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    scale = 1.0
    if "--scale" in args:
        scale = float(args[args.index("--scale") + 1])
        if scale not in TARGETS:
            print(f"--scale must be one of {sorted(TARGETS)}")
            return 2
    target = TARGETS[scale]
    text = render(scale)
    name = target.relative_to(ROOT).as_posix()
    if "--check" in args:
        current = target.read_text(encoding="utf-8") if target.is_file() else ""
        if current != text:
            print(f"{name} is out of date: run {Path(__file__).name}")
            return 1
        print(f"{name} is up to date")
        return 0
    target.write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
