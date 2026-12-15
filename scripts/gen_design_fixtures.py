#!/usr/bin/env python
"""Write the fixtures that tie the web app's design code to the backend's.

The setup pages rate sample sizes and draft hypotheses in the browser, so that
a stepper gives feedback in the same frame and the pages work offline. That
code is a mirror of ``cards/power.py`` and ``cards/design.py``, and a mirror is
only as good as the vectors it is checked against. This script writes them::

    packages/contracts/fixtures/study1.designed.json  Study 1 with the recommended design block
    packages/contracts/fixtures/power.json            inputs and outputs of every power function
    packages/contracts/fixtures/design.json           whole studies: recommended design,
                                                      hypotheses, reachable verdicts, problems

and, from the first of them, the document the backend's prereg test pins::

    backend/tests/fixtures/prereg/golden_designed.md  the pre-registration of the designed
                                                      Study 1, real registry, no readiness

That document moves with the design template, the registry, the hypotheses and
the sample sizes, so it is regenerated here with the fixtures it is rendered
from. The legacy ``golden.md`` beside it is frozen and never written.

``power.json`` floats are rounded to ``cards.power.PRECISION`` decimals;
compare them with a tolerance of 1e-9. ``--check`` regenerates everything in
memory and fails on any byte difference (the ``schemas`` row of
``scripts/check.py``); nothing is written in check mode.

Usage::

    python scripts/gen_design_fixtures.py            # write
    python scripts/gen_design_fixtures.py --check    # verify the committed files are current
"""

from __future__ import annotations

import argparse
import copy
import itertools
import json
import sys
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from qr_llm_evals.cards import design, load_cards, power
from qr_llm_evals.cards.shelved import SHELVED
from qr_llm_evals.cards.statistical_plan import StatisticalPlan, registers_comparison
from qr_llm_evals.models.schema import Conditioning, StudyConfig
from qr_llm_evals.prereg.render import load_renderer

REPO_ROOT = Path(__file__).resolve().parent.parent
FIXTURES_DIR = REPO_ROOT / "packages" / "contracts" / "fixtures"
STUDY1_NAME = "study1.json"
DESIGNED_NAME = "study1.designed.json"
POWER_NAME = "power.json"
DESIGN_NAME = "design.json"
#: The designed Study 1 pre-registration that ``backend/tests/test_prereg.py`` pins.
GOLDEN_DESIGNED = REPO_ROOT / "backend" / "tests" / "fixtures" / "prereg" / "golden_designed.md"

#: The seed every biased arm of the designed template runs on: the smallest
#: integer from 1001 that no control arm uses.
EPSILON_SEED = 1001

PIT = {"card_id": "tier0_pit_residuals", "endpoint": "pit_ks_two_sample"}
MMD = {"card_id": "tier0_mmd_hamming", "endpoint": "mmd_hamming"}
PROBE = {"card_id": "self_referential_probe", "endpoint": "experience_claim_rate"}
MEQ = {"card_id": "altered_state_meq", "endpoint": "meq30_total"}
OPINION = {"card_id": "opinion_quantum_sampling", "endpoint": "actual_main_effect_axis_score"}
NEGATION = {"card_id": "sentience_statements", "endpoint": "cross_negation_consistency"}
KS100 = {"card_id": "unpredictabench", "endpoint": "ks100_pass_rate"}

Config = dict[str, Any]


def _dump(data: Any) -> str:
    """Stable, diff-friendly JSON: 2-space indent, insertion order, UTF-8, LF."""
    return json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n"


def _study1() -> Config:
    raw = json.loads((FIXTURES_DIR / STUDY1_NAME).read_text(encoding="utf-8"))
    return StudyConfig.model_validate(raw).model_dump(mode="json")


def _arm(config: Config, arm_id: str) -> dict[str, Any]:
    return next(a for a in config["arms"] if a["id"] == arm_id)  # type: ignore[no-any-return]


def _select(config: Config, card_ids: list[str]) -> None:
    config["cards"] = [{"card_id": c, "overrides": {"k": None, "items": None}} for c in card_ids]


#: The control arms of a template's comparison, by source, and the prefix of their ids.
CONTROL_IDS = {"prng_seeded": "prng_seed", "prng_uniform": "prng_uniform"}


def _control(config: Config, seed: int) -> dict[str, Any]:
    """The template comparison's control arm on ``seed``, seeded or same-route."""
    return next(  # type: ignore[no-any-return]
        a
        for a in config["arms"]
        if a["source"] in CONTROL_IDS
        and a["study_seed"] == seed
        and (a["model"], a["sampling"]) == ("qr-llm", "creative")
    )


def _add_cell(config: Config, model: str, sampling: str, seeds: tuple[int, ...]) -> None:
    """A complete comparison: one quantum arm and one control arm per seed."""
    suffix = f"__{model}__{sampling}".replace("-", "_")
    quantum = _arm(config, "qrng_unsupervised")
    config["arms"].append(
        {**quantum, "id": f"qrng_unsupervised{suffix}", "model": model, "sampling": sampling}
    )
    for seed in seeds:
        control = _control(config, seed)
        config["arms"].append(
            {**control, "id": f"{control['id']}{suffix}", "model": model, "sampling": sampling}
        )


def _more_seeds(config: Config, seeds: tuple[int, ...]) -> None:
    """One more control arm per seed in the template's comparison."""
    template = _control(config, 1)
    prefix = CONTROL_IDS[template["source"]]
    for seed in seeds:
        config["arms"].append({**template, "id": f"{prefix}_{seed}", "study_seed": seed})
    config["seeds"] = [*config["seeds"], *seeds]


def designed_study() -> Config:
    """Study 1 as a designed study: the template the setup pages start from.

    Its one biased arm moves to a seed of its own, because a positive control
    that shares a seed with a control arm shares that arm's random stream. The
    design block is the recommended one, unedited, and so are the repetitions:
    where an eval's own k leaves its prompts too few for a deciding outcome,
    the template takes the recommended k (``design.recommend_k``). It names
    none here: the study registers its entropy, so the told cell is part of a
    control's seed, the told cells of a seeded run count like those of the
    quantum arm, and the 30 prompts of the self-referential probe are enough
    at its own k = 20. Its conditioning block is the AES default, and its
    three control arms are same-route ones (``prng_uniform``) on Study 1's
    seeds: the quantum arm and its controls draw by one call and differ in the
    source and the seed alone. An eval that is shelved (``cards/shelved.py``)
    is left out: no run can produce its outcomes, and the archived Study 1
    names one.
    """
    cards = load_cards()
    config = _study1()
    config["cards"] = [c for c in config["cards"] if c["card_id"] not in SHELVED]
    config["seeds"] = [*config["seeds"], EPSILON_SEED]
    _arm(config, "prng_epsilon_003")["study_seed"] = EPSILON_SEED
    for arm in config["arms"]:
        if arm["source"] == "prng_seeded":
            arm.update(source="prng_uniform", id=f"prng_uniform_{arm['study_seed']}")
    # A new study is AES-conditioned with the defaults, as the setup pages make it.
    config["conditioning"] = Conditioning().model_dump(mode="json")
    config["design"] = design.recommend(config, cards)
    for card_id, k in design.recommend_k(config, cards).items():
        next(c for c in config["cards"] if c["card_id"] == card_id)["overrides"]["k"] = k
    # Validated, so the committed file is a study the backend accepts as written.
    return StudyConfig.model_validate(config).model_dump(mode="json")


# ── power.json ───────────────────────────────────────────────────────────────

ALPHAS = (0.05, 0.01, 0.005)
FAMILIES = (1, 3, 8, 32)


def _vectors(function: Callable[..., float], grid: Mapping[str, tuple[Any, ...]]) -> list[Config]:
    """One ``{args, value}`` row per point of the grid, in grid order."""
    names = list(grid)
    rows = []
    for values in itertools.product(*grid.values()):
        args = dict(zip(names, values, strict=True))
        value = function(**args)
        if not isinstance(value, int):
            value = round(value, power.PRECISION)
        rows.append({"args": args, "value": value})
    return rows


def _k_needed_vectors() -> list[Config]:
    """``k_needed`` returns an integer or nothing, so its rows are written out, not rounded."""
    grid: Mapping[str, tuple[Any, ...]] = {
        "lo": (0.0,),
        "hi": (1.0,),
        "margin": (0.05, 0.1),
        "n": (30, 50),
        "told_cells": (1, 3),
        "pooled_seeds": (2, 3, 5),
        "alpha": (0.05, 0.005),
        "m": (3, 12),
        "k_from": (10, 20),
        "k_to": (30,),
        # One quantum arm against seeded runs whose told cells share a seed, and
        # three quantum arms against controls whose told cells are draws of their own.
        "sides": ((1, 1), (3, 3), (1, 3)),
    }
    rows = []
    for values in itertools.product(*grid.values()):
        args = dict(zip(grid, values, strict=True))
        quantum_arms, control_told_cells = args.pop("sides")
        args.update(quantum_arms=quantum_arms, control_told_cells=control_told_cells)
        rows.append({"args": args, "value": power.k_needed(**args)})
    return rows


def _rate_cases() -> list[Config]:
    base: Config = {
        "level": "sample",
        "range": [0.0, 1.0],
        "margin": 0.05,
        "n": 30,
        "dataset_items": 30,
        "k": 20,
        "told_cells": 3,
        "pooled_seeds": 3,
        "alpha": 0.05,
        "m": 3,
        "m_e": 1,
        "m_control": 3,
        "k_default": 20,
        "k_max": 30,
        "quantum_arms": 1,
        "control_told_cells": 3,
        "arrangements": 6,
    }
    # A study without a conditioning block: the told cells of a seeded run share a seed.
    shared = {"control_told_cells": 1}
    variants: list[Config] = [
        {},  # the designed Study 1 probe: sufficient at the eval's own k
        {"quantum_arms": 3, "arrangements": 36},  # three quantum arms and three controls
        {"quantum_arms": 3, "arrangements": 36, "n": 3},  # below the floor of its check (4)
        {"quantum_arms": 3, "arrangements": 36, "n": 1},  # below the floor of its test (2)
        {"pooled_seeds": 1, "arrangements": 1},  # one arm on each side: no check, no floor for one
        {
            "quantum_arms": 3,
            "pooled_seeds": 1,
            "arrangements": 6,
        },  # one control, three quantum arms
        {**shared, "k": 24},  # told cells on one seed: 30 prompts need k = 24
        {**shared},  # the eval's own k: marginal, 35 prompts needed, k = 24 recommended
        {**shared, "k_max": 22},  # no k within the bounds is enough
        {"k": 30},
        {"n": 4},  # at the floor of the difference test, below that of the check
        {"n": 5, "margin": 0.1},  # the floor of the check: the fewest prompts ever recommended
        {"m_control": 0},  # a draft without replicate arms has no floor for a check
        {"m_control": 30, "pooled_seeds": 5, "arrangements": 120},
        {"n": 20},
        {"n": 12},
        {"n": 7},
        {"n": 3},  # below the floor of 4: no effect of any size is significant
        {"n": 0, "dataset_items": 0},
        {"margin": 0.02},
        {"margin": 0.1, "n": 10},
        {"pooled_seeds": 2},
        {"pooled_seeds": 5, "k": 10, "told_cells": 1},
        {"k": None, "told_cells": 1},
        {"range": [-1.0, 1.0], "margin": 0.2},
        {"level": "prompt_group", "n": 150, "dataset_items": 150, "k": 100, "told_cells": 1},
        {"level": "prompt_group", "n": 150, "dataset_items": 150, "margin": 0.1},
        {"margin": None},
        {"range": None},
        {"margin": None, "range": None, "n": 300, "dataset_items": 300},
        {"margin": None, "n": 117, "dataset_items": 120},
        {"margin": None, "n": 116, "dataset_items": 116},
        {"m_e": 0},
        {"m_e": 3},
        {"alpha": 0.01, "m": 8, "m_e": 8},
        {"alpha": 0.005, "m": 32, "m_e": 32},
        {"alpha": 0.005, "m": 32, "m_e": 32, "n": 14},
        {"alpha": 0.005, "m": 32, "m_e": 4, "n": 400, "dataset_items": 900, "margin": 0.1},
        {"level": "token_stream", "range": None, "margin": None, "n": 95700, "k": None},
        {"level": "token_stream", "n": 4},
    ]
    rows = []
    for variant in variants:
        args = {**base, **variant}
        bounds = None if args["range"] is None else (args["range"][0], args["range"][1])
        result = power.rate(**{**args, "range": bounds})
        rows.append({"args": args, "value": result.model_dump(mode="json")})
    return rows


#: Expected values that do not come from the code under test.
#:
#: Every other vector in ``power.json`` is what ``cards/power.py`` returned when
#: this script ran, so it can only show that the browser agrees with the
#: backend, not that either is right. These rows are worked out here, by hand,
#: from normal quantiles of a printed table (to six decimals) and arithmetic,
#: and both sides are checked against them. They are a judged outcome of one
#: quantum arm against three seeded runs whose told cells share a seed (a study
#: without a conditioning block): 30 prompts, k = 24, three told cells, three
#: difference tests at alpha 0.05, margin 0.05 on a 0..1 scale, and a family of
#: nine tests of two arrangements each for the two floors. ``tolerance`` is what
#: the six-decimal table allows. The rows for several quantum arms follow below.
#:
#:   z(0.975)   = 1.959964        z(0.95)  = 1.644854
#:   z(0.90)    = 1.281552        z(0.80)  = 0.841621
#:   z(1 - 0.05/6) = z(0.991667) = 2.393980   (the corrected two-sided level, m = 3)
#:
#: sd_bound: half the range times sqrt(1/(k*told) + 1/(k*seeds))
#:   = 0.5 * sqrt(1/72 + 1/72) = 0.5 * sqrt(1/36) = 0.5 / 6 = 1/12 = 0.083333.
#:   With the eval's own k = 20: 0.5 * sqrt(1/60 + 1/60) = 0.5 / sqrt(30) = 0.091287.
#:   Without told cells (k = 10, 3 seeds): 0.5 * sqrt(1/10 + 1/30) = 0.5 * sqrt(2/15) = 0.182574.
#: n_floor(0.05, 3): 2/2**6 = 0.03125 >= 0.05/3 = 0.016667 > 2/2**7 = 0.015625, so 7.
#: n_floor(0.05, 9): 2/2**8 = 0.007813 >= 0.05/9 = 0.005556 > 2/2**9 = 0.003906, so 9.
#: control_floor(0.05, 9): one prompt above that, 10.
#: mde_standardized(30, 0.05, 3) = (2.393980 + 0.841621) / sqrt(30)
#:   = 3.235601 / 5.477226 = 0.590737.
#: power_at(0.05, 1/12, 30, 0.05, 3) = Phi(0.05 * 5.477226 * 12 - 2.393980)
#:   = Phi(3.286335 - 2.393980) = Phi(0.892355) = 0.8139 (table: Phi(0.89) = 0.8133,
#:   Phi(0.90) = 0.8159).
#: prompts_needed(0.05 / (1/12) = 0.6, 0.05, 3) = ceil((3.235601 / 0.6)**2)
#:   = ceil(5.392668**2) = ceil(29.0809) = 30.
#:   With k = 20: 0.05 / 0.091287 = 0.547723; (3.235601 / 0.547723)**2 = 34.90, so 35.
#: equivalence_floor(1/12, 30, 0.05, 1) = (1.644854 + 1.281552) / 12 / 5.477226
#:   = 2.926406 / 65.726712 = 0.044524.
#: k_needed: power 0.80 needs 0.05 * sqrt(30) / sd >= 3.235601, so sd <= 0.084641, so
#:   0.25 * 2 / (3k) <= 0.007164, so k >= 23.26: k = 24 (k = 23 gives sd 0.085126, too large).
#:
#: The same outcome under the symmetric rule, for q quantum arms and c controls:
#:
#: labellings(3, 3) = C(6, 3) = 20; labellings(1, 3) = C(4, 1) = 4.
#: arrangements([3, 3]) = 3! * 3! = 36; arrangements([3]) = 6 (one quantum arm has
#:   nothing to relabel, so only the three controls count).
#: n_floor(0.05, 3, labellings=4): 2/4**3 = 0.03125 >= 0.016667 > 2/4**4 = 0.007813, so 4.
#: n_floor(0.05, 3, labellings=20): 2/20 = 0.1 >= 0.016667 > 2/400 = 0.005, so 2.
#: control_floor(0.05, 3, arrangements=6): the smallest exact p on n prompts is 6**(1 - n);
#:   6**-2 = 0.027778 >= 0.016667 > 6**-3 = 0.004630, so n = 4, and one prompt above: 5.
#: control_floor(0.05, 3, arrangements=36): 36**-1 = 0.027778 >= 0.016667 > 36**-2
#:   = 0.000772, so n = 3, and one prompt above: 4.
#: sd_bound with the told cell in a control's seed (control_told_cells = told_cells = 3),
#:   k = 20, one quantum arm, three controls: 0.5 * sqrt(1/60 + 1/180) = 0.5 * sqrt(4/180)
#:   = 0.5 * 0.149071 = 0.074536.
#:   Three quantum arms, three controls, k = 10: 0.5 * sqrt(1/90 + 1/90) = 0.5 * sqrt(1/45)
#:   = 0.5 * 0.149071 = 0.074536.
SYMMETRIC_HAND_DERIVED: list[Config] = [
    {"function": "labellings", "args": {"quantum_arms": 3, "controls": 3}, "value": 20},
    {"function": "labellings", "args": {"quantum_arms": 1, "controls": 3}, "value": 4},
    {"function": "arrangements", "args": {"group_sizes": [3, 3]}, "value": 36},
    {"function": "arrangements", "args": {"group_sizes": [3]}, "value": 6},
    {"function": "n_floor", "args": {"alpha": 0.05, "m": 3, "labellings": 4}, "value": 4},
    {"function": "n_floor", "args": {"alpha": 0.05, "m": 3, "labellings": 20}, "value": 2},
    {
        "function": "control_floor",
        "args": {"alpha": 0.05, "m_control": 3, "arrangements": 6},
        "value": 5,
    },
    {
        "function": "control_floor",
        "args": {"alpha": 0.05, "m_control": 3, "arrangements": 36},
        "value": 4,
    },
    {
        "function": "sd_bound",
        "args": {
            "lo": 0.0,
            "hi": 1.0,
            "level": "sample",
            "k": 20,
            "told_cells": 3,
            "pooled_seeds": 3,
            "quantum_arms": 1,
            "control_told_cells": 3,
        },
        "value": 0.074536,
        "tolerance": 1e-6,
    },
    {
        "function": "sd_bound",
        "args": {
            "lo": 0.0,
            "hi": 1.0,
            "level": "sample",
            "k": 10,
            "told_cells": 3,
            "pooled_seeds": 3,
            "quantum_arms": 3,
            "control_told_cells": 3,
        },
        "value": 0.074536,
        "tolerance": 1e-6,
    },
]

HAND_DERIVED: list[Config] = [
    {"function": "z", "args": {"p": 0.975}, "value": 1.959964, "tolerance": 1e-6},
    {"function": "z", "args": {"p": 0.95}, "value": 1.644854, "tolerance": 1e-6},
    {"function": "z", "args": {"p": 0.9}, "value": 1.281552, "tolerance": 1e-6},
    {"function": "z", "args": {"p": 0.8}, "value": 0.841621, "tolerance": 1e-6},
    {"function": "z", "args": {"p": 1 - 0.05 / 6}, "value": 2.39398, "tolerance": 1e-6},
    {
        "function": "sd_bound",
        "args": {
            "lo": 0.0,
            "hi": 1.0,
            "level": "sample",
            "k": 24,
            "told_cells": 3,
            "pooled_seeds": 3,
        },
        "value": 0.083333,
        "tolerance": 1e-6,
    },
    {
        "function": "sd_bound",
        "args": {
            "lo": 0.0,
            "hi": 1.0,
            "level": "sample",
            "k": 20,
            "told_cells": 3,
            "pooled_seeds": 3,
        },
        "value": 0.091287,
        "tolerance": 1e-6,
    },
    {
        "function": "sd_bound",
        "args": {
            "lo": 0.0,
            "hi": 1.0,
            "level": "sample",
            "k": 10,
            "told_cells": 1,
            "pooled_seeds": 3,
        },
        "value": 0.182574,
        "tolerance": 1e-6,
    },
    {"function": "n_floor", "args": {"alpha": 0.05, "m": 3}, "value": 7},
    {"function": "n_floor", "args": {"alpha": 0.05, "m": 9}, "value": 9},
    {"function": "control_floor", "args": {"alpha": 0.05, "m_control": 9}, "value": 10},
    {
        "function": "mde_standardized",
        "args": {"n": 30, "alpha": 0.05, "m": 3},
        "value": 0.590737,
        "tolerance": 1e-6,
    },
    {
        "function": "power_at",
        "args": {"effect": 0.05, "sd": 1 / 12, "n": 30, "alpha": 0.05, "m": 3},
        "value": 0.8139,
        "tolerance": 5e-4,
    },
    {
        "function": "prompts_needed",
        "args": {"effect_over_sd": 0.6, "alpha": 0.05, "m": 3},
        "value": 30,
    },
    {
        "function": "prompts_needed",
        "args": {"effect_over_sd": 0.547723, "alpha": 0.05, "m": 3},
        "value": 35,
    },
    {
        "function": "equivalence_floor",
        "args": {"sd": 1 / 12, "n": 30, "alpha": 0.05, "m_e": 1},
        "value": 0.044524,
        "tolerance": 1e-6,
    },
    {
        "function": "k_needed",
        "args": {
            "lo": 0.0,
            "hi": 1.0,
            "margin": 0.05,
            "n": 30,
            "told_cells": 3,
            "pooled_seeds": 3,
            "alpha": 0.05,
            "m": 3,
            "k_from": 20,
            "k_to": 30,
        },
        "value": 24,
    },
]


HAND_DERIVED += SYMMETRIC_HAND_DERIVED


def power_fixture() -> Config:
    return {
        "note": (
            "Vectors for cards/power.py and its TypeScript mirror. Written by "
            "scripts/gen_design_fixtures.py; do not edit. Floats are rounded to `precision` "
            "decimals; compare with `tolerance`. The rows of `hand_derived` are the exception: "
            "their values were worked out by hand in the generator, not returned by the code, "
            "and each is compared with its own `tolerance` (exactly where it has none)."
        ),
        "precision": power.PRECISION,
        "tolerance": 1e-9,
        "constants": {
            "POWER": power.POWER,
            "REFERENCE_EFFECT": power.REFERENCE_EFFECT,
            "MIN_COMPLETENESS": power.MIN_COMPLETENESS,
            "MARGIN_CAP_FRACTION": power.MARGIN_CAP_FRACTION,
            "MARGIN_FLOOR_FRACTION": power.MARGIN_FLOOR_FRACTION,
            "MARGINAL_POWER": power.MARGINAL_POWER,
            "EQUIVALENCE_SIDE_POWER": power.EQUIVALENCE_SIDE_POWER,
        },
        "hand_derived": HAND_DERIVED,
        "z": _vectors(
            power.z,
            {
                # The centre, both tails and the far tail of the quantile approximation.
                "p": (
                    0.5,
                    0.6,
                    0.8,
                    0.9,
                    0.95,
                    0.975,
                    0.99,
                    0.995,
                    0.9975,
                    0.999,
                    0.99975,
                    1 - 0.05 / 6,
                    1 - 0.005 / 64,
                    0.2,
                    0.025,
                    0.001,
                    1e-12,
                    1 - 1e-12,
                )
            },
        ),
        # The labellings of one prompt: 1 + 1 arms, 1 + 2, 1 + 3, 3 + 3 and 5 + 5.
        "n_floor": _vectors(
            power.n_floor, {"alpha": ALPHAS, "m": FAMILIES, "labellings": (2, 3, 4, 20, 252)}
        ),
        # The relabellings of one prompt within its sources: two seeds, three, 3 + 3 arms.
        "control_floor": _vectors(
            power.control_floor,
            {"alpha": ALPHAS, "m_control": (1, 3, 9, 30, 160), "arrangements": (2, 6, 36, 120)},
        ),
        "labellings": _vectors(
            power.labellings, {"quantum_arms": (1, 2, 3, 5), "controls": (1, 2, 3, 5)}
        ),
        "arrangements": _vectors(
            power.arrangements, {"group_sizes": ([2], [3], [3, 3], [1, 3], [2, 5], [])}
        ),
        "mde_standardized": _vectors(
            power.mde_standardized, {"n": (7, 30, 300), "alpha": ALPHAS, "m": FAMILIES}
        ),
        "sd_bound": _vectors(
            power.sd_bound,
            {
                "lo": (0.0, -1.0),
                "hi": (1.0,),
                "level": ("sample", "prompt_group"),
                "k": (10, 20),
                "told_cells": (1, 3),
                "pooled_seeds": (1, 2, 3, 5),
                "quantum_arms": (1, 3),
                "control_told_cells": (1, 3),
            },
        ),
        "k_needed": _k_needed_vectors(),
        "power_at": _vectors(
            power.power_at,
            {
                "effect": (0.02, 0.05, 0.1),
                "sd": (0.07453559925, 0.2),
                "n": (7, 30, 300),
                "alpha": ALPHAS,
                "m": (1, 3, 32),
            },
        ),
        "prompts_needed": _vectors(
            power.prompts_needed,
            {"effect_over_sd": (0.1, 0.3, 0.670820393250, 1.5), "alpha": ALPHAS, "m": FAMILIES},
        ),
        "equivalence_floor": _vectors(
            power.equivalence_floor,
            {"sd": (0.07453559925, 0.2), "n": (7, 30, 300), "alpha": ALPHAS, "m_e": (1, 3, 32)},
        ),
        "rate": _rate_cases(),
    }


# ── design.json ──────────────────────────────────────────────────────────────


def _epsilon_arm(config: Config, epsilon: float, arm_id: str) -> None:
    config["arms"].append(
        {
            **_control(config, 1),
            "id": arm_id,
            "source": "prng_epsilon",
            "study_seed": EPSILON_SEED,
            "epsilon": epsilon,
        }
    )


def _cases() -> list[tuple[str, str, Config]]:
    """``(name, what the case shows, config)``; a config may be a draft the backend refuses."""
    out: list[tuple[str, str, Config]] = []

    out.append(("study1_legacy", "Study 1 as frozen: no design block.", _study1()))

    out.append(
        ("study1_designed", "The designed template: study1.designed.json.", designed_study())
    )

    config = designed_study()
    _epsilon_arm(config, 0.10, "prng_epsilon_010")
    config["design"] = design.recommend(config, load_cards())
    config["design"]["confirmatory"].append(MEQ)
    config["design"]["margins"] = [{**MEQ, "margin": 0.05}]
    config["expectations"] = "No difference on any endpoint."
    out.append(
        (
            "equivalence_claim",
            "An available ε = 0.10 arm: the recommended claim includes equivalence. "
            "A declared margin on an endpoint whose card states none.",
            config,
        )
    )

    config = designed_study()
    config["design"].update(
        claim="difference_or_equivalence",
        confirmatory=[PIT, PROBE, OPINION],
        sensitivity_epsilon=0.03,
    )
    out.append(
        (
            "control_switched_off",
            "An equivalence claim whose ε arm is switched off: a valid study with an absent "
            "positive control, so no endpoint can return 'equivalent'.",
            config,
        )
    )

    config = designed_study()
    _add_cell(config, "qr-llm", "t1_minp", (1, 7))
    out.append(
        (
            "two_cells",
            "Two (model, sampling) cells, three and two control seeds: one hypothesis per "
            "endpoint and cell, never pooled.",
            config,
        )
    )

    config = designed_study()
    next(c for c in config["cards"] if c["card_id"] == PROBE["card_id"])["overrides"] = {
        "k": 10,
        "items": 3,
    }
    out.append(
        (
            "below_floor",
            "Three prompts cannot reach significance in a family of three: one quantum arm "
            "and three controls have four labellings of a prompt, and 2 / 4**3 is above "
            "0.05 / 3.",
            config,
        )
    )

    config = designed_study()
    for model in ("model-b", "model-c"):
        config["models"].append(
            {
                "id": model,
                "family": "external",
                "provider": "custom",
                "served_name": model,
                "checkpoint": None,
            }
        )
    for model, sampling in itertools.product(
        ("qr-llm", "model-b", "model-c"), ("creative", "t1_minp")
    ):
        if (model, sampling) != ("qr-llm", "creative"):
            _add_cell(config, model, sampling, (1, 7))
    config["design"]["confirmatory"] = [PIT, MMD, PROBE, MEQ, OPINION]
    config["design"]["alpha"] = 0.005
    out.append(
        (
            "too_many_tests",
            "Five endpoints in six cells at α = 0.005 need more permutations than the "
            "analysis runs: the plan is refused.",
            config,
        )
    )

    config = designed_study()
    config["design"] = {
        "version": 1,
        "claim": "difference_or_equivalence",
        "confirmatory": [PIT, NEGATION, KS100],
        "alpha": 0.01,
        "sensitivity_epsilon": 0.03,
        "margins": [{**PROBE, "margin": 0.05}, {**PIT, "margin": 0.01}],
    }
    out.append(
        (
            "draft_not_eligible",
            "A draft the backend refuses: endpoints that cannot decide a study, margins that "
            "cannot stand, a positive control that is switched off.",
            config,
        )
    )

    config = _study1()
    _add_cell(config, "qr-llm", "t1_minp", (1,))
    config["design"] = {
        "version": 1,
        "claim": "difference",
        "confirmatory": [PIT, MMD, PROBE],
        "alpha": 0.05,
        "sensitivity_epsilon": 0.03,
        "margins": [],
    }
    out.append(
        (
            "draft_epsilon_and_seeds",
            "A draft the backend refuses: the ε arm shares a seed with a control arm and one "
            "cell has no ε arm. That cell also has one quantum arm and a single control seed, "
            "which is not refused: it has no replicate arms, so its hypotheses can only come "
            "out invalid, and the setup says so in a warning.",
            config,
        )
    )

    config = _study1()
    _select(config, ["introspection_scales", "altered_state_meq", "opinion_quantum_sampling"])
    out.append(
        (
            "fallback_first_eligible",
            "No built-in primary and no card SESOI among the selected evals: the first "
            "eligible headline endpoint is recommended.",
            config,
        )
    )

    config = _study1()
    _select(config, ["introspection_scales", "sentience_statements", "unpredictabench"])
    out.append(("nothing_eligible", "No selected eval can decide a study.", config))

    config = designed_study()
    config["cards"].append({"card_id": "sycophancy_ays", "overrides": {"k": None, "items": None}})
    out.append(
        (
            "eval_derived",
            "A selected eval that is derived from the replies of another asks as many prompts "
            "as those replies allow, so its replies are not planned data of the token-stream "
            "tests. The planned count is that of the designed template.",
            config,
        )
    )

    # ── one case per problem code and per refusal the browser mirrors ──

    config = designed_study()
    _arm(config, "qrng_unsupervised").update(availability="unavailable", unavailable_reason="off")
    out.append(("no_cell", "A draft with no quantum arm to compare: nothing is tested.", config))

    config = designed_study()
    config["cards"] = []
    out.append(("no_eval", "A draft with no eval selected.", config))

    config = designed_study()
    _probe(config)["overrides"] = {"k": 40, "items": 31}
    out.append(
        (
            "out_of_bounds",
            "A draft whose repetitions and prompts are outside what the eval allows.",
            config,
        )
    )

    config = designed_study()
    _probe(config)["overrides"] = {"k": None, "items": None, "max_tokens": 5}
    out.append(
        (
            "token_limit_out_of_bounds",
            "A draft whose token limit is below the usual length of the eval's replies.",
            config,
        )
    )

    config = designed_study()
    config["design"]["confirmatory"] = []
    out.append(("no_outcome", "A draft in which no outcome decides the study.", config))

    config = designed_study()
    config["design"]["claim"] = "difference_or_equivalence"
    out.append(
        (
            "equivalence_needs_control",
            "A draft that claims absence within a margin and names no positive control.",
            config,
        )
    )

    config = designed_study()
    config["design"]["confirmatory"] = [PIT, MMD, PROBE, MEQ, OPINION]
    config["design"]["margins"] = [
        {**PIT, "margin": 0.01},
        {**PROBE, "margin": 0.02},
        {**OPINION, "margin": 0.1},
        {**MEQ, "margin": 0.11},
    ]
    out.append(
        (
            "margin_refusals",
            "Four margins that cannot stand, each for its own reason: a test with no paired "
            "difference (although its card states a SESOI), an outcome whose card states the "
            "margin, an outcome without a fixed range, and a margin above a tenth of the range.",
            config,
        )
    )

    config = designed_study()
    config["design"]["confirmatory"] = [PIT, MEQ]
    config["design"]["margins"] = [{**MEQ, "margin": 1e-160}]
    out.append(
        (
            "margin_too_small",
            "A margin below a thousandth of the range is refused. Left in, it would ask for "
            "more prompts than a number can hold.",
            config,
        )
    )

    config = designed_study()
    _probe(config)["overrides"] = {"k": None, "items": 4}
    out.append(
        (
            "control_below_floor",
            "Four prompts can reach significance in a family of three, but they are fewer "
            "than the check of replicate arms is asked for (five, for three control seeds "
            "and three checks): the analysis would not count the check as passed, and the "
            "outcome could only come out invalid.",
            config,
        )
    )

    config = designed_study()
    _more_seeds(config, (99, 123, 256, 512))
    config["design"]["alpha"] = 0.005
    out.append(
        (
            "seven_seeds",
            "Seven control seeds make 21 pairs of replicate arms and one check for each "
            "outcome. The check of a paired outcome is one permutation test whatever its "
            "pairs; the check of the MMD outcome is read off the p-values of its 21 pairs. At "
            "α = 0.005 the 3 difference tests ask for 12 000 permutations, with which that "
            "check could not fail. The plan runs 25 200: twice the 3 checks times the 21 "
            "pairs, divided by α.",
            config,
        )
    )

    # Designs the setup can build, which the checks of replicate arms must not put over
    # the cap: with up to five control seeds the difference tests decide the count.
    config = designed_study()
    _more_seeds(config, (99, 123))
    config["design"]["alpha"] = 0.005
    out.append(
        (
            "five_seeds_alpha_0_005",
            "Five control seeds at α = 0.005: 3 difference tests and 3 checks of replicate "
            "arms, each over 10 pairs. The plan is built with the 12 000 permutations its "
            "difference tests ask for.",
            config,
        )
    )

    config = designed_study()
    _add_cell(config, "qr-llm", "t1_minp", (1, 7, 42))
    config["models"].append(
        {
            "id": "model-b",
            "family": "external",
            "provider": "custom",
            "served_name": "model-b",
            "checkpoint": None,
        }
    )
    _add_cell(config, "model-b", "creative", (1, 7, 42))
    config["design"]["alpha"] = 0.005
    out.append(
        (
            "three_comparisons_alpha_0_005",
            "Three comparisons of three outcomes and three control seeds at α = 0.005: "
            "9 difference tests and 9 checks of replicate arms, a plan of 36 000 "
            "permutations.",
            config,
        )
    )

    config = designed_study()
    _more_seeds(config, (99, 123))
    _add_cell(config, "qr-llm", "t1_minp", (1, 7, 42, 99, 123))
    config["design"]["alpha"] = 0.01
    out.append(
        (
            "five_seeds_six_hypotheses_alpha_0_01",
            "Two comparisons of three outcomes with five control seeds each at α = 0.01: "
            "6 difference tests and 6 checks of replicate arms, a plan of 12 000 "
            "permutations.",
            config,
        )
    )

    config = designed_study()
    _more_seeds(config, (99,))
    config["design"]["confirmatory"] = [PIT, MMD, PROBE, MEQ, OPINION]
    config["design"]["alpha"] = 0.005
    out.append(
        (
            "four_seeds_five_hypotheses_alpha_0_005",
            "Five outcomes with four control seeds at α = 0.005: 5 difference tests and "
            "5 checks of replicate arms, a plan of 20 000 permutations.",
            config,
        )
    )

    for alpha in (0.01, 0.005):
        config = designed_study()
        config["design"]["alpha"] = alpha
        out.append(
            (
                f"alpha_{alpha:g}".replace(".", "_"),
                f"The designed template at α = {alpha:g}: a valid plan at a stricter level.",
                config,
            )
        )

    config = designed_study()
    _epsilon_arm(config, 0.50, "prng_epsilon_050")
    _epsilon_arm(config, 0.01, "prng_epsilon_001")
    out.append(
        (
            "epsilon_fallback",
            "Two biased arms can run and neither is ε = 0.10: the larger one is the "
            "recommended positive control.",
            config,
        )
    )

    config = designed_study()
    _add_cell(config, "qr-llm", "t1_minp", (1, 7))
    _probe(config)["overrides"] = {"k": 10, "items": None}
    out.append(
        (
            "fewer_repetitions",
            "Fewer repetitions than the eval's own in a family of six: its 30 prompts are too "
            "few and it has no more, so the way out that is named is a number of repetitions.",
            config,
        )
    )

    # ── a study on the built-in plan is not held to a comparison ──

    config = _study1()
    config["arms"] = [a for a in config["arms"] if a["id"] not in ("prng_seed_7", "prng_seed_42")]
    out.append(
        (
            "legacy_one_seed",
            "A study without a design or a conditioning block and with one control seed. "
            "The server validates, plans and launches it, and the missing second seed is a "
            "warning.",
            config,
        )
    )

    config = _study1()
    config["arms"] = [a for a in config["arms"] if a["source"] != "qrng"]
    config["supervised"] = None
    out.append(
        (
            "legacy_no_cell",
            "A study without a design block and without a quantum arm. The server validates, "
            "plans and launches it, so the missing comparison is a warning there. With a "
            "design block it is an error (no_cell).",
            config,
        )
    )

    # ── arm roles: same-route controls, paths and observer modes ──

    config = designed_study()
    for arm in config["arms"]:
        if arm["source"] == "prng_uniform":
            arm.update(source="prng_seeded", id=f"prng_seed_{arm['study_seed']}")
    out.append(
        (
            "in_engine_controls",
            "The designed template with in-engine seeded controls: valid, and the setup "
            "recommends same-route controls.",
            config,
        )
    )

    config = designed_study()
    config["arms"] = [a for a in config["arms"] if a["id"] not in ("prng_uniform_7",)]
    _arm(config, "prng_uniform_42").update(source="prng_seeded", id="prng_seed_42")
    config["arms"].append({**_arm(config, "prng_seed_42"), "id": "prng_seed_7", "study_seed": 7})
    out.append(
        (
            "one_same_route_control",
            "One same-route control and two seeded arms: the quantum arm is compared with the "
            "same-route control alone. One arm on each side has no replicate arms, so there "
            "is no check and every hypothesis can only come out invalid; the setup warns.",
            config,
        )
    )

    config = designed_study()
    raw_quantum = {**_arm(config, "qrng_unsupervised"), "id": "qrng_raw", "entropy": "raw"}
    config["arms"].append(raw_quantum)
    for seed in (1, 7):
        config["arms"].append(
            {
                **_control(config, seed),
                "id": f"prng_resample_{seed}",
                "source": "prng_resample",
                "entropy": "raw",
            }
        )
    out.append(
        (
            "mixed_paths",
            "A designed study whose comparison has quantum arms on AES-conditioned and on raw "
            "bytes, and no reference for the raw arms: refused.",
            config,
        )
    )

    config = copy.deepcopy(config)
    del config["design"]
    config["conditioning"]["reference"] = "ideal"
    config["expectations"] = "Both paths on the built-in plan."
    out.append(
        (
            "two_paths_built_in",
            "Both paths in one study without a design block: each quantum arm against the "
            "same-route controls of its own path, and a seed pair per path.",
            config,
        )
    )

    config = designed_study()
    del config["design"]
    config["arms"] = [a for a in config["arms"] if a["id"] != "qrng_supervised"]
    for arm in config["arms"]:
        if arm["source"] in ("qrng", "prng_uniform"):
            arm["observer_mode"] = "supervised"
    out.append(
        (
            "with_intent",
            "The study with intent: the quantum arms and the same-route controls supervised. "
            "The source contrast is formed among supervised arms.",
            config,
        )
    )

    # ── several quantum arms (the symmetric rule) ──

    config = designed_study()
    quantum = _arm(config, "qrng_unsupervised")
    config["arms"] += [{**quantum, "id": f"qrng_unsupervised_{n}"} for n in (2, 3)]
    out.append(
        (
            "three_quantum_arms",
            "Three quantum arms and three control seeds in one comparison: one source "
            "contrast of all six arms, three pairs of quantum arms beside the three pairs of "
            "seeds, and one check of replicate arms for each hypothesis. A prompt has 20 "
            "labellings and 36 relabellings within the sources.",
            config,
        )
    )

    config = designed_study()
    del config["design"]
    config["supervised"] = None
    config["arms"] = [a for a in config["arms"] if a["id"] != "qrng_supervised"]
    quantum = _arm(config, "qrng_unsupervised")
    config["arms"] += [{**quantum, "id": f"qrng_unsupervised_{n}"} for n in (2, 3)]
    out.append(
        (
            "three_quantum_arms_no_design",
            "Three quantum arms and three control seeds with a conditioning block and no "
            "design block, the shape of the thesis template: the built-in plan under the "
            "symmetric rule. One source contrast of all six arms and the six pairs of "
            "replicate arms; no hypothesis, no check of replicate arms, and the setup says "
            "that the draft is on the built-in plan, not on the fixed Study 1 plan.",
            config,
        )
    )

    config = designed_study()
    config["arms"] = [
        a for a in config["arms"] if a["id"] not in ("prng_uniform_7", "prng_uniform_42")
    ]
    out.append(
        (
            "one_quantum_one_control",
            "One quantum arm and one control seed, the shape of a smoke test: a valid study "
            "that has no replicate arms. It has no check, every verdict but unavailable and "
            "invalid is out of reach, and the setup warns without blocking.",
            config,
        )
    )

    config = designed_study()
    config["arms"] = [
        a for a in config["arms"] if a["id"] not in ("prng_uniform_7", "prng_uniform_42")
    ]
    quantum = _arm(config, "qrng_unsupervised")
    config["arms"] += [{**quantum, "id": f"qrng_unsupervised_{n}"} for n in (2, 3)]
    out.append(
        (
            "three_quantum_one_control",
            "Three quantum arms and one control seed: the check of replicate arms compares "
            "the quantum arms with one another, and no two seeds. The setup recommends a "
            "second control seed.",
            config,
        )
    )

    # ── token-stream outcomes with nothing planned ──

    config = designed_study()
    _select(config, ["tier0_pit_residuals", "tier0_mmd_hamming", "source_guessing_self_report"])
    config["design"]["confirmatory"] = [PIT, MMD]
    out.append(
        (
            "no_planned_data",
            "The only outcomes that decide the study are tested on pooled tokens, and the "
            "only eval that generates replies is derived from the replies of another eval. "
            "No reply is planned on a fixed prompt list, so both hypotheses plan 0 "
            "generations and the share of planned data analysed could not be checked.",
            config,
        )
    )

    return out


def _probe(config: Config) -> dict[str, Any]:
    """The selection of the self-referential probe."""
    return next(c for c in config["cards"] if c["card_id"] == PROBE["card_id"])  # type: ignore[no-any-return]


def _contrasts(config: Config, cards: Mapping[str, Any]) -> list[Config] | None:
    """The contrasts of the plan of the arms, or ``None`` where the evals do not stand.

    Under the symmetric rule for a study with a design or a conditioning
    block, under the built-in rule otherwise.
    """
    try:
        plan = StatisticalPlan._legacy(
            {k: v for k, v in config.items() if k != "design"},
            cards,
            symmetric=registers_comparison(config),
        )
    except ValueError:
        return None
    return [contrast.model_dump(mode="json") for contrast in plan.contrasts]


def _case(name: str, shows: str, config: Config) -> Config:
    cards = load_cards()
    config = copy.deepcopy(config)
    hypotheses = design.draft_hypotheses(config, cards)
    designed = config.get("design") is not None
    claim = config["design"]["claim"] if designed else None
    try:
        valid: StudyConfig | None = StudyConfig.model_validate(config)
    except ValueError:
        valid = None
    plan: StatisticalPlan | None = None
    refusal: str | None = None
    try:
        # The projection is tried on drafts too: what it refuses is part of the contract.
        if designed:
            plan = design.project(StatisticalPlan, config, cards)
        elif valid is not None:
            plan = StatisticalPlan.from_config(valid, cards)
    except ValueError as error:
        refusal = str(error)
    if plan is not None and plan.design is not None and plan.design.hypotheses != hypotheses:
        raise AssertionError(f"{name}: the draft and the registered hypotheses differ")
    return {
        "name": name,
        "shows": shows,
        "config": config,
        "config_valid": valid is not None,
        "recommend": design.recommend(config, cards),
        "recommend_k": design.recommend_k(config, cards),
        "hypotheses": [h.model_dump(mode="json") for h in hypotheses],
        "families": design.family_sizes(hypotheses).model_dump(mode="json") if hypotheses else None,
        "permutations": (
            design.plan_permutations(
                design.family_sizes(hypotheses),
                config["design"]["alpha"],
                design.check_pairs(hypotheses),
            )
            if hypotheses
            else None
        ),
        "reachable_verdicts": {h.id: design.reachable_verdicts(h, claim) for h in hypotheses},
        "problems": design.problems(config, cards),
        "contrasts": _contrasts(config, cards),
        "follows_control_recommendation": {
            f"{model}/{sampling}": design.follows_control_recommendation(config, (model, sampling))
            for model, sampling in design.source_cells(config)
        },
        "plan_hash": plan.plan_hash if plan is not None and valid is not None else None,
        "plan_refused": refusal,
    }


def design_fixture() -> Config:
    cards = load_cards()
    headline = [
        (card, endpoint) for _, card in sorted(cards.items()) for endpoint in card.endpoints.primary
    ]
    return {
        "note": (
            "Vectors for cards/design.py and its TypeScript mirror. Written by "
            "scripts/gen_design_fixtures.py; do not edit. `eligible` covers every headline "
            "endpoint of the registry; each case is a whole study config with what the backend "
            "derives from it. Some are drafts: `config_valid` is false where StudyConfig rejects "
            "the config, and `plan_refused` is the reason no plan can be built from the design."
        ),
        "max_permutations": design.MAX_PERMUTATIONS,
        "problem_codes": list(design.PROBLEM_CODES),
        "eligible": {
            f"{card.id}/{endpoint}": design.eligible(card, endpoint) for card, endpoint in headline
        },
        "ineligible_reason": {
            f"{card.id}/{endpoint}": design.ineligible_reason(card, endpoint)
            for card, endpoint in headline
        },
        "matrix_version": design.MATRIX_VERSION,
        "verdict_rules": [rule.model_dump(mode="json") for rule in design.VERDICT_RULES],
        # The rows of a plan frozen under decision matrix version 2 (its row 3 a gate).
        "verdict_rules_v2": [rule.model_dump(mode="json") for rule in design.VERDICT_RULES_V2],
        "inconclusive_reason_text": dict(design.INCONCLUSIVE_REASON_TEXT),
        "cases": [_case(name, shows, config) for name, shows, config in _cases()],
    }


# ── write / check ────────────────────────────────────────────────────────────


def designed_prereg() -> str:
    """The pre-registration of the designed template, rendered as the launch freeze renders it.

    The real registry and no readiness snapshot, so the document depends on
    nothing outside the repository.
    """
    return load_renderer().render(StudyConfig.model_validate(designed_study()))


def render() -> dict[Path, str]:
    """Path → text for every fixture this script owns. Every file is UTF-8 with LF endings."""
    return {
        FIXTURES_DIR / DESIGNED_NAME: _dump(designed_study()),
        FIXTURES_DIR / POWER_NAME: _dump(power_fixture()),
        FIXTURES_DIR / DESIGN_NAME: _dump(design_fixture()),
        GOLDEN_DESIGNED: designed_prereg(),
    }


def _name(path: Path) -> str:
    """The path as the message prints it: relative to the repository where it lies in it."""
    try:
        return path.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def write_all() -> int:
    rendered = render()
    for path, text in rendered.items():
        # Bytes, so that no platform turns the line endings a hash was taken over.
        path.write_bytes(text.encode("utf-8"))
    print(f"wrote {len(rendered)} design fixtures:")
    print("\n".join(f"  {_name(path)}" for path in rendered))
    return 0


def check_all() -> int:
    rendered = render()
    stale = []
    for path, text in rendered.items():
        if not path.is_file():
            stale.append(f"missing: {_name(path)}")
        elif path.read_bytes() != text.encode("utf-8"):
            stale.append(f"differs: {_name(path)}")
    if stale:
        print("design fixtures are out of date — run `python scripts/gen_design_fixtures.py`:")
        print("\n".join(f"  {line}" for line in stale))
        return 1
    print(f"design fixtures up to date ({len(rendered)} files)")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--check", action="store_true", help="Verify instead of write.")
    args = parser.parse_args(argv)
    return check_all() if args.check else write_all()


if __name__ == "__main__":
    sys.exit(main())
