"""Which arm is whose control, in one place (spec 9.1).

Several modules must agree on it: the built-in statistical plan
(``cards/statistical_plan.py``), the design rules (``cards/design.py``), the
runner's taints and stop rules, the health summary and the thesis study. They
all ask here.

An arm has a *path*: how the bytes it samples with reach the amplifier.

* ``"conditioned"``: drawn from the entropy server and AES-conditioned there.
* ``"raw"``: drawn from the entropy server as measured, compared with the
  study's reference. Every server-drawn arm of a study without a conditioning
  block is on this path, against the ideal byte, as it always was.
* ``"engine"``: generated inside the engine (seeded, system, biased).
* ``None``: a provider's own sampler, which has no qr envelope.

A *same-route control* is a pseudo-random arm whose bytes come from the
entropy server by the same call as the quantum arm's (``prng_uniform``,
``prng_resample``, ``prng_markov``). It is keyed by its study seed, so it
replays exactly. A same-route control without a seed is run and listed but is
the control of no contrast: keyed replay is what makes it a control.

The quantum arm's controls are the available same-route controls of its cell
on its path **and with its observer mode**; where there are none, the
available unsupervised ``prng_seeded`` arms of the cell, which is the rule of
every study made before same-route controls existed. Matching on observer
mode is what lets a study with intent be the same file with one setting
changed: when the quantum arm and its controls are all supervised, the
source contrast is still formed.

A cell may hold several quantum arms. Unsupervised quantum arms of one path
are replicates of one another: same model, sampling, path and observer mode,
and no seed. :func:`comparisons` puts the quantum arms that share their
controls on one side and those controls on the other; that is the comparison
a study with a ``design`` or a ``conditioning`` block tests, with any number
of arms on either side.

Layer 0, standard library only. Arms and the conditioning block arrive as
dumped JSON (``model_dump(mode="json")``), as in ``cards/design.py``, because
``cards`` may not import ``models``. ``apps/web/src/lib/roster.ts`` mirrors
this module.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from itertools import combinations
from typing import Any, Literal

Path = Literal["conditioned", "raw", "engine"]
Arm = Mapping[str, Any]

#: The quantum source. Only its label may ever be quantum (AGENTS.md invariant 2).
QUANTUM_SOURCE = "qrng"
#: Pseudo-random sources whose bytes the entropy server serves by the quantum arm's call.
SAME_ROUTE_CONTROLS: frozenset[str] = frozenset({"prng_uniform", "prng_resample", "prng_markov"})
#: Sources whose bytes come from the entropy server.
SERVER_DRAWN: frozenset[str] = frozenset({QUANTUM_SOURCE, *SAME_ROUTE_CONTROLS})
#: The in-engine control every study made before same-route controls compares with.
IN_ENGINE_CONTROL = "prng_seeded"
#: Sources sampled inside the engine.
IN_ENGINE: frozenset[str] = frozenset({"prng_seeded", "prng_system", "prng_epsilon"})


def _mode(arm: Arm) -> str:
    return str(arm.get("observer_mode") or "unsupervised")


def _available(arm: Arm) -> bool:
    return (arm.get("availability") or "available") == "available"


def _cell(arm: Arm) -> tuple[str, str]:
    return (str(arm["model"]), str(arm["sampling"]))


def server_drawn(arm: Arm) -> bool:
    """Whether the arm's bytes come from the entropy server."""
    return arm["source"] in SERVER_DRAWN


def same_route_control(arm: Arm) -> bool:
    """Whether the arm is a pseudo-random control served by the entropy server."""
    return arm["source"] in SAME_ROUTE_CONTROLS


def path_of(arm: Arm, conditioning: Mapping[str, Any] | None) -> Path | None:
    """``"conditioned"``, ``"raw"``, ``"engine"``, or ``None`` for a provider arm."""
    source = arm["source"]
    if source not in SERVER_DRAWN:
        return "engine" if source in IN_ENGINE else None
    if conditioning is None or conditioning.get("mode") == "raw" or arm.get("entropy") == "raw":
        return "raw"
    return "conditioned"


def _keyed_controls(
    quantum_arm: Arm, arms: Sequence[Arm], conditioning: Mapping[str, Any] | None
) -> list[Arm]:
    path = path_of(quantum_arm, conditioning)
    return [
        a
        for a in arms
        if same_route_control(a)
        and a.get("study_seed") is not None
        and _available(a)
        and _cell(a) == _cell(quantum_arm)
        and _mode(a) == _mode(quantum_arm)
        and path_of(a, conditioning) == path
    ]


def in_engine_controls(cell: tuple[str, str], arms: Sequence[Arm]) -> list[Arm]:
    """The available unsupervised ``prng_seeded`` arms of a cell, in arm order."""
    return [
        a
        for a in arms
        if a["source"] == IN_ENGINE_CONTROL
        and _available(a)
        and _mode(a) == "unsupervised"
        and _cell(a) == cell
    ]


def controls_of(
    quantum_arm: Arm, arms: Sequence[Arm], conditioning: Mapping[str, Any] | None
) -> list[Arm]:
    """The control arms the quantum arm is compared with, in arm order.

    The available keyed same-route controls of its cell, path and observer
    mode; where there are none, the available unsupervised ``prng_seeded``
    arms of its cell.
    """
    same_route = _keyed_controls(quantum_arm, arms, conditioning)
    return same_route if same_route else in_engine_controls(_cell(quantum_arm), arms)


def comparisons(
    cell_arms: Sequence[Arm], conditioning: Mapping[str, Any] | None
) -> list[tuple[list[Arm], list[Arm]]]:
    """The source comparisons of one cell: ``(quantum arms, their controls)``, in arm order.

    The quantum arms are the cell's available unsupervised ones; a cell whose
    quantum arms are all supervised compares those. Quantum arms with the
    same controls (:func:`controls_of`) are replicates and form one
    comparison, so a cell on one path has one comparison whatever its number
    of quantum arms, and a cell with quantum arms on two paths has two. A
    comparison whose quantum arms have no control is returned with an empty
    second list.
    """
    quantum = [a for a in cell_arms if a["source"] == QUANTUM_SOURCE and _available(a)]
    baseline = [a for a in quantum if _mode(a) == "unsupervised"]
    grouped: dict[tuple[str, ...], tuple[list[Arm], list[Arm]]] = {}
    for arm in baseline or quantum:
        controls = controls_of(arm, cell_arms, conditioning)
        key = tuple(str(c["id"]) for c in controls)
        grouped.setdefault(key, ([], controls))[0].append(arm)
    return list(grouped.values())


def has_same_route_controls(
    quantum_arm: Arm, arms: Sequence[Arm], conditioning: Mapping[str, Any] | None
) -> bool:
    """Whether the quantum arm's controls are same-route ones."""
    return bool(_keyed_controls(quantum_arm, arms, conditioning))


def control_pairs(
    arms: Sequence[Arm], conditioning: Mapping[str, Any] | None
) -> list[tuple[Arm, Arm]]:
    """Pairs of available keyed same-route controls of one kind, cell, path and observer mode
    whose seeds differ, in arm order. The seed-against-seed check of a path.

    The pairs of in-engine ``prng_seeded`` arms are not here: the built-in plan
    forms those as it always has.
    """
    keyed = [
        a
        for a in arms
        if same_route_control(a) and a.get("study_seed") is not None and _available(a)
    ]
    return [
        (a, b)
        for a, b in combinations(keyed, 2)
        if a["source"] == b["source"]
        and _cell(a) == _cell(b)
        and _mode(a) == _mode(b)
        and path_of(a, conditioning) == path_of(b, conditioning)
        and a["study_seed"] != b["study_seed"]
    ]


__all__ = [
    "IN_ENGINE",
    "IN_ENGINE_CONTROL",
    "QUANTUM_SOURCE",
    "SAME_ROUTE_CONTROLS",
    "SERVER_DRAWN",
    "Path",
    "comparisons",
    "control_pairs",
    "controls_of",
    "has_same_route_controls",
    "in_engine_controls",
    "path_of",
    "same_route_control",
    "server_drawn",
]
