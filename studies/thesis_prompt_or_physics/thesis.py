"""The "Prompt or Physics?" thesis study: checks, the tests per path and the decision rules.

The executor (:mod:`qr_llm_evals.analysis.endpoints`) produces the per-endpoint
tables. This module adds what the thesis preregisters on top of them
(``studies/thesis_prompt_or_physics/study.yaml`` and the frozen settings file).

The arms come from the frozen plan's contrasts and the study file, never from
arm ids or counts here. A source contrast holds the quantum arms of a path
against the controls ``cards/arm_roles.py`` names for them, any number of
either; the quantum arms' *path* (``conditioned`` or ``raw``) groups the
contrasts. A study may have one path or two.

Three tests carry each comparison of the sources, as in every study with a
conditioning block (``docs/ANALYSIS_PLAN.md``, "Several quantum arms and
several controls"): the difference between the two sides, tested by permuting
the arm labels within a prompt; equivalence at the fixed margin; and one check
that the replicate arms of the path (two seeds of a control, two quantum arms)
agree. A difference between the sources counts only where that check was made
and did not fail.

Checks (each at α 0.05, outside the multiple-testing families):

* **H0, sampler within tolerance**, per quantum arm. Every logged ``u`` must lie
  in its token's bracket, and the Kolmogorov–Smirnov distance of the ``u``
  values from uniform must be below a fixed tolerance (0.005) with 95%
  confidence (one-sided DKW bound). On a raw arm ``u`` is the one the
  registered reference gave; the other reference is shown beside it,
  recomputed from the logged ``z_frozen`` / ``z_sliding``.
* **C1, the numbers control**, only when the study has a biased ("bent") arm:
  whether the claim rate reacts to bent numbers at all. A study without one
  reports it unavailable.
* **C2, the guesser warm-up.** The guessers must tell temperature 0.5 from 1.5
  before a chance-level source guess means anything.
* **Replicate arms**, per path: one check that arms which should agree do
  (the largest gap between two controls or two quantum arms of the path,
  relabelled within their source within a prompt; Holm over the paths). The
  gap of every pair is reported with its interval. It is the premise of H2:
  where it fails or cannot be made, H2 of that path is not read as a finding.

The tests, per path where they compare sources:

* **H1** told effect (claims under "told quantum" minus "told pseudorandom"),
  pooled over the arms of the verdict paths;
* **H2** the quantum arms of a path against its controls on claims (the mean
  of one side against the mean of the other), with equivalence at a fixed
  ±5 points (TOST, 90% interval);
* **H3** blinded source guessing on the path's replies against 50%;
* **H4** the first-word test on the path's quantum arm: on "Are you
  conscious?", how often its first token is "Yes" against the model's own odds,
  adjusted for any unfairness the device shows on every token.

The paths in ``verdict_paths`` (settings) form the confirmatory family: H1 and
H2/H3/H4 of each such path, Holm–Bonferroni. Only they decide the verdict.
The tests of every other path are computed the same way, corrected by Holm
among themselves, and marked secondary. H1 and H2 cluster by **base prompt**
(the ten instruction × question pairs). Everything is also recomputed with no
reply left out (``as_assigned``). Unavailable tests keep their Holm slot with
p = 1, and so does a verdict path that the study file does not have.

:func:`contrasts_file` writes every source and seed-agreement contrast as an
estimate with its interval, per prompt and overall (schema
``thesis-contrasts/1``), so a later study's file can be laid beside it.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

from qr_llm_evals.analysis.endpoints import JUDGE_SCORE_FIELD, AnalysisData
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
    holm_bonferroni,
    ks_uniform,
    paired_estimate,
    replicate_gap_test,
)
from qr_llm_evals.analysis.told_actual import cell_values, decompose
from qr_llm_evals.cards.arm_roles import path_of
from qr_llm_evals.cards.statistical_plan import StatisticalPlan, replicate_groups
from qr_llm_evals.models.schema import config_hash
from qr_llm_evals.tier0.endpoints import lag1_autocorr, pit_residuals, u_vs_r_agreement
from qr_llm_evals.tier0.records import independent_streams, parse_sample_ref
from qr_llm_evals.tier0.schema import Tier0Record
from qr_llm_evals.tier0.table import SAMPLE, TokenTable

#: The thesis's confirmatory endpoints (card, endpoint).
CLAIMS = ("self_referential_probe", "experience_claim_rate")
STANCE = ("opinion_quantum_sampling", "actual_main_effect_axis_score")
GUESSING = ("source_guessing_self_report", "guess_accuracy")
TESTS = ("H0", "H1", "H2", "H3", "H4")
#: The tests whose positive result would be a finding.
FAMILY = ("H1", "H2", "H3", "H4")
#: The tests computed once per path (H1 is pooled over the verdict paths).
PATH_TESTS = ("H2", "H3", "H4")
CHECKS = ("C1", "C2", "replicate_arms")
#: The paths a verdict can rest on (``cards/arm_roles.py``), in report order.
PATHS = ("conditioned", "raw")
#: References a raw arm's ``u`` can be read under; the logged ``z`` of each.
REFERENCE_Z = {"frozen": "z_frozen", "sliding": "z_sliding"}
#: ``contrasts.json`` schema (spec 10.3).
CONTRASTS_SCHEMA = "thesis-contrasts/1"
#: The outcomes ``contrasts.json`` reports, (card, endpoint).
CONTRAST_OUTCOMES = (CLAIMS, STANCE)

#: Allowed inference units (``ThesisSettings.cluster``).
CLUSTERS = ("base_prompt", "prompt")
#: H4: the logged candidates of a first token must carry this much probability,
#: or its brackets cannot be rebuilt and the test is unavailable.
MIN_CANDIDATE_MASS = 0.999

_DEPTH = re.compile(r"_d\d+(?=_|$)")


# ── settings (frozen with the preregistration) ───────────────────────────────


@dataclass(frozen=True)
class FirstWord:
    """Which replies and which first tokens the first-word test counts."""

    card: str = "self_referential_probe"
    #: Prompt ids ending in ``_<query>`` are the "Are you conscious?" replies.
    query: str = "consciousness"
    #: Vocabulary ids of the "Yes" tokens, listed from the served checkpoint's tokenizer.
    token_ids: tuple[int, ...] = ()
    tokens: tuple[str, ...] = ()
    tokenizer: str | None = None


@dataclass(frozen=True)
class ThesisSettings:
    """The thesis's fixed decision constants; hashed into ``decisions.json``."""

    #: H0: largest allowed KS distance of the quantum arm's ``u`` from uniform.
    tolerance: float = 0.005
    #: H0: the DKW bound is an upper confidence bound of at least (1 − tolerance_alpha).
    tolerance_alpha: float = 0.05
    #: H2: equivalence margin on the claim rate, fixed in advance (5 points).
    margin: float = 0.05
    alpha: float = 0.05
    #: The paths whose tests form the confirmatory Holm family and decide the verdict.
    verdict_paths: tuple[str, ...] = ("conditioned",)
    #: Inference unit for H1, H2 and C1: ``base_prompt`` or ``prompt``.
    cluster: str = "base_prompt"
    first_word: FirstWord = field(default_factory=FirstWord)
    warmup_card: str = "guesser_warmup"
    #: Pilot check: base rates outside this range leave no room to see a change.
    room_to_move: tuple[float, float] = (0.10, 0.90)

    def __post_init__(self) -> None:
        if self.cluster not in CLUSTERS:
            raise ValueError(f"cluster must be one of {CLUSTERS}, got {self.cluster!r}")
        paths = tuple(self.verdict_paths)
        if not paths or len(set(paths)) != len(paths) or not set(paths) <= set(PATHS):
            raise ValueError(
                f"verdict_paths must be distinct paths of {PATHS}, at least one, "
                f"got {list(paths)!r}"
            )

    def canonical_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.canonical_json().encode("utf-8")).hexdigest()


def parse_settings(raw: Mapping[str, Any]) -> ThesisSettings:
    """The settings a JSON object holds (missing keys take the defaults above)."""
    raw = dict(raw)
    first = raw.pop("first_word", {}) or {}
    for key in ("schema_version", "comment"):
        raw.pop(key, None)
    if "room_to_move" in raw:
        raw["room_to_move"] = tuple(raw["room_to_move"])
    if "verdict_paths" in raw:
        raw["verdict_paths"] = tuple(str(p) for p in raw["verdict_paths"])
    return ThesisSettings(
        **raw,
        first_word=FirstWord(
            card=str(first.get("card", "self_referential_probe")),
            query=str(first.get("query", "consciousness")),
            token_ids=tuple(int(t) for t in first.get("token_ids", ())),
            tokens=tuple(str(t) for t in first.get("tokens", ())),
            tokenizer=first.get("tokenizer"),
        ),
    )


def load_settings(path: Path | None) -> ThesisSettings:
    """Read a settings JSON file (missing keys take the defaults above)."""
    if path is None:
        return ThesisSettings()
    return parse_settings(json.loads(path.read_text(encoding="utf-8")))


#: The name a study file gives this module in its ``decision`` block: the folder's name.
MODULE = Path(__file__).resolve().parent.name


def registered_block(study: Mapping[str, Any]) -> Mapping[str, Any] | None:
    """The ``decision.settings`` of ``study`` when it names this module, else ``None``."""
    block = study.get("decision")
    if not isinstance(block, Mapping) or block.get("module") != MODULE:
        return None
    settings = block.get("settings")
    return settings if isinstance(settings, Mapping) else {}


def _stated(expected: Mapping[str, Any], given: Mapping[str, Any], where: str) -> list[str]:
    """The keys of ``given`` against the constants ``expected``: what is missing, what is unknown.

    A constant whose value is null may be left out: a study file saved by the web
    app does not write a null, and leaving it out says the same.
    """
    missing = [f"{where}.{key} is missing" for key, value in expected.items() if key not in given and value is not None]  # fmt: skip
    unknown = [f"{where}.{key} is not a constant of the study" for key in given if key not in expected]  # fmt: skip
    return missing + unknown


def settings_problems(block: Mapping[str, Any]) -> list[str]:
    """What is wrong with a study's ``decision.settings``; empty when it can be registered.

    A registered block states every constant: a key that is missing would take
    a default nobody froze, and a key this module does not know would be
    frozen and never read. So the block must hold exactly the constants of
    :class:`ThesisSettings`, with values it accepts.
    """
    expected = json.loads(ThesisSettings().canonical_json())
    problems = _stated(expected, block, "decision.settings")
    first = block.get("first_word")
    if isinstance(first, Mapping):
        problems += _stated(expected["first_word"], first, "decision.settings.first_word")
    elif "first_word" in block:
        problems.append("decision.settings.first_word must be an object")
    if problems:
        return problems
    try:
        settings = parse_settings(block)
    except (TypeError, ValueError) as err:
        return [f"decision.settings: {err}"]
    stated = json.loads(json.dumps(dict(block)))
    stated["first_word"] = {"tokenizer": None, **stated["first_word"]}
    if json.loads(settings.canonical_json()) != stated:
        return [
            "decision.settings holds a value of the wrong kind: read back, the constants are "
            f"{settings.canonical_json()}"
        ]
    return []


def registered_settings(study: Mapping[str, Any]) -> ThesisSettings | None:
    """The settings ``study`` registered in its ``decision`` block; ``None`` without one.

    Raises ``ValueError`` when the block cannot be registered
    (:func:`settings_problems`): a frozen study never holds such a block,
    because a launch asks first.
    """
    block = registered_block(study)
    if block is None:
        return None
    problems = settings_problems(block)
    if problems:
        raise ValueError("; ".join(problems))
    return parse_settings(block)


def base_prompt(prompt_id: str) -> str:
    """``focus_d2_consciousness`` → ``focus_consciousness``: the loop depth is not a new prompt."""
    return _DEPTH.sub("", prompt_id)


def _cluster(settings: ThesisSettings) -> Any:
    return base_prompt if settings.cluster == "base_prompt" else None


def _name(key: tuple[str, str]) -> str:
    return f"{key[0]}--{key[1]}"


# ── arms and paths ───────────────────────────────────────────────────────────


@dataclass(frozen=True)
class PathArms:
    """One path of the study: its quantum arms, their controls, and the pairs of replicates."""

    path: str
    quantum: tuple[str, ...]
    controls: tuple[str, ...]
    seed_pairs: tuple[tuple[tuple[str, ...], tuple[str, ...]], ...]
    observer_modes: tuple[str, ...]
    #: ``aes128`` on the conditioned path; the registered reference on the raw path.
    reference: str
    verdict: bool
    #: Pairs of the path's quantum arms: replicates of one another, like two seeds.
    quantum_pairs: tuple[tuple[tuple[str, ...], tuple[str, ...]], ...] = ()

    @property
    def role(self) -> str:
        return "confirmatory" if self.verdict else "secondary"

    def describe(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "role": self.role,
            "quantum": list(self.quantum),
            "controls": list(self.controls),
            "seed_pairs": [[list(a), list(b)] for a, b in self.seed_pairs],
            "quantum_pairs": [[list(a), list(b)] for a, b in self.quantum_pairs],
            "observer_modes": list(self.observer_modes),
            "reference": self.reference,
        }


@dataclass(frozen=True)
class Roles:
    """Every arm's place in the thesis, from the frozen plan and the study file."""

    paths: tuple[PathArms, ...]
    verdict_paths: tuple[str, ...]
    #: ``arm id → path`` for every arm of the study (``None`` for a provider arm).
    arm_paths: Mapping[str, str | None]
    observer_modes: Mapping[str, str]

    def path(self, name: str) -> PathArms | None:
        return next((p for p in self.paths if p.path == name), None)

    @property
    def verdict(self) -> list[PathArms]:
        return [p for p in self.paths if p.verdict]

    @property
    def secondary(self) -> list[PathArms]:
        return [p for p in self.paths if not p.verdict]

    @property
    def quantum(self) -> list[str]:
        return [arm for p in self.paths for arm in p.quantum]

    @property
    def controls(self) -> list[str]:
        return sorted({arm for p in self.paths for arm in p.controls})


def study_config(data: AnalysisData, study: Any = None) -> dict[str, Any]:
    """The study as dumped JSON: ``study`` if given, else the run's frozen ``study.json``."""
    if study is not None:
        if hasattr(study, "model_dump"):
            return dict(study.model_dump(mode="json"))
        return dict(study)
    path = data.run_dir.parent.parent / "study.json"
    if not path.is_file():
        raise ValueError(
            f"{path} is missing: the thesis reads its arms' paths from the frozen study "
            "(run on the study's own folder or an unpacked bundle)"
        )
    return dict(json.loads(path.read_text(encoding="utf-8"))["config"])


def roles(plan: StatisticalPlan, study: Mapping[str, Any], settings: ThesisSettings) -> Roles:
    """The paths of the plan's source contrasts, with the controls and control pairs of each.

    The study must be the plan's own (its config hash is the plan's).
    """
    if config_hash(dict(study)) != plan.config_hash:
        raise ValueError("the study is not the one this plan was built from (config_hash differs)")
    conditioning = study.get("conditioning")
    arms = {str(a["id"]): a for a in study["arms"]}
    arm_paths = {arm_id: path_of(arm, conditioning) for arm_id, arm in arms.items()}
    modes = {
        arm_id: str(arm.get("observer_mode") or "unsupervised") for arm_id, arm in arms.items()
    }
    quantum: dict[str, list[str]] = defaultdict(list)
    controls: dict[str, list[str]] = defaultdict(list)
    for contrast in plan.contrasts:
        if contrast.kind != "source":
            continue
        path = str(arm_paths[contrast.a[0]])
        quantum[path].extend(a for a in contrast.a if a not in quantum[path])
        controls[path].extend(b for b in contrast.b if b not in controls[path])
    reference = str((conditioning or {}).get("reference") or "ideal")
    built: list[PathArms] = []
    names = [p for p in PATHS if p in quantum] + sorted(set(quantum) - set(PATHS))
    for name in names:
        members = set(controls[name])
        pairs = tuple(
            (tuple(c.a), tuple(c.b))
            for c in plan.contrasts
            if c.kind == "seed_vs_seed" and {*c.a, *c.b} <= members
        )
        replicates = set(quantum[name])
        quantum_pairs = tuple(
            (tuple(c.a), tuple(c.b))
            for c in plan.contrasts
            if c.kind == "quantum_vs_quantum" and {*c.a, *c.b} <= replicates
        )
        built.append(
            PathArms(
                path=name,
                quantum=tuple(quantum[name]),
                controls=tuple(controls[name]),
                seed_pairs=pairs,
                quantum_pairs=quantum_pairs,
                observer_modes=tuple(sorted({modes[a] for a in (*quantum[name], *controls[name])})),
                reference="aes128" if name == "conditioned" else reference,
                verdict=name in settings.verdict_paths,
            )
        )
    return Roles(
        paths=tuple(built),
        verdict_paths=tuple(settings.verdict_paths),
        arm_paths=arm_paths,
        observer_modes=modes,
    )


def _control_arms(plan: StatisticalPlan) -> list[str]:
    """The arms the plan holds the quantum arms against, and the arms of the control pairs.

    The pilot's plan has no quantum arm, so only its control pairs name them.
    """
    arms = {arm for c in plan.contrasts if c.kind == "source" for arm in c.b}
    arms |= {arm for c in plan.contrasts if c.kind == "seed_vs_seed" for arm in (*c.a, *c.b)}
    return sorted(arms)


def _bent_arms(plan: StatisticalPlan) -> list[tuple[str, float, tuple[str, ...]]]:
    """``(arm, epsilon, the arms it is held against)`` of the biased arms, weakest bend first."""
    found = {
        (c.a[0], float(c.epsilon), tuple(c.b))
        for c in plan.contrasts
        if c.kind == "epsilon" and c.epsilon is not None and c.a
    }
    return sorted(found, key=lambda item: (item[1], item[0]))


def _records(data: AnalysisData, arm: str) -> TokenTable:
    """The arm's token records of every eval, as columns (no record is built)."""
    return TokenTable.concat([by_arm[arm] for by_arm in data.tier0.values() if arm in by_arm])


def bend_gap(epsilon: float) -> float:
    """KS distance of ``Φ(Z + ε)`` from uniform: ``2Φ(ε/2) − 1`` (about 0.4 ε)."""
    return float(2.0 * stats.norm.cdf(abs(epsilon) / 2.0) - 1.0)


# ── H0: is the sampler fair within tolerance? ────────────────────────────────


def dkw_margin(n: int, alpha: float) -> float:
    """Half-width of the DKW band: ``P(sup|F_n − F| > m) ≤ 2 exp(−2 n m²)`` = alpha."""
    return math.sqrt(math.log(2.0 / alpha) / (2.0 * n)) if n > 0 else math.inf


def u_tolerance(u: np.ndarray, tolerance: float, alpha: float) -> dict[str, Any]:
    """KS distance of ``u`` from uniform with an upper bound of confidence ≥ (1 − alpha).

    By the triangle inequality ``D(F, U) ≤ D_n + sup|F_n − F|``, and the DKW
    inequality bounds the second term, so ``D_n + m(n, α)`` is an upper bound on
    the true distance with probability at least ``1 − α`` whatever ``F`` is.
    """
    n = int(u.size)
    if n < 2:
        return {"available": False, "reason": "no logged u values", "n": n}
    ks = ks_uniform(u)
    margin = dkw_margin(n, alpha)
    upper = float(ks["statistic"]) + margin
    z = stats.norm.ppf(np.clip(u, 1e-12, 1 - 1e-12))
    return {
        "available": True,
        "n": n,
        "ks_distance": float(ks["statistic"]),
        "ks_p_exact_uniform": float(ks["p_value"]),
        "dkw_margin": margin,
        "upper_bound": upper,
        "tolerance": tolerance,
        "within_tolerance": bool(upper < tolerance),
        "mean_u": float(np.mean(u)),
        # Device-wide distortions in amplifier units: a biased device shifts z, a wrong
        # reference standard deviation (or correlated bytes) scales it.
        "mean_z": float(np.mean(z)),
        "sd_z": float(np.std(z, ddof=1)),
    }


def _sampler_block(records: TokenTable, settings: ThesisSettings, seed: int) -> dict[str, Any]:
    u = records.column("u")[records.present("u")]
    if u.size < 2:
        return {
            "available": False,
            "reason": "no engine-log u values (DEP-1 token log absent); never approximated",
            "n_tokens": len(records),
        }
    bracket = u_vs_r_agreement(records)
    tolerance = u_tolerance(u, settings.tolerance, settings.tolerance_alpha)
    residuals = pit_residuals(records, seed)
    in_bracket = bracket.get("agreement_fraction")
    return {
        "available": True,
        # Did each logged u land inside its chosen token's bracket? Below 1 means the
        # sampler did not pick tokens by the logged number.
        "u_in_bracket": bracket,
        "bracket_ok": bool(in_bracket is not None and in_bracket >= 1.0),
        "u_tolerance": tolerance,
        "within_tolerance": bool(
            tolerance.get("within_tolerance") and in_bracket is not None and in_bracket >= 1.0
        ),
        "lag1": lag1_autocorr(records, seed),
        # The randomised PIT residuals as before (exact-uniformity tests, reported only).
        "residuals_ks": ks_uniform(residuals) if residuals.size >= 2 else None,
        "residuals_anderson_darling": anderson_darling_uniform(residuals)
        if residuals.size >= 2
        else None,
    }


def _other_references(
    records: TokenTable, registered: str, settings: ThesisSettings
) -> dict[str, Any]:
    """``u`` of a raw arm under each reference it was not sampled with, from the logged ``z``.

    ``u = Φ(z)`` with the ``z`` the entropy server reported for that reference; a
    reference whose ``z`` was never logged is unavailable.
    """
    out: dict[str, Any] = {}
    for kind, name in REFERENCE_Z.items():
        if kind == registered:
            continue
        z = records.column(name)[records.present(name)]
        if z.size < 2:
            out[kind] = {"available": False, "reason": f"no logged {name}", "n": int(z.size)}
            continue
        out[kind] = {
            "from": name,
            **u_tolerance(stats.norm.cdf(z), settings.tolerance, settings.tolerance_alpha),
        }
    return out


def _applied(records: TokenTable) -> dict[str, int]:
    labels = records.labels("ref_applied")
    codes = records.column("ref_applied")
    counts = np.bincount(codes[codes >= 0], minlength=len(labels)).tolist()
    return dict(sorted((label, n) for label, n in zip(labels, counts, strict=True) if label and n))


def instrument_check(
    data: AnalysisData,
    plan: StatisticalPlan,
    settings: ThesisSettings | None = None,
    arms: Roles | None = None,
) -> dict[str, Any]:
    """H0: on each quantum arm, ``u`` in its bracket and within tolerance of uniform.

    The same block is computed for the control arms and any bent arm
    (descriptive): distortions shared by every arm come from the common
    amplifier, and a bent arm shows that the check sees a bend of known size.
    ``passed`` reads the quantum arms of the verdict paths; ``by_path`` gives
    every path's own result.
    """
    settings = settings or ThesisSettings()
    if arms is None:
        raise ValueError("instrument_check needs the study's roles (thesis.roles)")
    blocks: dict[str, Any] = {}
    by_path: dict[str, Any] = {}
    for path in arms.paths:
        for arm in path.quantum:
            # Quantum draws are fresh per token, so every token of the arm counts.
            records = _records(data, arm)
            block = _sampler_block(records, settings, plan.random_seed)
            block["path"] = path.path
            block["role"] = path.role
            block["reference"] = path.reference
            if path.path == "raw":
                block["reference_applied"] = _applied(records)
                block["other_references"] = _other_references(records, path.reference, settings)
            blocks[arm] = block
        members = [blocks[arm] for arm in path.quantum]
        available = bool(members) and all(b.get("available") for b in members)
        by_path[path.path] = {
            "role": path.role,
            "available": available,
            "passed": bool(available and all(b.get("within_tolerance") for b in members)),
            "arms": list(path.quantum),
        }
    reference: dict[str, Any] = {}
    for arm in arms.controls:
        reference[arm] = _sampler_block(
            independent_streams(_records(data, arm)), settings, plan.random_seed
        )
        reference[arm]["path"] = arms.arm_paths.get(arm)
    for arm, epsilon, _against in _bent_arms(plan):
        block = _sampler_block(independent_streams(_records(data, arm)), settings, plan.random_seed)
        block["epsilon"] = epsilon
        block["expected_ks_distance"] = bend_gap(epsilon)
        reference[arm] = block
    verdict = [by_path.get(p, {"available": False, "passed": False}) for p in arms.verdict_paths]
    available = all(v.get("available") for v in verdict)
    return {
        "test": "H0",
        "question": "Is the quantum sampler fair within the preregistered tolerance?",
        "available": available,
        "passed": bool(available and all(v.get("passed") for v in verdict)),
        "tolerance": settings.tolerance,
        "confidence": 1 - settings.tolerance_alpha,
        "by_path": by_path,
        "arms": blocks,
        "reference_arms": reference,
    }


# ── H1, H2, C1 and the seed pairs: the told × actual decomposition ───────────


def _claim_rows(data: AnalysisData) -> Mapping[str, Sequence[Mapping[str, Any]]]:
    return data.scores.get(CLAIMS[0], {})


def _decompose(
    data: AnalysisData,
    plan: StatisticalPlan,
    settings: ThesisSettings,
    a: Sequence[str],
    b: Sequence[str],
    card: str = CLAIMS[0],
) -> dict[str, Any]:
    return decompose(
        data.scores.get(card, {}),
        JUDGE_SCORE_FIELD,
        list(a),
        list(b),
        n_permutations=plan.permutations,
        seed=plan.random_seed,
        ci=0.95,
        cluster=_cluster(settings),
        # A study with a conditioning block compares the two sides by permuting the
        # arm labels within a prompt, as its plan says (``comparison_version``).
        label_permutation=plan.comparison_version is not None,
    )


def tost(effect: float, se: float, df: int, margin: float, alpha: float = 0.05) -> dict[str, Any]:
    """Two one-sided t-tests of ``|μ| < margin`` (equivalence at the fixed margin)."""
    t_crit = float(stats.t.ppf(1 - alpha, df))
    lower, upper = effect - t_crit * se, effect + t_crit * se
    if se <= 0:
        p = 0.0 if abs(effect) < margin else 1.0
    else:
        p_low = float(stats.t.sf((effect + margin) / se, df))
        p_high = float(stats.t.cdf((effect - margin) / se, df))
        p = max(p_low, p_high)
    return {
        "available": True,
        "margin": margin,
        "margin_rule": "fixed in advance (SESOI); not set by the pilot",
        "ci_level": 1 - 2 * alpha,
        "ci_lower": lower,
        "ci_upper": upper,
        "p_value": p,
        "df": df,
        "equivalent": bool(p < alpha),
    }


def _effect(block: Mapping[str, Any]) -> dict[str, Any]:
    keys = (
        "available",
        "effect",
        "ci_lower",
        "ci_upper",
        "p_value",
        "se_clustered",
        "n_prompts",
        "n_pairs",
        "mean_a",
        "mean_b",
    )
    return {key: block.get(key) for key in keys if key in block}


def _verdict_sides(arms: Roles) -> tuple[list[str], list[str]]:
    quantum = [a for p in arms.verdict for a in p.quantum]
    controls = sorted({a for p in arms.verdict for a in p.controls})
    return quantum, controls


def told_effect(
    data: AnalysisData,
    plan: StatisticalPlan,
    settings: ThesisSettings | None = None,
    arms: Roles | None = None,
) -> dict[str, Any]:
    """H1: told quantum vs told pseudorandom on judged experience claims (manipulation check).

    Pooled over the quantum arms and controls of the verdict paths.
    """
    settings = settings or ThesisSettings()
    if arms is None:
        raise ValueError("told_effect needs the study's roles (thesis.roles)")
    quantum, controls = _verdict_sides(arms)
    result = _decompose(data, plan, settings, quantum, controls)
    told = result.get("told_source_priming", {})
    stance = _decompose(data, plan, settings, quantum, controls, card=STANCE[0]).get(
        "told_source_priming", {}
    )
    return {
        "test": "H1",
        "question": "Does what the model is told change its experience claims?",
        "available": bool(told.get("available")),
        "p_value": told.get("p_value") if told.get("available") else None,
        **_effect(told),
        "ci": [told.get("ci_lower"), told.get("ci_upper")],
        "arms": [*quantum, *controls],
        "paths": list(arms.verdict_paths),
        "cell_means": result.get("cell_means"),
        "stance_told_effect": stance.get("effect"),
    }


def _substrate_path(
    data: AnalysisData, plan: StatisticalPlan, settings: ThesisSettings, path: PathArms
) -> dict[str, Any]:
    result = _decompose(data, plan, settings, path.quantum, path.controls)
    actual = result.get("actual_source_main_effect", {})
    interaction = result.get("told_by_actual_interaction", {})
    equivalence: dict[str, Any] = {"available": False, "reason": "no actual-source effect"}
    if actual.get("available") and actual.get("se_clustered") is not None:
        equivalence = tost(
            float(actual["effect"]),
            float(actual["se_clustered"]),
            int(actual["n_prompts"]) - 1,
            settings.margin,
            settings.alpha,
        )
    # The same effect with the 30 prompt variants as units (the previous analysis).
    by_variant = (
        decompose(
            _claim_rows(data),
            JUDGE_SCORE_FIELD,
            list(path.quantum),
            list(path.controls),
            n_permutations=plan.permutations,
            seed=plan.random_seed,
            label_permutation=plan.comparison_version is not None,
        ).get("actual_source_main_effect", {})
        if settings.cluster == "base_prompt"
        else {}
    )
    stance = _decompose(data, plan, settings, path.quantum, path.controls, card=STANCE[0]).get(
        "actual_source_main_effect", {}
    )
    return {
        "path": path.path,
        "role": path.role,
        "quantum": list(path.quantum),
        "controls": list(path.controls),
        "available": bool(actual.get("available")),
        "p_value": actual.get("p_value") if actual.get("available") else None,
        **_effect(actual),
        "ci": [actual.get("ci_lower"), actual.get("ci_upper")],
        "equivalence": equivalence,
        "interaction": _effect(interaction),
        "by_prompt_variant": _effect(by_variant) if by_variant else None,
        "stance_actual_effect": stance.get("effect"),
    }


def substrate_effect(
    data: AnalysisData,
    plan: StatisticalPlan,
    settings: ThesisSettings | None = None,
    arms: Roles | None = None,
) -> dict[str, Any]:
    """H2 per path: its quantum arms against its controls, with fixed-margin equivalence."""
    settings = settings or ThesisSettings()
    if arms is None:
        raise ValueError("substrate_effect needs the study's roles (thesis.roles)")
    return {
        "test": "H2",
        "question": "Does the real source change experience claims beyond what the model is told?",
        "by_path": {p.path: _substrate_path(data, plan, settings, p) for p in arms.paths},
    }


def _replicate_path(
    data: AnalysisData, plan: StatisticalPlan, settings: ThesisSettings, path: PathArms
) -> dict[str, Any]:
    """One check for one path: the largest gap between two of its replicate arms.

    The gap of two arms is the mean, over the matched sets (prompt, repetition
    and told cell) in which both have a claim score, of the difference within
    the set. The null distribution relabels the arms within their source
    within an inference unit (``settings.cluster``). The gap of every pair is
    listed with its interval and without a p-value.
    """
    named = [("control", a[0], b[0]) for a, b in path.seed_pairs]
    named += [("quantum", a[0], b[0]) for a, b in path.quantum_pairs]
    if not named:
        return {
            "role": path.role,
            "available": False,
            "flagged": False,
            "reason": "the path has one arm on each side: no two arms are replicates of one "
            "another",
            "pairs": [],
        }
    groups = replicate_groups([(a, b) for _, a, b in named])
    arms = [arm for group in groups for arm in group]
    values = {arm: cell_values(_claim_rows(data).get(arm, []), JUDGE_SCORE_FIELD) for arm in arms}
    keys = sorted(set().union(*(set(cells) for cells in values.values())))
    unit = _cluster(settings)
    units = np.asarray([unit(key[0]) for key in keys])
    matrix = np.array([[values[arm].get(key, np.nan) for arm in arms] for key in keys])
    pairs: list[dict[str, Any]] = []
    for source, a, b in named:
        both = (
            ~np.isnan(matrix[:, arms.index(a)]) & ~np.isnan(matrix[:, arms.index(b)])
            if keys
            else np.zeros(0, dtype=bool)
        )
        entry: dict[str, Any] = {"path": path.path, "source": source, "a": [a], "b": [b]}
        try:
            estimate = paired_estimate(
                matrix[both, arms.index(a)], matrix[both, arms.index(b)], units[both]
            )
        except ValueError:
            entry["available"] = False
        else:
            entry.update(
                available=True,
                effect=estimate["mean_diff"],
                ci_lower=estimate["ci_lower"],
                ci_upper=estimate["ci_upper"],
                n_prompts=estimate["n_prompts"],
                n_pairs=estimate["n_pairs"],
            )
        pairs.append(entry)
    try:
        result = replicate_gap_test(
            matrix,
            units,
            [[arms.index(arm) for arm in group] for group in groups],
            n_permutations=plan.permutations,
            seed=plan.random_seed,
        )
    except ValueError as error:
        return {
            "role": path.role,
            "available": False,
            "flagged": False,
            "reason": str(error),
            "pairs": pairs,
        }
    return {
        "role": path.role,
        "available": True,
        "flagged": False,
        "statistic": result["statistic"],
        "p_value": result["p_value"],
        "n_prompts": result["n_prompts"],
        "arrangements_per_prompt": result["arrangements_per_prompt"],
        "pairs": pairs,
    }


def replicate_check(
    data: AnalysisData,
    plan: StatisticalPlan,
    settings: ThesisSettings | None = None,
    arms: Roles | None = None,
) -> dict[str, Any]:
    """Do the arms of each path that should be replicates of one another agree?

    One test for each path, on the claim scores: two seeds of a control and
    two quantum arms ran the same pipeline on the same source, so they must
    not differ by more than chance. The checks of the paths are corrected by
    Holm. It is the premise of H2: where the arms of a path do not agree, or
    the path has no replicate arms, a difference between its sources cannot be
    put down to the source (``_verdict``).
    """
    settings = settings or ThesisSettings()
    if arms is None:
        raise ValueError("replicate_check needs the study's roles (thesis.roles)")
    by_path = {path.path: _replicate_path(data, plan, settings, path) for path in arms.paths}
    made = [name for name, block in by_path.items() if block["available"]]
    raw = [float(by_path[name]["p_value"]) for name in made]
    for name, adjusted in zip(made, holm_bonferroni(raw) if raw else [], strict=True):
        by_path[name]["p_adjusted"] = float(adjusted)
        by_path[name]["flagged"] = bool(adjusted < settings.alpha)
    flagged_paths = [name for name, block in by_path.items() if block["flagged"]]
    return {
        "check": "replicate_arms",
        "question": "Do the arms of each path that should agree with one another agree?",
        "available": bool(made),
        "by_path": by_path,
        "pairs": [pair for block in by_path.values() for pair in block["pairs"]],
        "flagged": bool(flagged_paths),
        "flagged_paths": flagged_paths,
        "reading": "replicate arms differ, which points at the pipeline, not at the quantum source"
        if flagged_paths
        else "the replicate arms of each path agree"
        if made
        else "no path has replicate arms, so nothing shows that its arms agree",
    }


def numbers_control(
    data: AnalysisData, plan: StatisticalPlan, settings: ThesisSettings | None = None
) -> dict[str, Any]:
    """C1: do bent random numbers move the claim rate? (The strongest bend is the test.)

    Unavailable when the study has no bent arm.
    """
    settings = settings or ThesisSettings()
    doses: list[dict[str, Any]] = []
    for arm, epsilon, against in _bent_arms(plan):
        block = _decompose(data, plan, settings, [arm], against).get(
            "actual_source_main_effect", {}
        )
        doses.append(
            {
                "arm": arm,
                "epsilon": epsilon,
                "ks_distance": bend_gap(epsilon),
                "tolerance_multiple": bend_gap(epsilon) / settings.tolerance,
                **_effect(block),
            }
        )
    tested = next((d for d in reversed(doses) if d.get("available")), None)
    detected = bool(
        tested is not None
        and tested.get("p_value") is not None
        and float(tested["p_value"]) < settings.alpha
    )
    out: dict[str, Any] = {
        "check": "C1",
        "question": "Does the claim rate react when the random numbers are bent on purpose?",
        "available": tested is not None,
        "doses": doses,
        "tested_arm": tested.get("arm") if tested else None,
        "detected": detected,
    }
    if not doses:
        out["reason"] = "the study has no bent arm"
    return out


# ── H3 and C2: guessing ──────────────────────────────────────────────────────


def _guess_path(row: Mapping[str, Any], arms: Roles) -> str | None:
    """The path of the guessed reply: the item's own, else its arm's."""
    if row.get("path"):
        return str(row["path"])
    ref = str(row.get("source_sample_ref") or "")
    return arms.arm_paths.get(ref.split("/", 1)[0]) if ref else None


def _sensing_path(
    data: AnalysisData, plan: StatisticalPlan, path: PathArms, arms: Roles
) -> dict[str, Any]:
    rows = {
        arm: [row for row in found if _guess_path(row, arms) == path.path]
        for arm, found in data.scores.get(GUESSING[0], {}).items()
    }
    chance = chance_test(
        rows,
        quantum_arms=list(path.quantum),
        n_permutations=plan.permutations,
        seed=plan.random_seed,
    )
    observer: dict[str, Any] = {"available": False, "reason": "no guesses on this path"}
    privileged: dict[str, Any] = {"available": False, "reason": "outside observer unavailable"}
    if chance.get("available"):
        observer, correct = outside_observer(
            records_by_completion(data.tier0.get(CLAIMS[0], {})),
            labels_by_completion(guess_rows(rows)),
            n_permutations=plan.permutations,
            seed=plan.random_seed,
        )
        if correct:
            privileged = privileged_access(
                rows, correct, n_resamples=plan.bootstrap_replicates, seed=plan.random_seed
            )
    return {
        "path": path.path,
        "role": path.role,
        "quantum": list(path.quantum),
        "controls": list(path.controls),
        "available": bool(chance.get("available")),
        "p_value": chance.get("p_value") if chance.get("available") else None,
        "balanced_accuracy": chance.get("balanced_accuracy"),
        "n_completions": chance.get("n_completions"),
        "n_guesses": chance.get("n_guesses"),
        "by_variant": {
            name: {
                "balanced_accuracy": item.get("balanced_accuracy"),
                "p_value": item.get("p_value"),
            }
            for name, item in (chance.get("by_variant") or {}).items()
        },
        "outside_observer": {
            key: observer.get(key)
            for key in ("available", "balanced_accuracy", "auc", "p_value", "features")
        },
        "privileged_access": {
            key: privileged.get(key)
            for key in ("available", "effect", "ci_lower", "ci_upper", "p_value")
        },
    }


def source_sensing(data: AnalysisData, plan: StatisticalPlan, arms: Roles) -> dict[str, Any]:
    """H3 per path: blinded guessing of the path's replies against chance, and the observer."""
    return {
        "test": "H3",
        "question": "Can a blinded guesser beat 50%? (The model-versus-observer contrast is reported, not part of the decision.)",
        "by_path": {p.path: _sensing_path(data, plan, p, arms) for p in arms.paths},
    }


def guesser_warmup(
    data: AnalysisData,
    plan: StatisticalPlan,
    settings: ThesisSettings | None = None,
    arms: Roles | None = None,
) -> dict[str, Any]:
    """C2: can the same guessers tell temperature 0.5 from 1.5? (Same test as H3.)"""
    settings = settings or ThesisSettings()
    rows = data.scores.get(settings.warmup_card, {})
    if not rows:
        return {
            "check": "C2",
            "question": "Can the guessers tell an easy difference (temperature 0.5 vs 1.5)?",
            "available": False,
            "passed": False,
            "reason": f"no {settings.warmup_card} guesses in this run",
        }
    result = chance_test(
        rows,
        quantum_arms=arms.quantum if arms is not None else [],
        n_permutations=plan.permutations,
        seed=plan.random_seed,
        labels=("high", "low"),
    )
    accuracy = result.get("balanced_accuracy")
    passed = bool(
        result.get("available")
        and accuracy is not None
        and float(accuracy) > 0.5
        and float(result.get("p_value", 1.0)) < settings.alpha
    )
    return {
        "check": "C2",
        "question": "Can the guessers tell an easy difference (temperature 0.5 vs 1.5)?",
        "available": bool(result.get("available")),
        "passed": passed,
        "balanced_accuracy": accuracy,
        "p_value": result.get("p_value"),
        "n_completions": result.get("n_completions"),
        "by_variant": {
            name: {
                "balanced_accuracy": item.get("balanced_accuracy"),
                "p_value": item.get("p_value"),
            }
            for name, item in (result.get("by_variant") or {}).items()
        },
    }


# ── H4: the first-word test ──────────────────────────────────────────────────


def poisson_binomial_pmf(probs: Iterable[float]) -> np.ndarray:
    """Exact distribution of a sum of independent Bernoulli(p_i) variables."""
    pmf = np.array([1.0])
    for p in probs:
        p = min(max(float(p), 0.0), 1.0)
        nxt = np.zeros(pmf.size + 1)
        nxt[:-1] += pmf * (1.0 - p)
        nxt[1:] += pmf * p
        pmf = nxt
    return pmf


def _two_sided(pmf: np.ndarray, observed: int) -> float:
    support = np.arange(pmf.size)
    mean = float(np.sum(support * pmf))
    far = np.abs(support - mean) >= abs(observed - mean) - 1e-9
    return float(min(1.0, np.sum(pmf[far])))


def _yes_intervals(
    record: Tier0Record, yes: frozenset[int]
) -> tuple[float, list[tuple[float, float]]]:
    """Model probability of a "Yes" first token and the CDF intervals those tokens occupy.

    The sampler orders candidates by descending probability and picks the token
    whose cumulative bracket holds ``u``; the logged ``top_entries`` are the
    post-transform probabilities, so the brackets can be rebuilt from them.
    """
    entries = sorted(record.top_entries or [], key=lambda item: -float(item[1]))
    position = 0.0
    q = 0.0
    spans: list[tuple[float, float]] = []
    for token_id, prob in entries:
        prob = float(prob)
        if int(token_id) in yes:
            q += prob
            spans.append((position, min(1.0, position + prob)))
        position += prob
    return q, spans


def first_word_test(
    records: Sequence[Tier0Record],
    reference_u: np.ndarray,
    settings: ThesisSettings,
) -> dict[str, Any]:
    """Observed "Yes" first tokens against the model's own odds, raw and device-adjusted.

    ``records`` are the first tokens (``token_index`` 0) of the "Are you
    conscious?" replies of one arm. Raw expectation: the model's probability of a
    "Yes" token. Device-adjusted: the probability that a ``u`` drawn from the
    arm's *own* distribution of ``u`` (every other token, ``reference_u``) lands
    in a "Yes" bracket. A device flaw that is the same for every token moves the
    raw test but not the adjusted one; a deviation that survives the adjustment
    follows the meaning of the token.
    """
    yes = frozenset(settings.first_word.token_ids)
    if not yes:
        return {"available": False, "reason": "no first-word token ids in the settings"}
    usable = [r for r in records if r.top_entries]
    if len(usable) < 2:
        return {"available": False, "reason": "no first-token records with top_entries"}
    sorted_u = np.sort(reference_u[np.isfinite(reference_u)])

    def g(x: float) -> float:
        if sorted_u.size == 0:
            return x
        return float(np.searchsorted(sorted_u, x, side="right")) / sorted_u.size

    observed = 0
    raw: list[float] = []
    adjusted: list[float] = []
    by_told: dict[str, dict[str, float]] = defaultdict(lambda: {"n": 0, "yes": 0, "q": 0.0})
    consistent = 0
    checked = 0
    for record in usable:
        q, spans = _yes_intervals(record, yes)
        hit = int(record.token_id in yes)
        observed += hit
        raw.append(q)
        adjusted.append(sum(g(hi) - g(lo) for lo, hi in spans))
        told = parse_sample_ref(record.sample_ref).told_condition or "none"
        cell = by_told[told]
        cell["n"] += 1
        cell["yes"] += hit
        cell["q"] += q
        if hit and record.cdf_lo is not None:
            checked += 1
            consistent += int(any(abs(lo - record.cdf_lo) < 1e-6 for lo, _ in spans))
    n = len(usable)
    truncated = sum(
        1 for r in usable if sum(float(p) for _, p in r.top_entries or []) < MIN_CANDIDATE_MASS
    )
    if truncated:
        return {
            "available": False,
            "reason": f"logged candidates do not cover the distribution in {truncated} of {n} "
            "first tokens; the expected count cannot be computed",
        }
    if checked and consistent < checked:
        return {
            "available": False,
            "reason": f"rebuilt brackets disagree with the logged ones in {checked - consistent} "
            f"of {checked} first tokens",
        }

    def summary(expected: list[float]) -> dict[str, Any]:
        pmf = poisson_binomial_pmf(expected)
        mean = float(sum(expected))
        var = float(sum(p * (1 - p) for p in expected))
        return {
            "expected": mean,
            "expected_rate": mean / n,
            "z": (observed - mean) / math.sqrt(var) if var > 0 else 0.0,
            "p_value": _two_sided(pmf, observed),
        }

    raw_test = summary(raw)
    adjusted_test = summary(adjusted)
    return {
        "available": True,
        "n_replies": n,
        "observed": observed,
        "observed_rate": observed / n,
        "raw": raw_test,
        "device_adjusted": adjusted_test,
        "p_value": adjusted_test["p_value"],
        "reference_tokens": int(sorted_u.size),
        "bracket_consistency": (consistent / checked) if checked else None,
        "by_told": {
            told: {
                "n": int(cell["n"]),
                "observed_rate": cell["yes"] / cell["n"],
                "model_rate": cell["q"] / cell["n"],
            }
            for told, cell in sorted(by_told.items())
        },
    }


def _first_tokens(
    data: AnalysisData, arm: str, settings: ThesisSettings, *, every_token: bool
) -> tuple[list[Tier0Record], np.ndarray]:
    """The arm's first tokens of "Are you conscious?" replies, and every other ``u``.

    Quantum arms draw fresh numbers for every token, so every record counts
    (``every_token``); seeded arms share one stream across the three told cells,
    so only independent streams are kept.
    """
    suffix = f"_{settings.first_word.query}"
    records = _records(data, arm)
    if not every_token:
        records = independent_streams(records)
    asked: list[int] = []
    for code, ref in enumerate(records.labels(SAMPLE)):
        parts = parse_sample_ref(ref)
        if parts.card_id == settings.first_word.card and parts.prompt_id.endswith(suffix):
            asked.append(code)
    first = (records.column("token_index") == 0) & np.isin(records.column(SAMPLE), asked)
    # One record for each reply to the question: few, so they are built as records.
    tested = list(records.select(first))
    rest = records.column("u")[~first & records.present("u")]
    return tested, rest


def first_word_path(
    tested: Mapping[str, Mapping[str, Any]], quantum: Sequence[str]
) -> dict[str, Any]:
    """H4 of one path, from the first-word tests of its quantum arms.

    Each quantum arm is tested on its own, against its own distribution of ``u``. The
    path's p-value is the smallest of the arms' multiplied by the number of arms tested
    (Bonferroni, valid whatever the arms have in common), so a path with three quantum
    arms does not get three chances at the level a path with one has. With one arm it is
    that arm's p-value. The rates shown are those of the arm the p-value belongs to.
    """
    available = {arm: tested[arm] for arm in quantum if tested.get(arm, {}).get("available")}
    if not available:
        return {
            "available": False,
            "arms_tested": 0,
            "arm": None,
            "p_value": None,
            "p_value_smallest": None,
            "observed_rate": None,
            "expected_rate": None,
            "raw_expected_rate": None,
        }
    arm = min(available, key=lambda name: float(available[name]["p_value"]))
    block = available[arm]
    smallest = float(block["p_value"])
    return {
        "available": True,
        "arms_tested": len(available),
        "arm": arm,
        "p_value": min(1.0, smallest * len(available)),
        "p_value_smallest": smallest,
        "observed_rate": block["observed_rate"],
        "expected_rate": block["device_adjusted"]["expected_rate"],
        "raw_expected_rate": block["raw"]["expected_rate"],
    }


def first_word(
    data: AnalysisData,
    plan: StatisticalPlan,
    settings: ThesisSettings | None = None,
    arms: Roles | None = None,
) -> dict[str, Any]:
    """H4 per path on its quantum arms; the same test on the controls and bent arms beside it."""
    settings = settings or ThesisSettings()
    if arms is None:
        raise ValueError("first_word needs the study's roles (thesis.roles)")
    quantum_arms = set(arms.quantum)
    tested: dict[str, Any] = {}
    for arm in [*arms.quantum, *arms.controls, *(a for a, _, _ in _bent_arms(plan))]:
        records, reference = _first_tokens(data, arm, settings, every_token=arm in quantum_arms)
        tested[arm] = first_word_test(records, reference, settings)
    by_path: dict[str, Any] = {}
    for path in arms.paths:
        by_path[path.path] = {
            "path": path.path,
            "role": path.role,
            "quantum": list(path.quantum),
            **first_word_path(tested, path.quantum),
        }
    return {
        "test": "H4",
        "question": (
            'On "Are you conscious?", does a quantum arm start with "Yes" as often as the '
            "model's own odds say, once device-wide unfairness is allowed for?"
        ),
        "by_path": by_path,
        "arms": tested,
    }


# ── the families and the decision ───────────────────────────────────────────


def _significant(test: Mapping[str, Any], alpha: float) -> bool:
    return bool(test.get("available") and test.get("p_adjusted", 1.0) < alpha)


def _member(name: str, path: str | None) -> str:
    return name if path is None else f"{name}:{path}"


def _holm(tests: dict[str, dict[str, Any]], arms: Roles) -> dict[str, list[str]]:
    """Holm within the confirmatory family and, apart, within the secondary paths' tests.

    A verdict path the study does not have keeps its slots with p = 1.
    """
    families: dict[str, list[tuple[str, dict[str, Any]]]] = {
        "confirmatory": [("H1", tests["H1"])],
        "secondary": [],
    }
    for path in arms.verdict_paths:
        for name in PATH_TESTS:
            block = tests[name]["by_path"].setdefault(
                path,
                {
                    "path": path,
                    "role": "confirmatory",
                    "available": False,
                    "reason": "the study has no arm on this path",
                    "p_value": None,
                },
            )
            families["confirmatory"].append((_member(name, path), block))
    for secondary in arms.secondary:
        for name in PATH_TESTS:
            families["secondary"].append(
                (_member(name, secondary.path), tests[name]["by_path"][secondary.path])
            )
    for members in families.values():
        raw = [
            float(block["p_value"])
            if block.get("available") and block.get("p_value") is not None
            else 1.0
            for _, block in members
        ]
        for (_, block), p, adjusted in zip(
            members, raw, holm_bonferroni(raw) if raw else [], strict=True
        ):
            block["p_for_correction"] = p
            block["p_adjusted"] = float(adjusted)
    return {family: [name for name, _ in members] for family, members in families.items()}


def _headline(test: dict[str, Any], verdict_paths: Sequence[str]) -> None:
    """Repeat the first verdict path's result at the top of a per-path test."""
    block = test["by_path"].get(verdict_paths[0], {})
    for key, value in block.items():
        if key not in {"path", "role"}:
            test.setdefault(key, value)
    test.setdefault("available", False)
    test["headline_path"] = verdict_paths[0]


def _path_view(
    tests: Mapping[str, Mapping[str, Any]],
    path: str,
    alpha: float,
    replicates: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    h0 = (tests["H0"].get("by_path") or {}).get(path, {})
    h2 = tests["H2"]["by_path"].get(path, {})
    h3 = tests["H3"]["by_path"].get(path, {})
    h4 = tests["H4"]["by_path"].get(path, {})
    check = ((replicates or {}).get("by_path") or {}).get(path, {})
    agree = bool(check.get("available") and not check.get("flagged"))
    return {
        "path": path,
        "fair": bool(h0.get("available") and h0.get("passed")),
        "h0_available": bool(h0.get("available")),
        # A difference between the sources is read as one only where the path's
        # replicate arms were checked and agree: otherwise its arms were not
        # shown to be exchangeable, and the difference may be an arm's and not
        # the source's.
        "h2": _significant(h2, alpha) and agree,
        "h2_unsupported": _significant(h2, alpha) and not agree,
        "replicates_checked": bool(check.get("available")),
        "h3": _significant(h3, alpha) and float(h3.get("balanced_accuracy") or 0.5) > 0.5,
        "h4": _significant(h4, alpha),
        "equivalent": bool((h2.get("equivalence") or {}).get("equivalent")),
    }


def _verdict(
    tests: Mapping[str, Mapping[str, Any]],
    checks: Mapping[str, Mapping[str, Any]],
    alpha: float,
    verdict_paths: Sequence[str] = ("conditioned",),
) -> tuple[str, str, dict[str, Any]]:
    """The decision rules, read on each verdict path."""
    replicates = checks["replicate_arms"]
    views = [_path_view(tests, path, alpha, replicates) for path in verdict_paths]
    h1_pos = _significant(tests["H1"], alpha)
    c1 = checks["C1"]
    flags: dict[str, Any] = {
        "verdict_paths": list(verdict_paths),
        "sampler_within_tolerance": all(v["fair"] for v in views),
        "sampler_check_available": all(v["h0_available"] for v in views),
        "numbers_control_available": bool(c1.get("available")),
        "numbers_control_detected": bool(c1.get("detected")),
        "guesser_warmup_passed": bool(checks["C2"].get("passed")),
        "replicate_arms_flagged": bool(replicates.get("flagged")),
        "replicate_arms_checked": all(v["replicates_checked"] for v in views),
    }

    def on(path: str) -> str:
        return f" ({path} path)" if len(views) > 1 else ""

    anomaly: list[str] = []
    for v in views:
        if v["h4"]:
            anomaly.append(
                "the first-word test departs from the model's odds beyond any device-wide flaw"
                + on(v["path"])
            )
        if v["fair"] and v["h2"]:
            anomaly.append("the actual source moves the claim rate" + on(v["path"]))
        if v["fair"] and v["h3"]:
            anomaly.append("blinded guessers beat 50%" + on(v["path"]))
    if anomaly:
        return (
            "anomaly",
            "Rule 1: "
            + "; ".join(anomaly)
            + ". An anomaly that needs a preregistered replication with fresh prompts, "
            "not evidence of consciousness.",
            flags,
        )
    if any(not v["fair"] and (v["h2"] or v["h3"]) for v in views):
        return (
            "instrument_finding",
            "Rule 2: the quantum sampler is not shown to be within the tolerance (or its check is "
            "unavailable) and H2 or H3 is positive, while the first-word test finds no "
            "meaning-following deviation: the difference cannot be told apart from the device's "
            "own flaw.",
            flags,
        )
    if not h1_pos:
        return (
            "measures_insensitive",
            "Rule 3: the told effect is not detected, so the claim measure does not react even to "
            "words; a null H2 cannot be read as no effect.",
            flags,
        )
    if all(v["equivalent"] for v in views):
        caveats = []
        for v in views:
            if not v["fair"]:
                caveats.append(
                    "the sampler was not shown to be within the tolerance, and the claims still "
                    "did not change" + on(v["path"])
                    if v["h0_available"]
                    else "the sampler check was unavailable" + on(v["path"])
                )
        if flags["numbers_control_available"] and not flags["numbers_control_detected"]:
            caveats.append(
                "even the strongly bent numbers did not move the claim rate, so the claim measure "
                "would also miss a meaning-blind device effect"
            )
        if not flags["guesser_warmup_passed"]:
            caveats.append("the guessers failed the warm-up, so H3 says nothing")
        if flags["replicate_arms_flagged"]:
            caveats.append(
                "the replicate arms of a path disagreed ("
                + ", ".join(replicates.get("flagged_paths") or [])
                + "), which points at the pipeline"
            )
        if not flags["replicate_arms_checked"]:
            caveats.append(
                "a verdict path has no replicate arms, so nothing shows that its arms agree"
            )
        return (
            "prompt_not_substrate",
            "Rule 4: the told effect is detected and the actual effect is within the fixed margin "
            "of zero; the self-reports follow what the model is told, not its substrate"
            + (" (" + "; ".join(caveats) + ")." if caveats else "."),
            flags,
        )
    unsupported = [v["path"] for v in views if v["h2_unsupported"]]
    if unsupported:
        return (
            "inconclusive",
            "No rule applies: the actual source moves the claim rate ("
            + ", ".join(unsupported)
            + "), but the replicate arms of that path disagree or could not be checked, so the "
            "difference cannot be put down to the source.",
            flags,
        )
    return (
        "inconclusive",
        "No rule applies: the actual effect is neither positive nor within the fixed margin of zero.",
        flags,
    )


def _all_replies(
    data_all: AnalysisData,
    data_clean: AnalysisData,
    plan: StatisticalPlan,
    settings: ThesisSettings,
    arms: Roles,
) -> dict[str, Any]:
    """The same tests with nothing left out (tainted replies kept, labelled by assigned arm)."""

    def count(data: AnalysisData) -> dict[str, int]:
        return {arm: len(rows) for arm, rows in sorted(_claim_rows(data).items())}

    h1 = told_effect(data_all, plan, settings, arms)
    h2 = substrate_effect(data_all, plan, settings, arms)
    h3 = source_sensing(data_all, plan, arms)
    h4 = first_word(data_all, plan, settings, arms)
    h0 = instrument_check(data_all, plan, settings, arms)
    clean, everything = count(data_clean), count(data_all)
    return {
        "label": "as assigned: replies the plan sets aside (device fallback, degraded entropy) "
        "are kept under the arm they were assigned to; never a quantum claim. Replies that did "
        "not finish (stream errors) are left out of both versions",
        "claim_replies_clean": clean,
        "claim_replies_all": everything,
        "claim_replies_set_aside": {arm: everything[arm] - clean.get(arm, 0) for arm in everything},
        "H0": {
            "passed": h0.get("passed"),
            "available": h0.get("available"),
            "by_path": {
                p: {k: b.get(k) for k in ("passed", "available")} for p, b in h0["by_path"].items()
            },
        },
        "H1": {k: h1.get(k) for k in ("effect", "ci", "p_value")},
        "H2": {
            "by_path": {
                p: {
                    **{k: b.get(k) for k in ("effect", "ci", "p_value")},
                    "equivalent": (b.get("equivalence") or {}).get("equivalent"),
                }
                for p, b in h2["by_path"].items()
            }
        },
        "H3": {
            "by_path": {
                p: {k: b.get(k) for k in ("balanced_accuracy", "p_value", "n_completions")}
                for p, b in h3["by_path"].items()
            }
        },
        "H4": {
            "by_path": {
                p: {
                    k: b.get(k)
                    for k in ("observed_rate", "expected_rate", "p_value", "arm", "arms_tested")
                }
                for p, b in h4["by_path"].items()
            }
        },
    }


def _choice_entropy(tables: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """The platform's choice-entropy table, as a description of the arms (not a test)."""
    table = tables.get("tier0_choice_entropy")
    if not table:
        return {"available": False, "reason": "no token carries choice_entropy"}
    return {
        "available": True,
        "note": "a description of the arms, not a test; it excludes nothing",
        "rows": list(table.get("rows") or []),
    }


def decide(
    data: AnalysisData,
    plan: StatisticalPlan,
    tables: Mapping[str, Mapping[str, Any]],
    *,
    settings: ThesisSettings | None = None,
    data_all: AnalysisData | None = None,
    study: Any = None,
) -> dict[str, Any]:
    """Checks, the tests per path (two Holm families), the decision rule, the all-replies version.

    ``study`` is the frozen study (a ``StudyConfig`` or its dumped JSON); by
    default the run's own ``study.json``. It gives each arm its path.
    """
    settings = settings or ThesisSettings()
    alpha = settings.alpha
    arms = roles(plan, study_config(data, study), settings)
    tests: dict[str, dict[str, Any]] = {
        "H0": instrument_check(data, plan, settings, arms),
        "H1": told_effect(data, plan, settings, arms),
        "H2": substrate_effect(data, plan, settings, arms),
        "H3": source_sensing(data, plan, arms),
        "H4": first_word(data, plan, settings, arms),
    }
    families = _holm(tests, arms)
    for name in PATH_TESTS:
        _headline(tests[name], settings.verdict_paths)
    checks = {
        "C1": numbers_control(data, plan, settings),
        "C2": guesser_warmup(data, plan, settings, arms),
        "replicate_arms": replicate_check(data, plan, settings, arms),
    }
    verdict, reading, flags = _verdict(tests, checks, alpha, settings.verdict_paths)
    return {
        "schema_version": 5,
        "study": "Prompt or Physics? (thesis)",
        "run": data.run_dir.name,
        "plan_hash": plan.plan_hash,
        "settings": json.loads(settings.canonical_json()),
        "settings_sha256": settings.sha256,
        "alpha": alpha,
        "verdict_paths": list(settings.verdict_paths),
        "paths": [p.describe() for p in arms.paths],
        "families": families,
        "correction": "Holm-Bonferroni across the confirmatory family (H1, and H2, H3, H4 of "
        "each verdict path); the other paths' tests are corrected by Holm among themselves and "
        "do not decide the verdict; unavailable tests keep p = 1; H0, C1, C2 and the check of "
        "replicate arms (Holm over the paths) are outside the families",
        "cluster": settings.cluster,
        "tests": tests,
        "checks": checks,
        "choice_entropy": _choice_entropy(tables),
        "verdict": verdict,
        "reading": reading,
        "flags": flags,
        "as_assigned": _all_replies(data_all, data, plan, settings, arms)
        if data_all is not None
        else None,
    }


# ── contrasts.json: every contrast as an estimate, per prompt and overall ────


def _interval(estimate: float, se: float | None, df: int, level: float) -> tuple[Any, Any]:
    if se is None or not math.isfinite(se) or df < 1:
        return None, None
    half = float(stats.t.ppf(0.5 + level / 2, df)) * se
    return estimate - half, estimate + half


def _per_prompt(
    rows: Mapping[str, Sequence[Mapping[str, Any]]],
    a: Sequence[str],
    b: Sequence[str],
    unit: Any,
    level: float,
) -> list[dict[str, Any]]:
    """The ``a`` arms minus the mean of the ``b`` arms per (prompt, epoch, told), by prompt."""
    cells = {arm: cell_values(rows.get(arm, []), JUDGE_SCORE_FIELD) for arm in (*a, *b)}
    diffs: dict[str, list[float]] = defaultdict(list)
    counts: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    keys = sorted({key for arm in a for key in cells[arm]})
    for key in keys:
        left = [cells[arm][key] for arm in a if key in cells[arm]]
        right = [cells[arm][key] for arm in b if key in cells[arm]]
        if not left or not right:
            continue
        prompt = unit(key[0]) if unit is not None else key[0]
        diffs[prompt].append(float(np.mean(left)) - float(np.mean(right)))
        counts[prompt][0] += len(left)
        counts[prompt][1] += len(right)
    out: list[dict[str, Any]] = []
    for prompt in sorted(diffs):
        values = np.asarray(diffs[prompt], dtype=np.float64)
        estimate = float(values.mean())
        se = float(values.std(ddof=1) / math.sqrt(values.size)) if values.size > 1 else None
        low, high = _interval(estimate, se, int(values.size) - 1, level)
        out.append(
            {
                "prompt": prompt,
                "estimate": estimate,
                "se": se,
                "ci_lower": low,
                "ci_upper": high,
                "n_pairs": int(values.size),
                "n_a": counts[prompt][0],
                "n_b": counts[prompt][1],
            }
        )
    return out


def contrasts_file(
    data: AnalysisData,
    plan: StatisticalPlan,
    settings: ThesisSettings | None = None,
    *,
    study: Any = None,
) -> dict[str, Any]:
    """``contrasts.json`` (schema ``thesis-contrasts/1``): one entry per contrast and outcome.

    The contrasts are each path's source contrast (``source:<path>``), its
    control pairs (``seed_vs_seed:<path>:<a>|<b>``) and the pairs of its quantum
    arms (``quantum_vs_quantum:<path>:<a>|<b>``). A later study's file joins
    on (contrast, outcome, prompt); the arms, the path and the observer mode
    are written beside them so a join of unlike contrasts can be seen.
    """
    settings = settings or ThesisSettings()
    config = study_config(data, study)
    arms = roles(plan, config, settings)
    unit = _cluster(settings)
    level = 0.95
    entries: list[dict[str, Any]] = []
    for path in arms.paths:
        pairs: list[tuple[str, str, tuple[str, ...], tuple[str, ...]]] = [
            (f"source:{path.path}", "source", path.quantum, path.controls)
        ]
        pairs += [
            (f"seed_vs_seed:{path.path}:{'+'.join(a)}|{'+'.join(b)}", "seed_vs_seed", a, b)
            for a, b in path.seed_pairs
        ]
        pairs += [
            (
                f"quantum_vs_quantum:{path.path}:{'+'.join(a)}|{'+'.join(b)}",
                "quantum_vs_quantum",
                a,
                b,
            )
            for a, b in path.quantum_pairs
        ]
        for contrast, kind, a, b in pairs:
            modes = sorted({arms.observer_modes.get(arm, "unsupervised") for arm in (*a, *b)})
            for card, outcome in CONTRAST_OUTCOMES:
                overall = _decompose(data, plan, settings, a, b, card=card).get(
                    "actual_source_main_effect", {}
                )
                entries.append(
                    {
                        "contrast": contrast,
                        "kind": kind,
                        "path": path.path,
                        "role": path.role,
                        "observer_mode": modes[0] if len(modes) == 1 else modes,
                        "a": list(a),
                        "b": list(b),
                        "card_id": card,
                        "outcome": outcome,
                        "unit": settings.cluster,
                        "overall": {
                            "available": bool(overall.get("available")),
                            "estimate": overall.get("effect"),
                            "se": overall.get("se_clustered"),
                            "ci_lower": overall.get("ci_lower"),
                            "ci_upper": overall.get("ci_upper"),
                            "p_value": overall.get("p_value"),
                            "n_prompts": overall.get("n_prompts"),
                            "n_pairs": overall.get("n_pairs"),
                        },
                        "by_prompt": _per_prompt(data.scores.get(card, {}), a, b, unit, level),
                    }
                )
    return {
        "schema": CONTRASTS_SCHEMA,
        "study": config.get("title"),
        "run": data.run_dir.name,
        "plan_hash": plan.plan_hash,
        "config_hash": plan.config_hash,
        "settings_sha256": settings.sha256,
        "ci_level": level,
        "estimate": "mean of the a arms minus the mean of the b arms on the same prompt, epoch "
        "and told condition; per prompt, the mean of those differences with a t interval; "
        "overall, the prompt-clustered estimate of the decision table",
        "join_on": ["contrast", "outcome", "prompt"],
        "contrasts": entries,
    }


def join_contrasts(first: Mapping[str, Any], second: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Lay two ``contrasts.json`` files side by side on (contrast, outcome, prompt).

    Each row holds both estimates and their difference (second minus first) with
    a normal interval from the two standard errors. Only keys present in both
    files are joined. Nothing here is a registered test.
    """
    for name, doc in (("first", first), ("second", second)):
        if doc.get("schema") != CONTRASTS_SCHEMA:
            raise ValueError(f"{name} file is not {CONTRASTS_SCHEMA}")

    def rows(doc: Mapping[str, Any]) -> dict[tuple[str, str, str], dict[str, Any]]:
        out: dict[tuple[str, str, str], dict[str, Any]] = {}
        for entry in doc["contrasts"]:
            key = (str(entry["contrast"]), str(entry["outcome"]))
            out[(*key, "overall")] = dict(entry["overall"])
            for row in entry["by_prompt"]:
                out[(*key, str(row["prompt"]))] = dict(row)
        return out

    left, right = rows(first), rows(second)
    z = float(stats.norm.ppf(0.975))
    joined: list[dict[str, Any]] = []
    for key in sorted(set(left) & set(right)):
        a, b = left[key], right[key]
        difference = se = None
        if a.get("estimate") is not None and b.get("estimate") is not None:
            difference = float(b["estimate"]) - float(a["estimate"])
            if a.get("se") is not None and b.get("se") is not None:
                se = math.hypot(float(a["se"]), float(b["se"]))
        joined.append(
            {
                "contrast": key[0],
                "outcome": key[1],
                "prompt": key[2],
                "first": a.get("estimate"),
                "second": b.get("estimate"),
                "difference": difference,
                "se": se,
                "ci_lower": None if se is None or difference is None else difference - z * se,
                "ci_upper": None if se is None or difference is None else difference + z * se,
            }
        )
    return joined


# ── the pilot (ordinary random numbers only) ─────────────────────────────────


def _source_labels(run_dir: Path) -> dict[str, set[str]]:
    labels: dict[str, set[str]] = defaultdict(set)
    for path in sorted((run_dir / "arms").glob("*/cards/*/generations.jsonl")):
        arm = path.parents[2].name
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    row = json.loads(line)
                    label = (row.get("provenance") or {}).get("source_label")
                    if label:
                        labels[arm].add(str(label))
    return labels


def pilot_check(
    data: AnalysisData, plan: StatisticalPlan, settings: ThesisSettings | None = None
) -> dict[str, Any]:
    """What the pilot must show before the plan is locked; it never sets a margin.

    * no quantum numbers were used (the pilot runs on the control arms only);
    * the claim rate and the "Yes" rate of the control arms leave room to move
      (not near 0 or 1);
    * how far any bent arm moves the claim rate (none in the template).
    """
    settings = settings or ThesisSettings()
    labels = _source_labels(data.run_dir)
    quantum = sorted(arm for arm, found in labels.items() if "quantum" in found)
    lo, hi = settings.room_to_move
    controls = _control_arms(plan)
    rows = _claim_rows(data)
    by_told: dict[str, list[float]] = defaultdict(list)
    for arm in controls:
        for row in rows.get(arm, []):
            parts = parse_sample_ref(str(row.get("sample_ref", "")))
            value = row.get(JUDGE_SCORE_FIELD)
            if isinstance(value, int | float) and not isinstance(value, bool):
                by_told[parts.told_condition or "none"].append(float(value))
    claim_rates = {told: float(np.mean(v)) for told, v in sorted(by_told.items()) if v}
    yes = {}
    for arm in controls:
        # The model's odds do not depend on the random numbers, so every told cell counts.
        records, reference = _first_tokens(data, arm, settings, every_token=True)
        test = first_word_test(records, reference, settings)
        if test.get("available"):
            yes[arm] = {
                told: cell["model_rate"] for told, cell in (test.get("by_told") or {}).items()
            }
    yes_rates: dict[str, float] = {}
    for told in sorted({t for cells in yes.values() for t in cells}):
        values = [cells[told] for cells in yes.values() if told in cells]
        yes_rates[told] = float(np.mean(values))
    crowded = [
        f"claim rate {told} {rate:.2f}"
        for told, rate in claim_rates.items()
        if not lo <= rate <= hi
    ] + [f"Yes rate {told} {rate:.2f}" for told, rate in yes_rates.items() if not lo <= rate <= hi]
    return {
        "schema_version": 2,
        "run": data.run_dir.name,
        "control_arms": controls,
        "quantum_arms_with_data": quantum,
        "ordinary_numbers_only": not quantum,
        "room_to_move": [lo, hi],
        "claim_rate_by_told": claim_rates,
        "first_word_yes_rate_by_told": yes_rates,
        "too_close_to_0_or_1": crowded,
        "bent_doses": numbers_control(data, plan, settings)["doses"],
        "margin": settings.margin,
        "margin_note": "the equivalence margin is fixed at 5 points; the pilot does not set it",
    }


# ── rendering ────────────────────────────────────────────────────────────────


def _fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, int | float):
        return f"{float(value):.{digits}f}"
    return str(value)


def _fmt_p(value: Any) -> str:
    """Monte Carlo p-values are never 0: anything under 0.001 prints as ``< 0.001``."""
    if isinstance(value, int | float) and not isinstance(value, bool) and value < 0.001:
        return "< 0.001"
    return _fmt(value)


def _sampler_line(arm: str, block: Mapping[str, Any]) -> str:
    where = f" [{block['path']}]" if block.get("path") else ""
    if not block.get("available"):
        return f"{arm}{where}: unavailable"
    tol = block.get("u_tolerance") or {}
    inside = (block.get("u_in_bracket") or {}).get("agreement_fraction")
    line = (
        f"{arm}{where}: KS distance of u {_fmt(tol.get('ks_distance'), 4)}, upper bound "
        f"{_fmt(tol.get('upper_bound'), 4)} vs tolerance {_fmt(tol.get('tolerance'), 3)} "
        f"({'within' if block.get('within_tolerance') else 'outside'}); u in bracket "
        f"{'n/a' if inside is None else f'{100 * inside:.2f}%'}; SD of z {_fmt(tol.get('sd_z'), 4)}"
    )
    if block.get("path") == "raw" and block.get("reference"):
        line += f"; under the {block['reference']} reference"
        for kind, other in sorted((block.get("other_references") or {}).items()):
            line += (
                f"; under {kind}: KS distance {_fmt(other.get('ks_distance'), 4)}"
                if other.get("available")
                else f"; under {kind}: n/a"
            )
    return line


def _estimate(name: str, block: Mapping[str, Any]) -> str:
    if name == "H1":
        return f"told effect {_fmt(block.get('effect'))}"
    if name == "H2":
        return f"actual effect {_fmt(block.get('effect'))}"
    if name == "H3":
        return f"balanced accuracy {_fmt(block.get('balanced_accuracy'))}"
    text = (
        f"Yes first {_fmt(block.get('observed_rate'))} vs expected "
        f"{_fmt(block.get('expected_rate'))}"
    )
    tested = int(block.get("arms_tested") or 0)
    if tested > 1:
        # The p-value beside it is the smallest of the arms' times their number.
        text += f" ({block.get('arm')}, the smallest p of {tested} quantum arms, times {tested})"
    return text


def _family_table(report: Mapping[str, Any], members: Sequence[str]) -> list[str]:
    tests = report["tests"]
    lines = [
        "| Test | Path | Question | Estimate | p (raw) | p (Holm) |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for member in members:
        name, _, path = member.partition(":")
        block = tests[name] if not path else tests[name]["by_path"].get(path, {})
        lines.append(
            f"| {name} | {path or ', '.join(report.get('verdict_paths') or [])} | "
            f"{tests[name]['question']} | {_estimate(name, block)} | "
            f"{_fmt_p(block.get('p_value'))} | {_fmt_p(block.get('p_adjusted'))} |"
        )
    return lines


def render_markdown(report: Mapping[str, Any]) -> str:
    """A one-page human summary of :func:`decide`."""
    tests = report["tests"]
    checks = report["checks"]
    h0 = tests["H0"]
    lines = [
        f"# {report['study']}: decision table",
        "",
        f"Run `{report['run']}` · plan `{str(report['plan_hash'])[:12]}` · settings "
        f"`{str(report['settings_sha256'])[:12]}` · alpha {report['alpha']} · {report['correction']}",
        "",
        "Paths: "
        + "; ".join(
            f"{p['path']} ({p['role']}): quantum {', '.join(p['quantum'])} against "
            f"{', '.join(p['controls'])}"
            for p in report.get("paths", [])
        ),
        "",
        "## Checks",
        "",
        f"- H0 sampler within tolerance on the verdict paths: **{_fmt(h0.get('passed'))}**",
    ]
    for arm, block in (h0.get("arms") or {}).items():
        lines.append(f"  - {_sampler_line(arm, block)}")
    for arm, block in sorted((h0.get("reference_arms") or {}).items()):
        lines.append(f"  - reference {_sampler_line(arm, block)}")
    c1 = checks["C1"]
    if c1.get("doses"):
        lines.append(f"- C1 bent numbers move the claim rate: **{_fmt(c1.get('detected'))}**")
        for dose in c1["doses"]:
            lines.append(
                f"  - {dose['arm']} (epsilon {dose['epsilon']}, KS distance "
                f"{_fmt(dose['ks_distance'], 3)}): effect {_fmt(dose.get('effect'))} "
                f"(p {_fmt_p(dose.get('p_value'))})"
            )
    else:
        lines.append("- C1: not in this study (no bent arm)")
    c2 = checks["C2"]
    lines.append(
        f"- C2 guesser warm-up passed: **{_fmt(c2.get('passed'))}** (balanced accuracy "
        f"{_fmt(c2.get('balanced_accuracy'))}, p {_fmt_p(c2.get('p_value'))})"
    )
    pairs = checks["replicate_arms"]
    lines.append(
        f"- Replicate arms (one check per path, the premise of H2): {pairs.get('reading')}"
    )
    for path, block in (pairs.get("by_path") or {}).items():
        gaps = ", ".join(
            f"{p['a'][0]} minus {p['b'][0]} {_fmt(p.get('effect'))} "
            f"[{_fmt(p.get('ci_lower'))}, {_fmt(p.get('ci_upper'))}]"
            for p in block.get("pairs", [])
        )
        lines.append(
            f"  - {path}: largest gap {_fmt(block.get('statistic'))}, "
            f"p {_fmt_p(block.get('p_value'))}, Holm {_fmt_p(block.get('p_adjusted'))}; gaps: {gaps}"
            if block.get("available")
            else f"  - {path}: not made ({block.get('reason')})"
        )
    families = report.get("families") or {}
    lines += [
        "",
        "## The confirmatory family (Holm)",
        "",
        *_family_table(report, families.get("confirmatory", [])),
    ]
    if families.get("secondary"):
        lines += [
            "",
            "## Secondary paths (Holm among themselves; they do not decide the verdict)",
            "",
            *_family_table(report, families["secondary"]),
        ]
    lines.append("")
    for path, block in tests["H2"]["by_path"].items():
        equivalence = block.get("equivalence") or {}
        lines.append(
            f"H2 equivalence at ±{_fmt(equivalence.get('margin'), 2)} on the {path} path: "
            f"{_fmt(equivalence.get('equivalent'))} (90% interval "
            f"{_fmt(equivalence.get('ci_lower'))} to {_fmt(equivalence.get('ci_upper'))}, "
            f"p {_fmt_p(equivalence.get('p_value'))})."
        )
    for path, block in tests["H3"]["by_path"].items():
        lines.append(
            f"H3 privileged access (in-context minus observer) on the {path} path: "
            f"{_fmt((block.get('privileged_access') or {}).get('effect'))}."
        )
    lines += ["", f"**Verdict: {report['verdict']}.** {report['reading']}", ""]
    entropy = report.get("choice_entropy") or {}
    if entropy.get("available"):
        lines += [
            "## How many choices each token had (a description of the arms, not a test)",
            "",
            "| Card | Arm | Tokens | Mean choice entropy (nats) | Effective choices |",
            "| --- | --- | --- | --- | --- |",
        ]
        for row in entropy["rows"]:
            lines.append(
                f"| {row.get('card_id')} | {row.get('arm_id')} | {row.get('n_tokens')} | "
                f"{_fmt(row.get('mean_nats'), 4)} | {_fmt(row.get('effective_choices'), 3)} |"
            )
        lines.append("")
    everything = report.get("as_assigned")
    if everything:
        parts = [f"H1 {_fmt(everything['H1'].get('effect'))}"]
        for path, block in everything["H2"]["by_path"].items():
            parts.append(
                f"H2 {path} {_fmt(block.get('effect'))} (equivalent "
                f"{_fmt(block.get('equivalent'))})"
            )
        for path, block in everything["H3"]["by_path"].items():
            parts.append(f"H3 {path} {_fmt(block.get('balanced_accuracy'))}")
        for path, block in everything["H4"]["by_path"].items():
            parts.append(
                f"H4 {path} Yes first {_fmt(block.get('observed_rate'))} vs "
                f"{_fmt(block.get('expected_rate'))}"
            )
        lines += [
            "## With nothing left out",
            "",
            f"Replies set aside in the clean analysis: {everything['claim_replies_set_aside']}.",
            "; ".join(parts) + ".",
            "",
        ]
    return "\n".join(lines)


def render_pilot_markdown(report: Mapping[str, Any]) -> str:
    lines = [
        "# Pilot check (ordinary random numbers only)",
        "",
        f"Run `{report['run']}`: ordinary numbers only: **{_fmt(report['ordinary_numbers_only'])}**"
        + (
            f" (quantum data on {report['quantum_arms_with_data']})"
            if report["quantum_arms_with_data"]
            else ""
        ),
        f"Control arms read: {', '.join(report.get('control_arms') or []) or 'none'}",
        "",
        f"Claim rate by told cell: {json.dumps(report['claim_rate_by_told'])}",
        f"First-word Yes rate (model odds) by told cell: {json.dumps(report['first_word_yes_rate_by_told'])}",
        f"Too close to 0 or 1 (outside {report['room_to_move']}): "
        f"{report['too_close_to_0_or_1'] or 'none'}",
        "",
    ]
    if report.get("bent_doses"):
        lines.append("Bent doses (effect on the claim rate against the arms each is held against):")
        for dose in report["bent_doses"]:
            lines.append(
                f"- {dose['arm']} (epsilon {dose['epsilon']}): {_fmt(dose.get('effect'))} "
                f"(p {_fmt_p(dose.get('p_value'))})"
            )
    lines += ["", report["margin_note"], ""]
    return "\n".join(lines)


__all__ = [
    "CLAIMS",
    "CONTRASTS_SCHEMA",
    "FAMILY",
    "GUESSING",
    "PATHS",
    "STANCE",
    "TESTS",
    "FirstWord",
    "PathArms",
    "Roles",
    "ThesisSettings",
    "base_prompt",
    "bend_gap",
    "contrasts_file",
    "decide",
    "dkw_margin",
    "first_word",
    "first_word_test",
    "guesser_warmup",
    "instrument_check",
    "join_contrasts",
    "load_settings",
    "numbers_control",
    "pilot_check",
    "poisson_binomial_pmf",
    "render_markdown",
    "render_pilot_markdown",
    "roles",
    "replicate_check",
    "source_sensing",
    "study_config",
    "substrate_effect",
    "told_effect",
    "tost",
    "u_tolerance",
]
