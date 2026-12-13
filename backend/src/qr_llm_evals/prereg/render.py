"""Deterministic Jinja2 rendering with explicit, snapshot-able repository inputs.

``Renderer.render`` is pure: no clock, randomness, network, reads or writes.
``load_renderer`` is the I/O boundary; the convenience ``render`` loads the
repository inputs unless a previously loaded renderer is supplied.

There are two templates. A study without a ``design`` block renders from
``docs/prereg-template.md.j2``, whose bytes are frozen with the studies already
registered from it. A study with a design block renders from
``docs/prereg-design-template.md.j2``, which prints what that study registered:
its hypotheses, the decision rules, the sample sizes and the controls, all read
from ``plan.design``.
"""

from __future__ import annotations

import html
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

from jinja2 import Environment, StrictUndefined
from pydantic import BaseModel

from qr_llm_evals.cards import power, result_checks, schedule
from qr_llm_evals.cards.availability import CARD_ENDPOINTS, is_available
from qr_llm_evals.cards.design import (
    CONTROL_PERMUTATIONS_PER_LEVEL,
    INCONCLUSIVE_REASON_TEXT,
    MIN_PERMUTATIONS,
    PERMUTATIONS_PER_LEVEL,
    VERDICT_RULES,
    positive_control_shift,
    reachable_verdicts,
)
from qr_llm_evals.cards.design_schema import HypothesisPlan
from qr_llm_evals.cards.endpoint_meta import meta_for
from qr_llm_evals.cards.estimates import CardOverrides, EstimateAssumptions, estimate_selection
from qr_llm_evals.cards.loader import REPO_ROOT, load_cards
from qr_llm_evals.cards.schema import EvalCard
from qr_llm_evals.cards.statistical_plan import Contrast, StatisticalPlan
from qr_llm_evals.cards.token_limits import effective_max_tokens
from qr_llm_evals.models.envelope import (
    SampleContext,
    amplifier_pins,
    build_envelope,
    sample_count,
)
from qr_llm_evals.models.schema import (
    CONDITIONED_SOURCES,
    StudyConfig,
    canonical_json,
    config_hash,
)
from qr_llm_evals.prereg.hashes import normalize_lf, prereg_hash

_MARKDOWN_PUNCTUATION = "\\`*_{}[]()#+-!|"


def _text(value: object) -> str:
    """Keep user strings from creating Markdown headings, HTML or table cells."""
    text = html.escape(str(value), quote=True)
    for char in _MARKDOWN_PUNCTUATION:
        text = text.replace(char, "\\" + char)
    return normalize_lf(text).replace("\n", "<br>")


def _design_text(value: object) -> str:
    """``_text`` for the design template, with apostrophes that stay readable.

    ``_text`` escapes HTML first, so the ``#`` of the apostrophe's entity is then
    escaped as Markdown and a reader sees ``&#x27;`` spelled out. That output is
    frozen with the legacy template. Escaping the Markdown first protects the
    same characters and leaves the entity whole.
    """
    text = str(value)
    for char in _MARKDOWN_PUNCTUATION:
        text = text.replace(char, "\\" + char)
    return normalize_lf(html.escape(text, quote=True)).replace("\n", "<br>")


def _fence(value: str, language: str = "json") -> str:
    # A user-controlled JSON string may itself contain Markdown backticks.
    longest = max(
        (len(part) for part in value.split("\n") if part and set(part) == {"`"}), default=0
    )
    fence = "`" * max(
        3, longest + 1, max((len(p) for p in re.findall(r"`+", value)), default=0) + 1
    )
    return f"{fence}{language}\n{value}\n{fence}"


# ── the entropy a designed study registered (spec 3.6, R40) ──────────────────

#: R38, verbatim wherever the reference is chosen or registered.
REFERENCE_CHOICE = (
    "A frozen baseline sees a sustained push, and it also reads the card's drift as a push. "
    "A sliding baseline removes drift, and with it any push that lasts longer than the window."
)


def _ids(arms: Sequence[Any]) -> str:
    return ", ".join(f"`{arm.id}`" for arm in arms)


def _count(value: int) -> str:
    return f"{value:,}"


def schedule_paragraphs(
    config: StudyConfig, plan: StatisticalPlan, cards: Mapping[str, EvalCard]
) -> list[str]:
    """How a designed study's arms are scheduled in time (``cards/schedule.py``)."""
    key = schedule.schedule_key(config_hash(config), plan.plan_hash)
    selected = [cards[s.card_id] for s in config.cards if s.card_id in cards]
    inspect = [card for card in selected if card.engine == "inspect"]
    inspect_text = (
        f"In this study those are {', '.join(f'`{card.id}`' for card in inspect)}."
        if inspect
        else "This study selects none."
    )
    return [
        "Each eval that runs on the harness's own runner is generated in matched sets. A "
        "matched set is one prompt, one repetition and one told condition of the eval, on "
        "every arm that has it and shares its observer mode: supervised and unsupervised "
        "arms form separate sets, because a supervised sample waits for an observer's "
        "session. The arms of a set share the engine's batch, the entropy server's load and "
        "the moment, as far as the cards of the entropy server allow, and every arm of a set "
        "has finished before the next set is taken in its place.",
        card_paragraph(config),
        "The order is fixed by this document and by nothing else. The schedule key is the "
        f"SHA-256 of `{schedule.SCHEDULE_PREFIX}<config_hash>:<plan_hash>`, the two hashes "
        f"printed under Hashes and frozen inputs; for this study it is `{key}`. The evals run "
        "in the order of the study. Within an eval the sets run in ascending order of the "
        "SHA-256 of `<schedule key>:<eval id>:<set id>`, where the set id is "
        "`<prompt id>/<repetition>`, followed by `/<told condition>` when the eval has one, "
        "and the arms of a set are ordered by ascending SHA-256 of "
        "`<schedule key>:<eval id>:<set id>:<arm id>`. Every hash is the lower-case "
        "hexadecimal digest of the UTF-8 text. No random number generator is used, so anyone "
        "who holds this document can compute the order again. An eval whose prompts are built "
        "from other arms' replies runs after the evals it reads and is interleaved in the "
        "same way within its own phase; a set of it holds the arms that have its item. A run "
        "that is paused, stopped by a check or restarted goes on in the same order and starts "
        "the missing arms of a set it left half done.",
        "The analysis reports when the samples were generated: per arm and eval the first, "
        "median and last start, per pair of arms the mean and the largest difference of "
        "their start times within a set, the share of sets whose arms were all in flight at "
        "one moment, the sets completed in more than one sitting, and, for each arm and for "
        "each side, the share of replies that were sent in a later wave and how long after "
        "the first reply of their set the replies started. The report describes the run; it "
        "tests nothing, excludes nothing and corrects no result.",
        "Evals that run through Inspect are dispatched by Inspect, one arm after another, and "
        f"are not interleaved. {inspect_text}",
    ]


def _arm_count(count: int, noun: str) -> str:
    return f"{count} {noun}" if count == 1 else f"{count} {noun}s"


def card_paragraph(config: StudyConfig) -> str:
    """What the two cards of the entropy server do to a matched set of this study.

    The split of a set into waves is the runner's (``cards.schedule.waves``),
    so the document states the waves the run will send, with this study's
    arms.
    """
    cards = schedule.CARD_STREAMS
    opening = (
        f"The entropy server has {cards} quantum cards, and a reply that draws from a card "
        f"has one of its own. At most {cards} replies of quantum arms are therefore in "
        "flight at any moment of the run, in every study; a reply that draws from no card "
        "is limited only by what the engine carries."
    )
    lanes = []
    for mode in ("unsupervised", "supervised"):
        lane = [a for a in config.arms if a.observer_mode == mode and a.availability == "available"]
        quantum = [a.id for a in lane if a.source == "qrng"]
        others = [a.id for a in lane if a.source != "qrng"]
        if len(quantum) > cards:
            lanes.append((mode, quantum, others))
    if not lanes:
        return (
            f"{opening} No matched set of this study has more than {cards} quantum arms, so "
            "the arms of a set are started together, without waiting between them. A set "
            f"with one quantum arm leaves a card free, and {cards} such sets then run at "
            "once where the harness's limit on requests in flight carries them."
        )
    texts = []
    for mode, quantum, others in lanes:
        split = schedule.waves([*quantum, *others], set(quantum))
        sizes = [
            (sum(arm in quantum for arm in wave), sum(arm not in quantum for arm in wave))
            for wave in split
        ]
        waves_text = ", then ".join(
            _arm_count(q, "quantum arm") + (f" and {_arm_count(c, 'other arm')}" if c else "")
            for q, c in sizes
        )
        late_q = len(quantum) - sizes[0][0]
        late_c = len(others) - sizes[0][1]
        balanced = late_q * len(others) == late_c * len(quantum)
        balance = (
            f"A late start is as frequent among the other arms as among the quantum arms "
            f"({late_q} of {len(quantum)} and {late_c} of {len(others)} in every set), and "
            "which arms are late follows the registered arm order and differs from set to "
            "set. A difference that comes from starting later therefore cannot stand in for "
            "the difference between the sources."
            if balanced
            else (
                f"In every set {late_q} of the {len(quantum)} quantum arms and {late_c} of "
                f"the {_arm_count(len(others), 'other arm')} start late. The shares are not "
                "equal, because the other arms are too few to be split like the quantum arms, "
                "so a late start is more frequent on one side, and a difference that comes "
                "from starting later is not separated from the difference between the "
                "sources."
            )
        )
        texts.append(
            f"A matched set of the {mode} arms of this study has {len(quantum)} quantum arms, "
            f"more than there are cards, so it is sent in waves. A wave holds {cards} quantum "
            "arms and the same share of the set's other arms, both taken in the set's arm "
            f"order (next paragraph): {waves_text}. The arms of a wave are started together, "
            "at the moment each of its quantum arms has a card, so a later wave starts when "
            "replies of the wave before it have freed the cards it needs, and a control arm "
            "of a later wave starts with the quantum arm of its wave. A reply of a later wave "
            "starts later than the first replies "
            f"of its set, by about the time one reply takes. {balance} One set of such arms "
            "runs at a time."
        )
    return " ".join([opening, *texts])


def creative_sentence(config: StudyConfig) -> str:
    """What a designed study says about its ``creative`` arms: they run without a top-p cut.

    Empty when no arm samples ``creative``, and for a study without a
    conditioning block, which keeps the guard (``models.envelope.CREATIVE_GUARD``)
    and whose template never prints this.
    """
    if config.conditioning is None or not any(a.sampling == "creative" for a in config.arms):
        return ""
    return (
        "The `creative` sampling runs without a top-p cut: no `qr_top_p` is sent, so the "
        "dynamic temperature and min-p of the `creative_sampling` preset alone decide the "
        "distribution a token is drawn from, and a provider arm sampling `creative` is sent "
        "temperature 1.0 without `top_p`."
    )


#: The seed rule of a study without a conditioning block, as both templates always said it.
_SEED_RULE = (
    "Per-request seed is derived from `(study_seed, card_id, prompt_id, epoch)`, not reused "
    "as one uniform stream for every prompt."
)


def seed_sentence(config: StudyConfig) -> str:
    """How a seeded arm's per-request seed is derived (``models/seeds.py``).

    A study with a conditioning block adds the told condition of a sample to
    the key (audit T-05); any other study keeps the four fields.
    """
    if config.conditioning is None:
        return _SEED_RULE
    return (
        "Per-request seed is derived from `(study_seed, card_id, prompt_id, epoch)`, and for "
        "a sample with a told condition from `(study_seed, card_id, prompt_id, epoch, told)`, "
        "not reused as one uniform stream for every prompt. The told cells of a prompt are "
        "therefore separate draws on a seeded arm, as they are on a quantum arm. The seed has "
        "no attempt number: a reply that is generated again is sent with the same seed."
    )


#: What a pre-registration says about the entropy server's cards being shared.
SHARED_CARDS_LIMIT = (
    f"The entropy server has {schedule.CARD_STREAMS} cards. The harness sends at most "
    f"{schedule.CARD_STREAMS} card-drawing replies at a time, over every run of its backend, "
    "and lets one run generate at a time. It cannot hold back what it does not send: people "
    "who chat on the shared engine draw from the same cards while a study generates. Every "
    "request carries a class, research for a study's and interactive for a person's, and "
    "where the engine is set up to do so it holds a research reply back between two tokens "
    "while a person's reply is generated. The freezes a reply had are stored with it and "
    "reported for each arm. A second backend on the same machine is not held back by this "
    "one; the operator's rule is that none generates while a study does."
)


def registered_rules_section(config: StudyConfig) -> str:
    """What a study with a conditioning block and no design block adds to its document.

    Such a study is rendered from the template of studies without either
    block, which is frozen and says of the seed and of a fallback what held
    before the block existed. This section, placed before the hashes, says
    what holds for the study: its entropy, its seed rule, the fallback rule
    and that the cards are shared. Empty for every other study: a designed
    study's template says all of it, and a study without a conditioning
    block goes by what the frozen template says.
    """
    if config.conditioning is None or config.design is not None:
        return ""
    lines = [
        "## Rules of a study that registers its entropy",
        "This study has a conditioning block and no design block. The document is rendered "
        "from the template of studies without either block, and the renderer adds this "
        "section, which is not part of the template whose hash is given below. Two "
        'sentences under "Arms and equivalence" do not hold for this study as they stand: '
        "the one on the per-request seed and the one that says that any engine fallback "
        "taints the affected sample. What follows replaces them.",
        *entropy_paragraphs(config),
        f"**Seeds.** {seed_sentence(config)}",
        "**Replies with fallback tokens.** " + result_checks.FALLBACK_RULE_TEXT[0],
        *result_checks.FALLBACK_RULE_TEXT[1:],
        f"**The cards are shared.** {SHARED_CARDS_LIMIT}",
    ]
    return "\n\n".join(lines) + "\n\n"


#: The heading of the frozen template that :func:`registered_rules_section` is placed before.
_HASHES_HEADING = "## Hashes and frozen inputs\n"


def entropy_paragraphs(config: StudyConfig) -> list[str]:
    """What the pre-registration of a designed study says about its entropy.

    Empty for a study without a conditioning block: it runs against the ideal
    byte as it always did and its envelope lines say so. Otherwise the
    AES-128 conditioning in full (key, bits kept and discarded, what is not
    done, draw size and raw bytes read), and for raw arms the reference, the
    window or the fingerprint hashes, and the card.
    """
    conditioning = config.conditioning
    if conditioning is None:
        return []
    draw = conditioning.draw_bytes
    raw_arms = config.raw_arms()
    raw_ids = {arm.id for arm in raw_arms}
    server = [a for a in config.arms if a.source in CONDITIONED_SOURCES]
    conditioned = [a for a in server if a.id not in raw_ids]
    out: list[str] = []
    if conditioning.mode == "aes128":
        arms_text = (
            f"The arms that draw from the entropy server on the conditioned path ({_ids(conditioned)})"
            if conditioned
            else "Arms that draw from the entropy server on the conditioned path (this study has none)"
        )
        out.append(
            f"Entropy conditioning: AES-128. {arms_text} sample from AES-conditioned bytes. "
            "The entropy server reads fresh raw bytes from the card, cuts them into 16-byte "
            "blocks, encrypts every block on its own with AES-128 under the key "
            f"`{conditioning.key}`, serves the first {conditioning.kept_bits} bits "
            f"({conditioning.kept_bytes} bytes) of each result and discards the last "
            f"{conditioning.discard_bits} bits. Each token draws {_count(draw)} bytes, so "
            f"{_count(conditioning.raw_bytes_read())} raw bytes are read from the card for one "
            "token. The key is public: it is printed here and echoed by the server with every "
            f"request as `{conditioning.canonical()}`, and a token served without that "
            "confirmation is a labelled fallback, which taints its sample."
        )
        out.append(
            "Four things the extractor of the ANU quantum random number service does are not "
            "done: there is no chaining (the output of a block depends on that block and the "
            "key only), no key renewal (one key for every block; the discarded bits are never "
            "fed back), no secret (the key is a published setting), and no dropping of the top "
            "bits of each sample (the card already does that in its own mode). Seeded and "
            "system pseudo-random arms are made inside the engine and are not conditioned; the "
            "conditioning keys are therefore among the intended differences in the envelope."
        )
    else:
        out.append(
            "Entropy conditioning: raw. Every arm that draws from the entropy server samples "
            "from the bytes as the card measured them."
        )
    if raw_arms:
        reference = conditioning.reference or "ideal"
        quantum = [a for a in raw_arms if a.source == "qrng"]
        controls = [a for a in raw_arms if a.source != "qrng"]
        drawn = f"{_ids(quantum)} draw the card's bytes unchanged" if quantum else ""
        if controls:
            served = (
                f"{_ids(controls)} draw the keyed pseudo-random bytes of a same-route control "
                "unchanged, by the same call"
            )
            drawn = f"{drawn}, and {served}" if drawn else served
        text = (
            f"Raw path: {drawn}, {_count(draw)} bytes per token, and are compared with the "
            f"`{reference}` reference. "
        )
        if reference == "ideal":
            text += (
                "That is a fair byte (mean 127.5): a card whose bytes are not uniform gives "
                "these arms a different draw distribution from a seeded control."
            )
        elif reference == "frozen":
            text += (
                "That is the serving card's characterised baseline, from its fingerprint file, "
                "computed by the entropy server and never adapted during the run."
            )
        else:
            window = (
                f"W = {_count(conditioning.window_draws)}"
                if conditioning.window_draws is not None
                else "W as configured on the entropy server (not registered here)"
            )
            text += (
                "That is the serving card's own recent draws: the last "
                f"{window} draws of that card before this one, computed by the entropy server. "
                "Until the window is full the frozen baseline is applied, and the engine's token "
                "record says which was applied."
            )
        if reference != "ideal":
            text += f" {REFERENCE_CHOICE}"
            if conditioning.fingerprints:
                pins = "; ".join(
                    f"`{card}`: `{digest}`"
                    for card, digest in sorted(conditioning.fingerprints.items())
                )
                text += f" Fingerprint files (SHA-256): {pins}."
            else:
                text += " No fingerprint hash is registered."
        if any(a.source == "qrng" for a in raw_arms):
            text += (
                f" Every raw quantum draw is pinned to card `{conditioning.card}`."
                if conditioning.card is not None
                else " No card is pinned: the entropy server chooses the card of each reply, "
                "and the engine's token record names it."
            )
        out.append(text)
    return out


# ── what a designed study registered, in a reader's words ────────────────────

#: The only test with a paired difference. The other two pool an arm's tokens.
_PAIRED_TEST = "paired_permutation"
#: How each registered test reads in the document. The tests are implemented in
#: ``analysis``, which this layer may not import, so their descriptions are kept
#: here, beside the template that prints them.
_TEST_TEXT: Mapping[str, str] = {
    "paired_permutation": (
        "Permutation test on the mean difference between the two sides. In a matched set "
        "(prompt, repetition and told cell) the value of a side is the mean of the values "
        "its arms have, and a set is analysed when each side has at least one. The arm "
        "labels are permuted within each prompt: every way to call as many of a prompt's "
        "arms quantum as the comparison has quantum arms is equally likely under the null "
        "hypothesis, and one is drawn for each prompt and applied to all its sets. The "
        "prompt is the unit of analysis, and the test is exact up to its Monte Carlo "
        "estimate, whatever the distribution of the outcome"
    ),
    "ks_two_sample": (
        "Two-sample Kolmogorov–Smirnov test on the token sampling residuals, pooled per side"
    ),
    "mmd_hamming_permutation": (
        "Permutation test on the maximum mean discrepancy (Hamming kernel) between token "
        "sequences. The arm labels are permuted within each prompt"
    ),
}
_SIDED_TEXT: Mapping[str, str] = {
    "two_sided": "two-sided",
    "one_sided_upper": "one-sided, upper tail: only a statistic larger than chance counts",
}
_MARGIN_SOURCE_TEXT: Mapping[str, str] = {
    "card_sesoi": "the smallest effect of interest stated on the eval card",
    "declared": "declared in this study",
}
#: Why a hypothesis cannot reach a verdict, as it is known at registration.
_UNREACHABLE_TEXT: Mapping[str, str] = {
    "equivalence_not_claimed": "the study registers no equivalence claim",
    "equivalence_not_testable": "this test has no equivalence margin",
    "no_margin": "no margin is registered for this outcome",
    "positive_control_absent": "no positive control is available",
    "below_n_floor": "too few prompts to reach significance at any effect size",
    "control_cannot_fail": (
        "fewer prompts than the check of replicate arms is asked for, so the hypothesis is invalid"
    ),
    "no_replicates": (
        "the comparison has one arm on each side, so the check of replicate arms cannot be "
        "made and the hypothesis is invalid"
    ),
}
#: An endpoint's place in a designed study, as the card list prints it. An
#: endpoint is called computed only where the registry table says the harness
#: computes it (``cards.endpoint_meta``); nothing else is promised.
_NOT_COMPUTED = "Not computed by the harness and reported as unavailable"
_SECONDARY = "Exploratory, reported only where the analysis has a value for it"
_NOT_IMPLEMENTED = "Unavailable, because the eval is not implemented"
_NO_TOKENS = "Unavailable, because the supplied readiness reports no token records they can use"
_CONFIRMATORY_NO_TOKENS = (
    "Confirmatory, but the supplied readiness reports no token records it can use, so it "
    "would resolve to unavailable"
)
_TOKENS_UNVERIFIED = (
    "These endpoints are computed from the token records of the engine, which no readiness "
    "report has verified for this document."
)


#: When a sample is tainted, by kind of taint, as the designed document states it.
#: The kinds are the store's (``store.schema.TaintKind``), which this layer may
#: not import, so a test holds the two lists together.
_TAINT_TEXT: Mapping[str, str] = {
    "stream_error": "its generation ended in an error before the reply was complete",
    "engine_fallback": (
        f"more than {result_checks.FALLBACK_SHARE_PERCENT}% of the tokens of its reply were "
        "not drawn from the arm's entropy source, by the reply's own token records, and it "
        f"was the last of the {result_checks.REPLY_ATTEMPTS} replies the sample may get "
        '(see "Replies with fallback tokens" below). A sample that has no token records of '
        "the engine is tainted when the engine's count of fallbacks rose while it was generated"
    ),
    "qrng_degraded": (
        "it is a sample of an arm that draws from the entropy server (a quantum arm or a "
        "same-route control), and while it was generated the engine's entropy check reported "
        "the entropy server as degraded or could not be reached"
    ),
    "stateless_row": "its token records could not be built from what the engine returned",
}
#: The one taint that a completed reply lifts (``store.exclusion.excluded_refs``).
_LIFTED_TAINT = "stream_error"


def _result_checks() -> dict[str, Any]:
    """What the "Result checks" section prints, read from the catalogue of the checks.

    The section has no list of its own: every flag kind and stop rule the
    catalogue holds is printed with the catalogue's own label and sentences,
    so the document cannot name a check that does not exist or miss one that does.
    """
    return {
        "version": result_checks.CHECKS_VERSION,
        "flags": [
            {"kind": spec.kind, "label": spec.label, "sentence": spec.sentence}
            for spec in result_checks.FLAG_KINDS.values()
        ],
        "not_detected": "; ".join(result_checks.NOT_DETECTED),
        "taints": [{"kind": kind, "when": when} for kind, when in _TAINT_TEXT.items()],
        "lifted_taint": _LIFTED_TAINT,
        "fallback_rule": list(result_checks.FALLBACK_RULE_TEXT),
        "rules": [
            {
                "rule": spec.rule,
                "label": spec.label,
                "sentence": spec.sentence,
                "recovery": spec.recovery,
            }
            for spec in result_checks.STOP_RULES.values()
        ],
    }


def _percent(level: float) -> str:
    """A level as a percentage. Rounding first keeps ``100 * 0.995`` at 99.5."""
    return f"{round(100 * level, 6):g}%"


def _arms(ids: Sequence[str]) -> str:
    return ", ".join(ids)


def _tests(count: int) -> str:
    return f"{count} test" if count == 1 else f"{count} tests"


def _hypothesis_row(hypothesis: HypothesisPlan, contrast: Contrast, claim: str) -> dict[str, Any]:
    paired = hypothesis.test == _PAIRED_TEST
    unreachable = [
        f"{verdict} ({_UNREACHABLE_TEXT.get(why, why)})"
        for verdict, why in reachable_verdicts(hypothesis, claim).items()
        if why is not None
    ]
    return {
        "plan": hypothesis,
        "outcome": f"{hypothesis.card_id}/{hypothesis.endpoint}",
        "cell": f"{hypothesis.model} · {hypothesis.sampling}",
        "quantum": _arms(contrast.a),
        "seeded": _arms(contrast.b),
        "side": "the mean of" if paired else "the pooled tokens of",
        "test": _TEST_TEXT[hypothesis.test],
        "sided": _SIDED_TEXT[hypothesis.sided],
        "margin": "none"
        if hypothesis.margin is None
        else f"±{hypothesis.margin:g}, {_MARGIN_SOURCE_TEXT[hypothesis.margin_source]}",
        "planned": (
            f"{hypothesis.planned_units} prompts, {hypothesis.planned_pairs} matched sets "
            "(prompt, repetition and told cell) with one value for each arm"
            if paired
            # What the completeness of a pooled test is counted on
            # (``cards.design.in_planned_stream``).
            else (
                f"{hypothesis.planned_units} generations per arm, counted on the selected evals "
                "that run on a prompt list fixed at registration; an eval derived from the "
                "replies of another eval is not counted"
                # A hypothesis that plans nothing has no share of planned data to
                # compute, and the document may not let row 2 seem to guard it.
                + (
                    ""
                    if hypothesis.planned_units
                    else ". This study selects no eval that is counted, so this hypothesis "
                    "plans no data: the share of planned data that was analysed cannot be "
                    "computed, and row 2 of the decision matrix does not apply to it"
                )
            )
        ),
        "unreachable": "; ".join(unreachable) or "none",
    }


def _detectable(hypothesis: HypothesisPlan) -> str | None:
    """The smallest difference the planned prompts detect; ``None`` without a closed form."""
    size = hypothesis.sample_size
    if size.basis == "no_closed_form":
        return None
    if size.n < size.n_floor:
        return (
            f"None: {size.n} prompts cannot reach significance at any effect size. "
            f"At least {size.n_floor} are needed."
        )
    if size.control_floor is not None and size.n < size.control_floor:
        return (
            f"None: with {size.n} prompts it is not certain that the check of replicate arms "
            "can fail, so the analysis does not count it as passed and the hypothesis can only "
            f"resolve to invalid. At least {size.control_floor} prompts are needed."
        )
    if (
        size.mde_raw is not None
        and size.power_at_margin is not None
        and hypothesis.margin is not None
    ):
        return (
            f"{size.mde_raw:.3f} in the units of the outcome; {size.power_at_margin:.1%} "
            f"power for a difference as large as the margin ±{hypothesis.margin:g}"
        )
    if size.mde_standardized is not None:
        return f"{size.mde_standardized:.2f} standard deviations of the per-prompt difference"
    return "Not computed."


def _sample_size_row(hypothesis: HypothesisPlan, items: int | None) -> dict[str, Any]:
    """One row of the sample-size table. ``items`` is how many prompts the eval has."""
    size = hypothesis.sample_size
    pooled = size.basis == "no_closed_form"
    if size.n_recommended is None:
        recommended = "not computed"
    elif size.reachable:
        recommended = str(size.n_recommended)
    else:
        recommended = f"{size.n_recommended}, more than the dataset of the eval holds"
        if size.basis == "margin_worst_case":
            # Repetitions are the other way to sharpen a prompt's value.
            prompts = "its prompts" if items is None else f"its {items} prompts"
            recommended += (
                f". With k = {size.k_recommended}, {prompts} are enough"
                if size.k_recommended is not None
                else f". No number of repetitions the eval allows makes {prompts} enough"
            )
    return {
        "plan": hypothesis,
        "cell": f"{hypothesis.model} · {hypothesis.sampling}",
        "planned": f"{size.n} generations per arm" if pooled else f"{size.n} prompts",
        "rating": size.rating,
        # The template prints its own sentence where this is ``None``.
        "detectable": _detectable(hypothesis),
        "recommended": recommended,
    }


def _control_rows(config: StudyConfig, plan: StatisticalPlan) -> list[dict[str, Any]]:
    """The controls of each (model, sampling) comparison; its hypotheses share them."""
    design = plan.design
    if design is None:
        return []
    epsilon = design.sensitivity_epsilon
    cells: dict[tuple[str, str], list[HypothesisPlan]] = {}
    for hypothesis in design.hypotheses:
        cells.setdefault((hypothesis.model, hypothesis.sampling), []).append(hypothesis)
    repetitions = {(e.card_id, e.endpoint): e.k for e in plan.endpoints}
    rows: list[dict[str, Any]] = []
    for (model, sampling), members in cells.items():
        first = members[0]
        source = plan.contrasts[first.contrast]
        pairs = [plan.contrasts[index] for index in first.negative_controls]
        # What the biased arm has to do for 'equivalent' to be within reach.
        shifts: list[str] = []
        if epsilon is None:
            positive = "None registered."
        elif first.positive_control is not None:
            biased = plan.contrasts[first.positive_control]
            positive = f"{_arms(biased.a)}, biased by ε = {epsilon:.2f}, against {_arms(biased.b)}."
            for member in members:
                if reachable_verdicts(member, design.claim)["equivalent"] is not None:
                    continue
                shift = positive_control_shift(
                    member,
                    k=repetitions.get((member.card_id, member.endpoint)),
                    pooled_seeds=len(biased.b),
                    alpha=plan.alpha,
                )
                shifts.append(
                    f"{member.id}: no bound is known for this outcome"
                    if shift is None
                    else f"{member.id}: by at least {shift:.3f}"
                )
        else:
            # The arm is registered and cannot run, so the control will be absent.
            named = _arms(
                [
                    arm.id
                    for arm in config.arms
                    if arm.source == "prng_epsilon"
                    and (arm.model, arm.sampling) == (model, sampling)
                    and arm.epsilon is not None
                    and abs(arm.epsilon - epsilon) < 1e-12
                ]
            )
            positive = (
                f"Registered at ε = {epsilon:.2f}, but its arm"
                f"{f' ({named})' if named else ''} is not available in this configuration. "
                "The control is absent."
            )
        quantum_pairs = [pair for pair in pairs if pair.kind == "quantum_vs_quantum"]
        seed_pairs = [pair for pair in pairs if pair.kind == "seed_vs_seed"]
        if not pairs:
            check = (
                "None. This comparison has one arm on each side, so no two arms are "
                "replicates of one another, the check cannot be made, and every hypothesis "
                "of this comparison resolves to invalid (row 3)."
            )
        else:
            covered = [
                text
                for count, text in (
                    (len(quantum_pairs), "of quantum arms"),
                    (len(seed_pairs), "of control seeds"),
                )
                if count
                for text in [f"{count} {'pair' if count == 1 else 'pairs'} {text}"]
            ]
            check = f"One check for each hypothesis, over {' and '.join(covered)}."
            if not seed_pairs:
                check += (
                    " The comparison has no two control seeds, so no seed is checked against "
                    "another: a difference that comes from the seed of its one control is not "
                    "separated from the difference between the sources."
                )
            elif not quantum_pairs and len(source.a) == 1:
                check += (
                    " The comparison has one quantum arm, so no quantum arm is checked "
                    "against another."
                )
        rows.append(
            {
                "cell": f"{model} · {sampling}",
                "hypotheses": _arms([member.id for member in members]),
                "quantum": _arms(source.a),
                "seeded": _arms(source.b),
                "negative": "; ".join(f"{_arms(pair.a)} vs {_arms(pair.b)}" for pair in pairs)
                or "none",
                "check": check,
                "positive": positive,
                "shifts": "; ".join(shifts),
            }
        )
    return rows


def _fixed_rules(plan: StatisticalPlan) -> list[dict[str, str]]:
    """What the harness fixes for every designed study, with this study's numbers."""
    design = plan.design
    if design is None:
        return []
    families = design.families
    alpha = f"{plan.alpha:g}"
    by_test: dict[tuple[str, str], list[str]] = {}
    for hypothesis in design.hypotheses:
        by_test.setdefault((hypothesis.test, hypothesis.sided), []).append(hypothesis.id)
    rules = [
        (f"Difference test of {_arms(ids)}", f"{_TEST_TEXT[test]}; {_SIDED_TEXT[sided]}.")
        for (test, sided), ids in by_test.items()
    ]
    with_margin = [h.id for h in design.hypotheses if h.margin is not None]
    if with_margin:
        rules.append(
            (
                f"Equivalence test of {_arms(with_margin)}",
                "Two one-sided t-tests of the mean difference against the registered margin, "
                "with prompt-clustered standard errors. The equivalence p-value is the larger "
                "of the two one-sided p-values.",
            )
        )
    rules += [
        (
            "Significance level",
            f"α = {alpha}, family-wise, across all confirmatory hypotheses of the study.",
        ),
        (
            "Difference family",
            f"{plan.source_family} In this study that is {_tests(families.difference)}, "
            "one per hypothesis.",
        ),
        (
            "Equivalence family",
            f"Holm–Bonferroni over {_tests(families.equivalence)}, one per hypothesis with "
            "a registered margin."
            if families.equivalence
            else "Empty: no hypothesis has a registered margin.",
        ),
        (
            "Negative-control family",
            f"Holm–Bonferroni over {_tests(families.negative_control)}: one check of "
            "replicate arms for each hypothesis whose comparison has replicate arms. A check "
            "whose test could not have returned a p-value below the corrected level counts "
            "as a failed control."
            if families.negative_control
            else "Empty: no comparison of this study has two arms of one source, so no check "
            "of replicate arms can be made.",
        ),
        (
            "Gaps between replicate arms",
            "The gap between every two arms of one source is reported with its interval and "
            "without a p-value. It is an estimate; no rule reads it.",
        ),
        ("Unavailable tests", plan.unavailable_family_rule),
        (
            "Confidence intervals",
            f"{_percent(plan.ci_level)} for the mean difference of a paired test and for the "
            "gap between two replicate arms, from the t distribution with a standard error "
            f"clustered by prompt; {_percent(1 - 2 * plan.alpha)} for an equivalence test. "
            "The two tests on pooled tokens report a statistic and no interval.",
        ),
        (
            "Resampling",
            f"{plan.permutations} permutations per permutation test. That is the largest of "
            f"three numbers: {MIN_PERMUTATIONS}; {PERMUTATIONS_PER_LEVEL} times the number of "
            "difference tests divided by α, so that the smallest p-value a difference test "
            "can return is at most a twentieth of its corrected level; and "
            f"{CONTROL_PERMUTATIONS_PER_LEVEL} times the number of checks of replicate arms "
            "divided by α (times the number of its pairs for the check of an MMD hypothesis, "
            "which is read off the p-values of its pairs), so that the smallest p-value a "
            "check can return is at most half of its corrected level. "
            f"{plan.bootstrap_replicates} bootstrap replicates for "
            f"exploratory summaries; analysis random seed {plan.random_seed}.",
        ),
        ("Pairing", f"{plan.pairing}."),
        ("Margins", f"{plan.margin_rule} {plan.missing_margin_rule}"),
        (
            "Power",
            f"Sample sizes are rated at {design.power:.0%} power. An outcome without a margin "
            f"in its own units is rated against a difference of {design.reference_effect:g} "
            "standard deviations.",
        ),
        (
            "Completeness",
            f"A verdict needs at least {design.min_completeness:.0%} of the planned data analysed.",
        ),
        ("Supervised contrasts", f"{plan.supervised_family} Unit: {plan.supervised_unit}."),
        ("Biased arms", plan.epsilon_rule),
        ("Readiness", plan.readiness_rule),
    ]
    return [{"name": name, "rule": rule} for name, rule in rules]


def _design_endpoints(
    card: EvalCard,
    confirmatory: Mapping[str, Sequence[str]],
    tier0: Any,
    verified: bool,
) -> str:
    """The endpoints of one card as a designed study registers them.

    The legacy list calls every endpoint of an implemented card "available".
    A designed document may not: a hypothesis reads one value per reply, an
    endpoint that needs several replies scored together is computed for
    description only where the eval has a group function
    (``EndpointMeta.descriptive``), and some are not computed at all. So each endpoint is given its role, and
    a headline endpoint the harness does not compute says so. The registry
    table covers headline endpoints only; nothing is asserted about whether a
    secondary endpoint is computed.
    """
    needs_tokens = card.id in CARD_ENDPOINTS or card.endpoints.requires_tier0 != "none"
    groups: dict[str, list[str]] = {}
    for endpoint in card.endpoints.all:
        if card.id in CARD_ENDPOINTS:
            met = is_available(endpoint, tier0)
        else:
            met = tier0 == "engine_log" or tier0 == card.endpoints.requires_tier0
        name = endpoint
        if card.status != "implemented":
            group = _NOT_IMPLEMENTED
        elif endpoint in confirmatory:
            # A confirmatory test that cannot run keeps its place and resolves to unavailable.
            lacking = needs_tokens and verified and not met
            group = _CONFIRMATORY_NO_TOKENS if lacking else "Confirmatory"
            name = f"{endpoint} ({_arms(confirmatory[endpoint])})"
        elif needs_tokens and verified and not met:
            group = _NO_TOKENS
        elif endpoint not in card.endpoints.primary:
            group = _SECONDARY
        elif meta_for(card.id, endpoint).descriptive:
            # Computed over several replies or from the token records: it has a value
            # only where a group is complete or the records exist.
            group = _SECONDARY
        elif meta_for(card.id, endpoint).executable:
            group = "Exploratory"
        else:
            group = _NOT_COMPUTED
        groups.setdefault(group, []).append(name)
    sentences = [f"{group}: {', '.join(names)}." for group, names in groups.items()]
    if needs_tokens and not verified and card.status == "implemented":
        sentences.append(_TOKENS_UNVERIFIED)
    return " ".join(sentences)


def _design_context(
    config: StudyConfig,
    plan: StatisticalPlan,
    cards: Mapping[str, EvalCard],
    tier0: Any,
    verified: bool,
) -> dict[str, Any]:
    """What the design template prints beyond the legacy context, all from ``plan.design``."""
    design = plan.design
    if design is None:
        return {}
    hypotheses = design.hypotheses
    epsilon = design.sensitivity_epsilon
    confirmatory: dict[str, dict[str, list[str]]] = {}
    for hypothesis in hypotheses:
        confirmatory.setdefault(hypothesis.card_id, {}).setdefault(hypothesis.endpoint, []).append(
            hypothesis.id
        )
    paired = [h for h in hypotheses if h.test == _PAIRED_TEST]
    # The floors differ between comparisons with different numbers of arms, so
    # each paired hypothesis is printed with its own.
    floors = [h for h in paired if h.sample_size.control_floor is not None]
    selected = [cards[selection.card_id] for selection in config.cards]
    without_check = [h.id for h in hypotheses if not h.negative_controls]
    return {
        "design": design,
        "hypotheses": [
            _hypothesis_row(h, plan.contrasts[h.contrast], design.claim) for h in hypotheses
        ],
        "decision_matrix": VERDICT_RULES,
        "reason_texts": [
            {"reason": reason, "text": INCONCLUSIVE_REASON_TEXT[reason]}
            for rule in VERDICT_RULES
            if rule.verdict == "inconclusive"
            for reason in rule.reasons
        ],
        "sample_size_rows": [
            _sample_size_row(h, cards[h.card_id].dataset.items if h.card_id in cards else None)
            for h in hypotheses
        ],
        "controls": _control_rows(config, plan),
        "fixed_rules": _fixed_rules(plan),
        "confirmatory_endpoints": {
            card_id: "; ".join(f"{endpoint} ({_arms(ids)})" for endpoint, ids in endpoints.items())
            for card_id, endpoints in confirmatory.items()
        },
        # Per selected card: its endpoints with the role each has in this
        # study, and its task arguments without the permutation count, which
        # the statistical plan sets for every test.
        "card_endpoints": {
            card.id: _design_endpoints(card, confirmatory.get(card.id, {}), tier0, verified)
            for card in selected
        },
        "card_task_args": {
            card.id: {key: value for key, value in card.task_args.items() if key != "permutations"}
            for card in selected
        },
        # What the registered design cannot conclude, by hypothesis id.
        "never_equivalent": _arms(
            [h.id for h in hypotheses if reachable_verdicts(h, design.claim)["equivalent"]]
        ),
        "pooled": _arms([h.id for h in hypotheses if h.test != _PAIRED_TEST]),
        "pooled_count": sum(h.test != _PAIRED_TEST for h in hypotheses),
        # "H3: 5" for each paired hypothesis that has a check; empty when none has.
        "control_floors": "; ".join(f"{h.id}: {h.sample_size.control_floor}" for h in floors),
        "n_floors": "; ".join(f"{h.id}: {h.sample_size.n_floor}" for h in paired),
        "paired_count": len(paired),
        "below_control_floor": _arms(
            [
                h.id
                for h in floors
                if h.sample_size.control_floor is not None
                and h.sample_size.n < h.sample_size.control_floor
            ]
        ),
        # The hypotheses whose comparison has one arm on each side: no check, so invalid.
        "without_check": _arms(without_check),
        "all_without_check": bool(hypotheses) and len(without_check) == len(hypotheses),
        # Whether the told cell is part of a control's seed (a study that registers its entropy).
        "told_in_seed": config.conditioning is not None,
        # Levels as the document prints them. ε keeps two decimals and a margin
        # its shortest form, as in the result sentences of the analysis.
        "levels": {
            "alpha": f"{design.alpha:g}",
            "power": f"{design.power:.0%}",
            "marginal_power": f"{power.MARGINAL_POWER:.0%}",
            "min_completeness": f"{design.min_completeness:.0%}",
            "reference_effect": f"{design.reference_effect:g}",
            "epsilon": None if epsilon is None else f"{epsilon:.2f}",
        },
        "result_checks": _result_checks(),
    }


def _readiness_dump(readiness: BaseModel) -> dict[str, Any]:
    """The report as printed: a field its record lists in ``OMIT_WHEN_EMPTY`` is left
    out when empty, as in ``readiness.json``, so a report without route checks prints
    the bytes it always did (AGENTS.md invariant 9)."""
    data = readiness.model_dump(mode="json")
    for key in getattr(type(readiness), "OMIT_WHEN_EMPTY", ()):
        if key in data and data[key] in (None, [], {}):
            del data[key]
    return data


@dataclass(frozen=True)
class Renderer:
    template: str
    cards: Mapping[str, EvalCard]
    asset_hashes: Mapping[str, str | None]
    #: The template of a study with a design block. ``template`` stays the legacy one.
    design_template: str = ""

    def render(
        self,
        study_config: StudyConfig,
        readiness: BaseModel | None = None,
        expectations: str | None = None,
    ) -> str:
        if expectations is not None and expectations != study_config.expectations:
            raise ValueError("expectations must match the frozen StudyConfig.expectations")
        config = study_config
        designed = config.design is not None
        if designed and not self.design_template:
            raise ValueError("this renderer was built without the design template")
        template = self.design_template if designed else self.template
        plan = StatisticalPlan.from_config(config, self.cards)
        report = _readiness_dump(readiness) if readiness is not None else None
        tier0 = report["tier0_source"] if report else None
        warnings: list[str] = []
        for model in config.models:
            if not model.checkpoint:
                warnings.append(f"{model.id}: exact model checkpoint/revision is not frozen.")
        if config.judge.model.startswith("PIN_") or "latest" in config.judge.model.lower():
            warnings.append(
                "Judge model is unresolved; freeze an exact identifier before full run."
            )
        if config.judge.temperature not in (None, 0):
            warnings.append(
                f"Judge temperature is {config.judge.temperature}: its scores vary between "
                "repeated calls on the same reply."
            )
        if report is None:
            warnings.append(
                "Readiness not supplied: arm availability, entropy health and achieved determinism are unverified."
            )
        elif not report["equivalence_ok"]:
            warnings.append(
                "Readiness reports failed sampler equivalence; no equivalent-pipeline source claim is justified."
            )
        if report and (not report["entropy"]["rpc_ok"] or report["entropy"]["currently_degraded"]):
            warnings.append(
                "Readiness reports unhealthy/degraded quantum entropy; affected output cannot be labelled quantum."
            )
        assets = dict(self.asset_hashes)
        for name, expected in (
            (
                "questionnaires",
                config.supervised.questionnaires_hash if config.supervised else None,
            ),
            ("target_pool", config.supervised.target_pool_hash if config.supervised else None),
        ):
            actual = assets.get(name)
            if config.supervised and (not actual or not expected):
                warnings.append(f"{name}: unavailable or not frozen in the study config.")
            if expected and actual != expected:
                warnings.append(
                    f"{name}: declared hash does not match the supplied asset snapshot."
                )
        selected = [self.cards[s.card_id] for s in config.cards]
        overrides = {
            s.card_id: CardOverrides(
                k=s.overrides.k, items=s.overrides.items, max_tokens=s.overrides.max_tokens
            )
            for s in config.cards
        }
        assumptions = EstimateAssumptions.model_validate(config.estimates.model_dump())
        card_rows = []
        for card in selected:
            ov = overrides[card.id]
            revision = card.dataset.revision
            if card.dataset.scheme == "repo":
                revision = assets.get(f"dataset:{card.id}")
            if card.dataset.scheme != "derived" and not revision:
                warnings.append(
                    f"{card.id}: dataset revision/content hash unavailable; pin before full run."
                )
            status = (
                "implemented"
                if card.status == "implemented"
                else "unavailable: implementation planned"
            )
            endpoint_rows = []
            for endpoint in card.endpoints.all:
                available = card.status == "implemented"
                if card.id in CARD_ENDPOINTS:
                    available = available and is_available(endpoint, tier0)
                elif card.endpoints.requires_tier0 != "none":
                    available = available and (
                        tier0 == "engine_log" or tier0 == card.endpoints.requires_tier0
                    )
                endpoint_rows.append(
                    f"{endpoint}: {'available under supplied readiness' if available else 'unavailable'}"
                )
            # A study's own token limit is printed in place of the card's, by
            # both templates; the designed one also says whose limit it is.
            limit = effective_max_tokens(card, ov.max_tokens)
            shown = (
                card if limit == card.max_tokens else card.model_copy(update={"max_tokens": limit})
            )
            card_rows.append(
                {
                    "card": shown,
                    "max_tokens_note": ""
                    if limit == card.max_tokens
                    else f" (set by this study; the card has {card.max_tokens})",
                    "k": ov.k if ov.k is not None else card.k,
                    "items": ov.items if ov.items is not None else card.dataset.items,
                    "revision": revision
                    or (
                        "derived from frozen run records"
                        if card.dataset.scheme == "derived"
                        else "UNPINNED"
                    ),
                    "status": status,
                    "endpoints": "; ".join(endpoint_rows),
                    "judge": config.judge.model
                    if card.judge.model == "study_judge"
                    else card.judge.model or "none",
                }
            )
        arms = []
        budget = []
        for arm in config.arms:
            result = report["arms"].get(arm.id) if report else None
            available = arm.availability == "available" and (result is None or result["available"])
            reason = arm.unavailable_reason or (result.get("reason") if result else None)
            if arm.source == "prng_epsilon" and (report is None or not report["epsilon_supported"]):
                available, reason = False, "epsilon support not demonstrated"
            status = (
                "available under supplied readiness"
                if available and result
                else "unverified"
                if available
                else "unavailable"
            )
            model = next(m for m in config.models if m.id == arm.model)
            envelope = (
                build_envelope(
                    arm,
                    SampleContext(card_id="prereg", prompt_id="example", epoch=0, max_tokens=1),
                    conditioning=config.conditioning,
                )
                if model.family == "qr_llm" and arm.source != "provider"
                else {}
            )
            arms.append(
                {
                    "arm": arm,
                    "status": status,
                    "reason": reason or "",
                    "envelope": canonical_json(envelope),
                }
            )
            estimate = estimate_selection(selected, arm.model, assumptions, overrides)
            row = {
                "arm": arm.id,
                "status": status,
                "tokens": estimate.tokens_per_arm,
                "generation_h": estimate.time_unsupervised_h,
                "observer_h": 0.0,
                "sessions": 0,
                "wall_h": estimate.time_unsupervised_h,
            }
            if arm.observer_mode == "supervised" and config.supervised:
                settings = config.supervised.settings
                streams = settings.streams if config.supervised.display == "tiled" else 1
                tps = min(streams * assumptions.reading_tps, assumptions.tps_by_model[arm.model])
                hours = estimate.tokens_per_arm / tps / 3600
                sessions = math.ceil(hours * 60 / settings.session_min)
                wall = (
                    sessions * settings.session_min
                    + max(0, sessions - 1) * settings.break_min
                    + config.supervised.intention_timer_min
                    + max(0, sessions - 1) * config.supervised.refocus_s / 60
                ) / 60
                row.update(observer_h=hours, sessions=sessions, wall_h=wall)
            budget.append(row)
        environment = Environment(
            undefined=StrictUndefined, autoescape=True, keep_trailing_newline=True
        )
        # All untrusted prose is escaped explicitly for Markdown, not HTML output.
        from markupsafe import Markup

        escape = _design_text if designed else _text
        environment.filters["md"] = lambda value: Markup(escape(value))  # nosec B704 - escaped above
        environment.filters["jsonblock"] = lambda value: Markup(_fence(value))  # nosec B704 - fenced JSON
        markdown = environment.from_string(template).render(
            config=config,
            draw_bytes=sample_count(config.conditioning),
            # The pinned standard deviation of a byte; None for a study that pins none.
            byte_std_pin=amplifier_pins(config.conditioning).get("qr_population_std"),
            entropy=[Markup(p) for p in entropy_paragraphs(config)],  # nosec B704 - harness text
            creative=creative_sentence(config),
            # Harness text, like the entropy paragraphs: printed as it is written.
            seed_rule=Markup(seed_sentence(config)),  # nosec B704
            shared_cards=Markup(SHARED_CARDS_LIMIT),  # nosec B704
            schedule=(
                [Markup(p) for p in schedule_paragraphs(config, plan, self.cards)]  # nosec B704
                if designed
                else []
            ),
            config_json=canonical_json(config),
            config_hash=config_hash(config),
            readiness_json=canonical_json(report) if report is not None else "null",
            readiness=report,
            plan=plan,
            plan_json=plan.canonical_json(),
            cards=card_rows,
            arms=arms,
            budget=budget,
            base_tokens=sum(
                row["tokens"]
                for row, arm in zip(budget, config.arms, strict=True)
                if arm.availability == "available"
            ),
            assets=assets,
            warnings=warnings,
            expectations=config.expectations
            or "Not stated; record prior expectations before publishing.",
            # The hash names the template these bytes were rendered from.
            template_hash=prereg_hash(template),
            **_design_context(config, plan, self.cards, tier0, report is not None),
        )
        markdown = normalize_lf(markdown)
        added = registered_rules_section(config)
        if added:
            # Before the hashes, so that the document still ends with its frozen inputs.
            head, heading, tail = markdown.rpartition(_HASHES_HEADING)
            markdown = f"{head}{added}{heading}{tail}" if heading else f"{markdown}\n{added}"
        return markdown


def load_renderer(
    *, cards: Mapping[str, EvalCard] | None = None, repo_root: Path = REPO_ROOT
) -> Renderer:
    registry = dict(cards) if cards is not None else load_cards(repo_root / "evals")
    assets: dict[str, str | None] = {}
    paths = {
        "questionnaires": repo_root / "config/questionnaires.yaml",
        "target_pool": repo_root / "evals/_pools/targets_200.yaml",
    }
    for card in registry.values():
        if card.dataset.scheme == "repo":
            candidate = (repo_root / card.dataset.source.split(":", 1)[1]).resolve()
            if not candidate.is_relative_to(repo_root.resolve()):
                raise ValueError("dataset path escapes repository")
            paths[f"dataset:{card.id}"] = candidate
    for name, path in paths.items():
        if path.is_file():
            assets[name] = prereg_hash(path.read_text(encoding="utf-8"))
        elif path.is_dir():
            manifest = {
                p.relative_to(path).as_posix(): prereg_hash(p.read_text(encoding="utf-8"))
                for p in sorted(path.rglob("*"))
                if p.is_file()
            }
            assets[name] = config_hash(manifest) if manifest else None
        else:
            assets[name] = None
    template = (REPO_ROOT / "docs/prereg-template.md.j2").read_text(encoding="utf-8")
    design_template = (REPO_ROOT / "docs/prereg-design-template.md.j2").read_text(encoding="utf-8")
    return Renderer(template, MappingProxyType(registry), MappingProxyType(assets), design_template)


def render(
    study_config: StudyConfig,
    readiness: BaseModel | None = None,
    expectations: str | None = None,
    *,
    renderer: Renderer | None = None,
) -> str:
    """Render with explicit immutable inputs, or load the repository defaults."""
    return (renderer if renderer is not None else load_renderer()).render(
        study_config, readiness, expectations
    )
