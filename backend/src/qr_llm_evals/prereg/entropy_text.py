"""What a study registers about its entropy, its schedule and its seeds, in sentences.

The paragraphs of a pre-registration that state the draw, the conditioning,
the two cards, the order of the matched sets and the seed rule (spec 3.6, R40).
:mod:`~qr_llm_evals.prereg.render` puts them into the document; nothing here
renders a template.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from qr_llm_evals.cards import result_checks, schedule
from qr_llm_evals.cards.schema import EvalCard
from qr_llm_evals.cards.statistical_plan import StatisticalPlan
from qr_llm_evals.models.schema import (
    CONDITIONED_SOURCES,
    StudyConfig,
    config_hash,
)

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
    pairs = pair_rule(config)
    reported = (
        "the share of replies that were not in the first part of their set and how long after "
        "the first reply of their set the replies started, and, for the parts, the time "
        "between the first and the last start within a part"
        if pairs
        else "the share of replies that were sent in a later wave and how long after "
        "the first reply of their set the replies started"
    )
    return [
        sets_paragraph(config),
        pair_paragraph(config) if pairs else card_paragraph(config),
        order_paragraph(key),
        "The analysis reports when the samples were generated: per arm and eval the first, "
        "median and last start, per pair of arms the mean and the largest difference of "
        "their start times within a set, the share of sets whose arms were all in flight at "
        "one moment, the sets completed in more than one sitting, and, for each arm and for "
        f"each side, {reported}. The report describes the run; it "
        "tests nothing, excludes nothing and corrects no result.",
        "Evals that run through Inspect are dispatched by Inspect, one arm after another, and "
        f"are not interleaved. {inspect_text}",
    ]


def pair_rule(config: StudyConfig) -> bool:
    """Whether a run of this study is sent under the pair rule (``cards/schedule.version_for``).

    The document states the rule a run of the study starts under: the pair
    rule for a study with a conditioning block, sets and waves for any other.
    """
    return schedule.version_for(config.conditioning is not None) == schedule.PAIR_RULE


def sets_paragraph(config: StudyConfig) -> str:
    """What a matched set is, and whether it is sent whole or in parts."""
    opening = (
        "Each eval that runs on the harness's own runner is generated in matched sets. A "
        "matched set is one prompt, one repetition and one told condition of the eval, on "
        "every arm that has it and shares its observer mode: supervised and unsupervised "
        "arms form separate sets, because a supervised sample waits for an observer's "
        "session."
    )
    if not pair_rule(config):
        return (
            f"{opening} The arms of a set share the engine's batch, the entropy server's load "
            "and the moment, as far as the cards of the entropy server allow, and every arm of "
            "a set has finished before the next set is taken in its place."
        )
    return (
        f"{opening} A set is not sent whole. It is cut into parts, the arms of a part are sent "
        "at one moment and share the engine's batch and the entropy server's load from there, "
        "and the next part is sent as soon as a card of the entropy server and the harness's "
        "limit on requests in flight allow, whether or not the replies sent before it have "
        "ended (next paragraph)."
    )


def schedule_limit(config: StudyConfig) -> str:
    """What the validity limits of a designed study say about how its sets are sent."""
    if not pair_rule(config):
        return (
            "A set with more quantum arms than the entropy server has cards is sent in waves "
            "that hold both sources alike; the replies of a later wave start later than the "
            "first of their set, and the time report shows by how much on each side."
        )
    return (
        "A set is sent in parts, each one quantum arm and its share of the other arms, and a "
        "part is sent as soon as a card of the entropy server is free: the replies of a set "
        "do not all start together, and replies of different sets are in flight together. The "
        "time report shows for each side how much later than the first reply of their set the "
        "replies started, and how far apart the replies of one part started. What is in flight "
        "beside a reply after it has started is not held equal between the sources."
    )


def order_paragraph(key: str | None) -> str:
    """How the order of the sets and of the arms follows from the two registered hashes.

    ``key`` is the study's schedule key; ``None`` where the document cannot
    print it (the section added to a study without a design block).
    """
    this_study = f"; for this study it is `{key}`" if key else ""
    return (
        "The order is fixed by this document and by nothing else. The schedule key is the "
        f"SHA-256 of `{schedule.SCHEDULE_PREFIX}<config_hash>:<plan_hash>`, the two hashes "
        f"printed under Hashes and frozen inputs{this_study}. The evals run "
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
        "the missing arms of a set it left half done."
    )


def _arm_count(count: int, noun: str) -> str:
    return f"{count} {noun}" if count == 1 else f"{count} {noun}s"


def card_paragraph(config: StudyConfig) -> str:
    """What the two cards of the entropy server do to a matched set under sets and waves.

    For a study that starts under schedule version 1 (no conditioning block);
    :func:`pair_paragraph` is the same for the pair rule. The split of a set
    into waves is the runner's (``cards.schedule.waves``), so the document
    states the waves the run will send, with this study's arms.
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


def pair_paragraph(config: StudyConfig) -> str:
    """How the pair rule sends a matched set of this study (``cards.schedule.parts``).

    The cut of a set into parts is the runner's, so the document states the
    parts the run will send, with this study's arms, and the share of late
    starts on each side that follows from them.
    """
    cards = schedule.CARD_STREAMS
    opening = (
        f"The entropy server has {cards} quantum cards, and a reply that draws from a card "
        f"has one of its own. At most {cards} replies of quantum arms are therefore in "
        "flight at any moment of the run, in every study; a reply that draws from no card "
        "is limited only by the harness's limit on requests in flight."
    )
    line = (
        "The parts of an eval form one line, set after set, and the next part is sent when a "
        "card is free for its quantum arm and the limit on requests in flight has room for "
        "all its replies; the arms of a part are started together."
    )
    texts = []
    for mode in ("unsupervised", "supervised"):
        lane = [a for a in config.arms if a.observer_mode == mode and a.availability == "available"]
        quantum = [a.id for a in lane if a.source == "qrng"]
        others = [a.id for a in lane if a.source != "qrng"]
        if not quantum:
            continue
        sizes = [len(part) - 1 for part in schedule.parts([*quantum, *others], set(quantum))]
        n_q, n_c = len(quantum), len(others)
        if n_q == 1:
            company = f" and its {_arm_count(n_c, 'other arm')}" if n_c else ""
            texts.append(
                f"A matched set of the {mode} arms of this study is one part: its quantum arm"
                f"{company}, started together, so no reply of a set starts later than another. "
                f"{line} A set does not wait for the replies of the set before it, and up to "
                f"{cards} sets are in flight at a time, one on each card, where the limit on "
                "requests in flight carries them."
            )
            continue
        if len(set(sizes)) == 1:
            each = f" and {_arm_count(sizes[0], 'other arm')}" if sizes[0] else ""
            cut = f"each part is one quantum arm{each}"
        else:
            cut = "in this order, " + ", then ".join(
                "one quantum arm" + (f" and {_arm_count(size, 'other arm')}" if size else " alone")
                for size in sizes
            )
        paired = (
            "The quantum arms and the other arms are both taken in the set's arm order (next "
            "paragraph), so which other arm starts with which quantum arm follows the "
            "registered hashes and differs from set to set."
            if n_c
            else "The quantum arms are taken in the set's arm order (next paragraph)."
        )
        late_q, late_c = n_q - 1, n_c - sizes[0]
        if late_q * n_c == late_c * n_q:
            others_late = f" and {late_c} of the {_arm_count(n_c, 'other arm')}" if n_c else ""
            balance = (
                f"A reply is late when it is not in the first part of its set: {late_q} of the "
                f"{n_q} quantum arms{others_late} in every set, each arm in turn. "
                + (
                    "Every part holds the two sides in the same proportion, so a late start is "
                    "as frequent among the other arms as among the quantum arms, and a "
                    "difference that comes from when a reply started cannot stand in for the "
                    "difference between the sources."
                    if n_c
                    else ""
                )
            ).rstrip()
        else:
            balance = (
                f"A reply is late when it is not in the first part of its set: {late_q} of the "
                f"{n_q} quantum arms and {late_c} of the {_arm_count(n_c, 'other arm')} in "
                "every set. The shares are not equal, because the other arms cannot be divided "
                "evenly over the quantum arms, so a late start is more frequent on one side, "
                "and a difference that comes from starting later is not separated from the "
                "difference between the sources."
            )
        texts.append(
            f"A matched set of the {mode} arms of this study is cut into {n_q} parts: {cut}. "
            f"{paired} {line} The replies of a set therefore do not all overlap in time, and "
            f"parts of different sets are in flight together. {balance} What is in flight "
            "beside a reply after it has started is not held equal: the next part is sent when "
            "a quantum reply has ended, not when another arm's has."
        )
    if not texts:
        texts.append(
            "No arm of this study draws from a card: a matched set is one part, its arms are "
            "started together, and as many sets are in flight as the limit on requests in "
            "flight carries."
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
    what holds for the study: its entropy, its seed rule, the fallback rule,
    how its matched sets are sent (the frozen template says nothing about
    the schedule) and that the cards are shared. Empty for every other
    study: a designed study's template says all of it, and a study without a
    conditioning block goes by what the frozen template says.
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
        f"**The schedule.** {sets_paragraph(config)}",
        pair_paragraph(config),
        order_paragraph(None),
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


__all__ = [
    "REFERENCE_CHOICE",
    "SHARED_CARDS_LIMIT",
    "card_paragraph",
    "creative_sentence",
    "entropy_paragraphs",
    "order_paragraph",
    "pair_paragraph",
    "pair_rule",
    "registered_rules_section",
    "schedule_limit",
    "schedule_paragraphs",
    "seed_sentence",
    "sets_paragraph",
]
