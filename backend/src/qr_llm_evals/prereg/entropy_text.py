"""What a study registers about its entropy, its schedule and its seeds, in sentences.

The paragraphs of a pre-registration that state the draw, the conditioning,
how the arms are sent, the order of the matched sets and the seed rule (spec
3.6, R40).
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
    AES_BLOCK_BYTES,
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
    """How a study's arms are sent and in which order (``cards/schedule.py``).

    Version 2 of the schedule: two lines of samples, the quantum line and the
    pseudo-random line, each in the registered order across its arms and each
    on its own streams. The paragraphs say what that does not hold equal,
    which is a limit of validity and not a test.
    """
    key = schedule.schedule_key(config_hash(config), plan.plan_hash)
    selected = [cards[s.card_id] for s in config.cards if s.card_id in cards]
    inspect = [card for card in selected if card.engine == "inspect"]
    inspect_text = (
        f"In this study those are {', '.join(f'`{card.id}`' for card in inspect)}."
        if inspect
        else "This study selects none."
    )
    conditioned = (
        "; and every draw of a quantum arm on the conditioned path is AES-conditioned"
        if config.conditioning is not None and config.conditioning.mode == "aes128"
        else ""
    )
    return [
        "The arms of this study are not interleaved in time. A run has two lines of samples. "
        "The quantum line holds the samples of the arms that draw from a card of the entropy "
        "server; the pseudo-random line holds the samples of every other arm. A line is in "
        "prompt order across its arms: the first matched set of an eval on every arm of the "
        "line, then the second on every arm, in the registered order (below), so that no arm "
        "runs ahead of the other arms of its source. Of the harness's limit on requests in "
        "flight at most half, rounded down, are streams of the quantum line, and the others "
        "are streams of the pseudo-random line; a study without a quantum arm has one line "
        "and every stream. A stream takes the next sample of its own line when its last one "
        "has ended, and never a sample of the other line. No reply waits for a reply of the "
        "other source, and a line does not wait for the other line to finish a prompt or an "
        "eval. A matched set is one prompt, one repetition and one told condition of an eval, "
        "on every arm that has it. It is the unit of the analysis, in which the registered "
        "tests compare the arms, and it is not a unit of time: the replies of a set are not "
        "generated together. The samples of supervised arms wait for an observer's session. "
        "They stand in lines of their own, one for each source and by the same rule, so that "
        "they hold back no other arm, and their requests count against the streams of their "
        "source.",
        "Replies of quantum arms share the cards of the entropy server. The harness holds no "
        "reply back for a card. The entropy server gives a new reply the card that serves the "
        "fewest replies at that moment and serves the whole reply from that card, and the card "
        "is stored with the reply.",
        "The order is fixed by this document and by nothing else. The schedule key is the "
        f"SHA-256 of `{schedule.SCHEDULE_PREFIX}<config_hash>:<plan_hash>`, the two hashes "
        f"printed under Hashes and frozen inputs; for this study it is `{key}`. The evals run "
        "in the order of the study, and a line begins the next eval when the samples of the "
        "one before are taken, whether or not the other line is through it. Within an eval a "
        "line takes the sets in ascending order of the SHA-256 of "
        "`<schedule key>:<eval id>:<set id>`, where the set id is `<prompt id>/<repetition>`, "
        "followed by `/<told condition>` when the eval has one. Within a set it takes its "
        "arms in ascending order of the SHA-256 of "
        "`<schedule key>:<eval id>:<set id>:<arm id>`, which is also the order in which the "
        "replies of a set are judged. Every hash is the lower-case hexadecimal digest of the "
        "UTF-8 text. No random number generator is used, so anyone who holds this document "
        "can compute the order again. An eval whose prompts are built from stored replies "
        "begins when both lines are through every other eval, and is generated in the same "
        "way. A run that is paused, stopped by a check or restarted goes on with both lines "
        "where they stopped: the same order, with the samples that have no completed reply.",
        "What this does not hold equal: the two sources are not sent at the same moments. "
        "The lines are balanced in order, not in time: a quantum reply and its control of the "
        "same prompt may start minutes or hours apart, because a line whose replies take "
        "longer falls behind the other line as the run goes on, and the replies of a matched "
        "set do not share a moment, the engine's batch or the load of the entropy server. A "
        "slow change of the engine or of a card during the run is therefore not cancelled "
        "within a set by design. What limits it: both lines run at the same time through the "
        "same order, and the arms of a source take each prompt together in their line; the "
        "random draws of a seeded control are fixed by its seed, whatever the load or the "
        f"hour{conditioned}. The time report (below) states how far apart the two lines ran. "
        "This is a limit of validity. It is not tested, and no result is corrected for it.",
        "The analysis reports when the samples were generated, from the times stored with "
        "each reply: per arm and eval the first, median and last start and the end of the "
        "last reply; per line the largest number of its replies in flight at one moment; per "
        "pair of arms the mean and the largest difference of their start times within a set; "
        "over the sets, the time between the earliest and the latest start of a set's arms, "
        "the same among the arms of each line, and the difference between the mean start of "
        "its quantum arms and of its other arms, which is how far one line ran ahead of the "
        "other (median, 90th percentile and largest, for the sources also the mean with its "
        "sign, overall and for each eval); how many sets had all their arms, and at least two "
        "of them, in flight at one moment; and the sets whose replies were generated in more "
        "than one sitting, which are counted and left out of the differences. The report "
        "describes the run; it tests nothing, excludes nothing and corrects no result.",
        "Evals that run through Inspect are dispatched by Inspect, one sample at a time on "
        "each arm and in Inspect's own order of the dataset, with the arms side by side. "
        "Their samples are not put into the two lines; their requests still count against "
        "the streams of their arm's line, so quantum replies have at most half of the limit "
        "there too. They begin when both lines are through the evals that do not read stored "
        f"replies. {inspect_text}",
    ]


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
    "The engine and the cards of the entropy server are shared. The replies of a study's "
    "quantum arms share the cards among themselves, and the harness lets one run generate at "
    "a time on its backend. People share the engine with the study: up to four of their "
    "requests start at once beside the study's streams; more wait for a slot and may take "
    "one of the study's when it frees, because research waits behind people in the engine's "
    "queue. No reply of the study is interrupted for a person's. While people use the engine "
    "every reply in flight is slower, and on a card a person's draw goes first. A reply the "
    "engine preempted when its memory ran out is counted and reported, and neither excluded "
    "nor generated again. A second backend on the same machine is not held back by this "
    "one; the operator's rule is that none generates while a study does."
)


def registered_rules_section(
    config: StudyConfig, plan: StatisticalPlan, cards: Mapping[str, EvalCard]
) -> str:
    """What a study with a conditioning block and no design block adds to its document.

    Such a study is rendered from the template of studies without either
    block, which is frozen, says of the seed and of a fallback what held
    before the block existed, and says nothing of how the arms are sent. This
    section, placed before the hashes, says what holds for the study: its
    entropy, its seed rule, the fallback rule, the schedule and that the
    cards are shared. Empty for every other study: a designed study's
    template says all of it, and a study without a conditioning block goes by
    what the frozen template says.
    """
    if config.conditioning is None or config.design is not None:
        return ""
    how_sent, *order_and_report = schedule_paragraphs(config, plan, cards)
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
        f"**The schedule.** {how_sent}",
        *order_and_report,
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
            f"{_count(conditioning.raw_bytes_read() // AES_BLOCK_BYTES)} blocks, "
            f"{_count(conditioning.raw_bytes_read())} raw bytes, are read from the card for "
            "one token. The key is public: it is printed here and echoed by the server with every "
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
    "creative_sentence",
    "entropy_paragraphs",
    "registered_rules_section",
    "schedule_paragraphs",
    "seed_sentence",
]
