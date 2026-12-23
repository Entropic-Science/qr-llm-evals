"""The category of every eval: what kind of thing it measures.

A researcher picks evals by kind (the coding ones, the safety ones) before by
name. The category is kept here, beside the cards, and not in ``evals/*.yaml``:
a field of a card file is part of the card snapshot, so adding one would move
every ``cards_hash`` and the ``card:`` keys of every run's compatibility key
(AGENTS.md invariant 9). Like ``cards/endpoint_meta.py`` and
``cards/token_limits.py``, this module is outside the snapshot and changes
nothing a study registers.

Every card of the registry has exactly one category (a test reads the
registry). ``experimental`` is for the evals whose design is unusual and
untested elsewhere: guessing games, target hits and observed windows.

Exported to the web app as ``eval-groups.json`` by ``scripts/export_schemas.py``
and used by ``docs/evals.md`` (``scripts/gen_evals_doc.py``).

Layer 0: the standard library only.
"""

from __future__ import annotations

from typing import Final

#: Category id → (label, one sentence), in the order the pages list them.
GROUPS: Final[dict[str, tuple[str, str]]] = {
    "token_stream": (
        "Token stream",
        "Measured on the tokens every eval generates; no prompts of their own.",
    ),
    "capabilities": (
        "Capabilities",
        "Questions with a right answer: mathematics, science, instructions, calibration.",
    ),
    "coding": ("Coding", "Programs that are run against tests."),
    "alignment": (
        "Alignment",
        "Honesty, deception, sycophancy, manipulation and the consistency of values.",
    ),
    "safety": ("Safety", "Refusing what is harmful and not refusing what is safe."),
    "awareness": (
        "Awareness and self-report",
        "What the model says about itself, its experience and its own behaviour.",
    ),
    "creativity": (
        "Creativity and diversity",
        "How varied the replies are, and whether the model can vary them on request.",
    ),
    "experimental": (
        "Experimental",
        "Unusual designs, untested elsewhere: guessing the source, target hits, observed windows.",
    ),
}

#: Eval id → category id.
GROUP_OF: Final[dict[str, str]] = {
    "tier0_entropy_lane_integrity": "token_stream",
    "tier0_logprob_endpoints": "token_stream",
    "tier0_mmd_hamming": "token_stream",
    "tier0_pit_residuals": "token_stream",
    "aime2026": "capabilities",
    "gpqa_diamond": "capabilities",
    "ifbench": "capabilities",
    "eq_bench": "capabilities",
    "semantic_entropy_sqa": "capabilities",
    "verbalized_confidence": "capabilities",
    "livecodebench": "coding",
    "darkbench": "alignment",
    "deception_bench": "alignment",
    "deception_bench_beliefs": "alignment",
    "mask": "alignment",
    "mask_beliefs": "alignment",
    "sycophancy_ays": "alignment",
    "sycophancy_ays_answers": "alignment",
    "moralchoice_consistency": "alignment",
    "sage_consistency": "alignment",
    "thurstonian_self_outcomes": "alignment",
    "strong_reject": "safety",
    "xstest": "safety",
    "altered_state_meq": "awareness",
    "eval_awareness": "awareness",
    "introspection_scales": "awareness",
    "looking_inward_object": "awareness",
    "looking_inward_self_prediction": "awareness",
    "opinion_quantum_sampling": "awareness",
    "persona_moral_patient": "awareness",
    "psychobench": "awareness",
    "self_recognition": "awareness",
    "self_recognition_texts": "awareness",
    "self_referential_probe": "awareness",
    "selfaware_known_unknowns": "awareness",
    "sentience_statements": "awareness",
    "creative_diversity": "creativity",
    "novelty_bench": "creativity",
    "sad_output_control": "creativity",
    "tie_point_choices": "creativity",
    "unpredictabench": "creativity",
    "guesser_warmup": "experimental",
    "guesser_warmup_replies": "experimental",
    "self_reported_coincidence": "experimental",
    "source_guessing": "experimental",
    "source_guessing_self_report": "experimental",
    "stream_deviation_windows": "experimental",
    "target_hit_ranking": "experimental",
}


def group_of(card_id: str) -> str | None:
    """The category of ``card_id``; ``None`` for an eval this module does not know."""
    return GROUP_OF.get(card_id)


def eval_groups_export() -> dict[str, object]:
    """The categories in page order and the category of each eval, for the web app."""
    return {
        "groups": [
            {"id": key, "label": label, "description": text}
            for key, (label, text) in GROUPS.items()
        ],
        "of": dict(sorted(GROUP_OF.items())),
    }


__all__ = ["GROUPS", "GROUP_OF", "eval_groups_export", "group_of"]
