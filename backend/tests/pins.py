"""Helpers shared by test files (moved out of test_schemas.py; a test file imports no other test file)."""

from __future__ import annotations

#: Pinned vectors. If you changed the fixture or the canonicalisation on
#: purpose, recompute with ``config_hash(StudyConfig.model_validate(fixture))``.
#: Moved in 5b-2: the fixture gained the default conditioning block (AES-128, 88).
STUDY1_CONFIG_HASH = "b3e6de9d479ca05c470949f9f345549e2db3c0789c90364b120f2483e28553a9"


#: The designed Study 1 template, written by ``scripts/gen_design_fixtures.py``.
#: The plan hash moves with anything a designed study registers (hypotheses,
#: sample sizes, the wording of its rules), so a change there is a decision.
#:
#: Both moved when the variance bound stopped counting the told cells of a
#: seeded run as independent values. The config: the template now runs the
#: self-referential probe at k = 24, the fewest repetitions at which its 30
#: prompts are still rated sufficient (at the card's k = 20 they are marginal).
#: The plan: the probe's sample size under the corrected bound, the two new
#: sample-size fields (``control_floor``, ``k_recommended``) and the planned
#: generations that follow from k = 24.
#:
#: Both moved again when the template gained the AES-128 conditioning block a
#: new study is made with (zero key, 80 bits discarded, 4,800-byte draw). The
#: config: the block itself. The plan: it names the config hash.
#:
#: Both moved again when the template's three seeded control arms became
#: same-route controls (``prng_uniform_1``, ``_7``, ``_42``, the same seeds):
#: the recommended comparison draws its controls by the quantum arm's own call.
#: The config: the arms. The plan: its contrasts name the new arm ids, and it
#: names the config hash. With the seeded arms back (the ``in_engine_controls``
#: case of ``design.json``), the plan hash is the previous one.
#:
#: Both moved again on 13 December 2026, for two reasons made in one change.
#: The discard of a new study became 88 bits (40 of every 128 served; the
#: owner's decision after the cards' min-entropy was measured at about 89 bits
#: a block), so the template's conditioning block says 88. And the template no
#: longer names ``target_hit_ranking``, which is shelved (``cards/shelved.py``):
#: no run can produce its outcomes. The config: the block and the eval list.
#: The plan: it names the config hash and the card snapshot, which is one card
#: shorter. Moved again on 13 December 2026: the default draw of a new study is
#: 25,600 bytes (the size measured on the box for 12 streams, 6 of them quantum),
#: and the fixture is written with the defaults, so its block says 25,600. The
#: config: that one value. The plan: it names the config hash.
STUDY1_DESIGNED_CONFIG_HASH = "1eeebb84a3eb2e93e11b5c5b89f390923322e50314ab04851d47a9f96d80366d"


#: The plan of the designed fixture, written by scripts/gen_design_fixtures.py. Moved on
#: 14 December 2026: a new plan is made under decision matrix version 3 (the check of
#: replicate arms reported, not a gate; AUDIT-2 A2-008), so the plan names version 3
#: and the claim rule says so. The config hash did not move. Moved on 16 December 2026: the
#: canary's raised token limits are on four of the template's cards (altered_state_meq,
#: creative_diversity, introspection_scales, opinion_quantum_sampling), so the card snapshot
#: the plan names moved. Moved on 17 December 2026 for the same reason: the rehearsal's
#: raised limits are on two of the template's cards (creative_diversity 900 to 1,200,
#: self_referential_probe 800 to 1,600). The config hash did not move.
STUDY1_DESIGNED_PLAN_HASH = "a8378c0f85a0e68b0a4177133f95875c85cac099f296748dc32280b3f249c54e"
