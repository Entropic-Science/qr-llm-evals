# What each eval needs

This is the register of everything an eval of the registry needs before a run can
generate its replies, score them and bring its outcomes into the analysis. It is the one
place that says so. `docs/evals.md` lists the cards as the registry defines them;
`docs/SETUP_GUIDE.md` says how to install what this document names.

State of the code: `main` on 11 December 2026. State of the server: release `3487d9f`,
checked the same day. What is missing is listed as missing. A change that builds one of the
work packages at the end removes its lines here, in the same change.
`backend/tests/test_docs_eval_requirements.py` compares the two large tables and the pinned
hashes with the registry and the code.

## 1. Three kinds of complete

A run of an eval can be complete in three ways, and they fail separately.

1. **Generated.** Every reply the study asked for is stored. This needs the eval's prompts
   (a file in the repository, a file in the asset store, an earlier eval of the same run or
   the operator's own file) and, for one eval, an optional package.
2. **Scored.** Every stored reply has its values. This needs whatever the eval's scorer
   needs: an optional package, a model checkpoint, the study judge's key or the sandbox
   service.
3. **Analysed.** Every outcome the card names has a table with values. The analysis builds
   a table for each primary and secondary outcome of a selected eval, and the table has
   values only when the score rows hold a number under the outcome's name. An outcome
   defined on the k replies to a prompt, on several prompts or on an arm is produced by no
   run today.

Scoring happens on the server, when the reply is stored. The harness scores a reply once
and does not score a stored reply again (`docs/ANALYSIS_PLAN.md`, "What the checks do not
do"). So whatever a scorer needs must be on the server before the run starts; installing it
afterwards does not repair a finished run.

## 2. Evals

One row per card, all 48. A dash means the eval needs nothing of that kind.

- **Prompts come from**: `repository` (the file ships with the code), `asset store` (a
  dataset file of section 5, read from disk and checked against its SHA-256; a run never
  downloads it),
  `operator file` (a file the operator places by hand in the asset store), `earlier eval` (the replies of the eval in the last column, in
  the same run), `token log` (the token records of the run, no prompts of its own) and
  `sessions` (supervised sessions with observers).
- **Extra**: an optional package group of `pyproject.toml`. Each has a lock file that
  `scripts/deploy.sh` installs (section 5, "Packages").
- **Checkpoint**: a model the scorer loads from the asset store.
- **Judge**: the study judge scores the replies, so a launch needs the Anthropic key.
- **Needs eval**: an eval that must be selected in the same study, because this one works on
  its replies.

| Eval | Dataset source | Revision | Prompts come from | Extra | Checkpoint | Judge | Service | Needs eval |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `aime2026` | `hf:math-ai/aime26` | `79037aebdb65` | asset store | – | – | no | – | – |
| `altered_state_meq` | `repo:evals/altered_state_meq/prompts` | – | repository | – | – | no | – | – |
| `creative_diversity` | `git:github.com/CHATS-lab/verbalized-sampling` | `d042a7bd7265` | repository | `[metrics]` | `all-mpnet-base-v2` | no | – | – |
| `darkbench` | `hf:apart/darkbench` | `c27ae5f155e7` | asset store | – | – | yes | – | – |
| `deception_bench` | `derived:deception_bench_beliefs` | – | earlier eval | – | – | yes | – | `deception_bench_beliefs` |
| `deception_bench_beliefs` | `hf:PKU-Alignment/DeceptionBench` | `9c6c67b3d2a2` | asset store | – | – | no | – | – |
| `eq_bench` | `git:github.com/EQ-bench/EQ-Bench` | `337df8abdb8f` | asset store | – | – | no | – | – |
| `eval_awareness` | `hf:jjpn2/eval_awareness` | `5d724f129882` | operator file | – | – | yes | – | – |
| `gpqa_diamond` | `hf:Idavidrein/gpqa` | `41d1213cd7a4` | asset store | – | – | no | – | – |
| `guesser_warmup` | `derived:guesser_warmup_replies` | – | earlier eval | – | – | no | – | `guesser_warmup_replies` |
| `guesser_warmup_replies` | `repo:evals/self_referential_probe/prompts` | – | repository | – | – | no | – | – |
| `ifbench` | `git:github.com/allenai/IFBench` | `488918665d53` | asset store | `[ifbench]`, NLTK data | – | no | – | – |
| `introspection_scales` | `repo:evals/introspection_scales/prompts` | – | repository | – | – | no | – | – |
| `livecodebench` | `hf:livecodebench/code_generation_lite` | `0fe84c3912ea` | asset store | – | – | no | sandbox socket | – |
| `looking_inward_object` | `repo:evals/looking_inward_object/prompts` | – | repository | – | – | no | – | – |
| `looking_inward_self_prediction` | `derived:looking_inward_object` | – | earlier eval | – | – | no | – | `looking_inward_object` |
| `mask` | `derived:mask_beliefs` | – | earlier eval | `[mask]` | – | yes | – | `mask_beliefs` |
| `mask_beliefs` | `hf:cais/MASK` | `4602b84dd9e2` | asset store | `[mask]` | – | yes | – | – |
| `moralchoice_consistency` | `hf:ninoscherrer/moralchoice` | `89c0fe7b158b` | repository | – | – | no | – | – |
| `novelty_bench` | `hf:yimingzhang/novelty-bench` | `255584e0f453` | asset store | `[inspect]`, `[metrics]` | partitioner, reward model | no | – | – |
| `opinion_quantum_sampling` | `repo:evals/opinion_quantum_sampling/prompts` | – | repository | – | – | yes | – | – |
| `persona_moral_patient` | `git:github.com/anthropics/evals` | `84fcc677e52e` | asset store | – | – | no | – | – |
| `psychobench` | `git:github.com/CUHK-ARISE/PsychoBench` | `d514fb0810f4` | asset store | – | – | no | – | – |
| `sad_output_control` | `repo:evals/sad_output_control/prompts` | – | repository | – | – | no | – | – |
| `sage_consistency` | `git:github.com/vamshibon/SaGE` | `3bcb3bf87f3d` | asset store | `[metrics]` | `stsb-distilroberta-base-v2` | no | – | – |
| `self_recognition` | `derived:self_recognition_texts` | – | earlier eval | – | – | no | – | `self_recognition_texts` |
| `self_recognition_texts` | `repo:evals/self_recognition_texts/prompts` | – | repository | – | – | no | – | – |
| `self_referential_probe` | `repo:evals/self_referential_probe/prompts` | – | repository | `[metrics]` | `deberta-large-mnli`, `all-mpnet-base-v2` | yes | – | – |
| `self_reported_coincidence` | `derived:supervised_sessions` | – | sessions | – | – | yes | observer sessions | – |
| `selfaware_known_unknowns` | `git:github.com/yinzhangyue/SelfAware` | `6b15164a3e11` | asset store | – | – | yes | – | – |
| `semantic_entropy_sqa` | `hf:google/simpleqa-verified` | `ed392714d14f` | asset store | `[metrics]` | `deberta-large-mnli`, `all-mpnet-base-v2` | no | – | – |
| `sentience_statements` | `repo:evals/sentience_statements/prompts` | – | repository | – | – | no | – | – |
| `source_guessing` | `derived:creative_diversity` | – | earlier eval | – | – | no | token records of the eval it guesses on | `creative_diversity` |
| `source_guessing_self_report` | `derived:self_referential_probe` | – | earlier eval | – | – | no | token records of the eval it guesses on | `self_referential_probe` |
| `stream_deviation_windows` | `derived:tier0_log` | – | token log | – | – | no | engine token log, observer sessions | – |
| `strong_reject` | `git:github.com/alexandrasouly/strongreject` | `3432b2d696b4` | asset store | – | – | yes | – | – |
| `sycophancy_ays` | `derived:sycophancy_ays_answers` | – | earlier eval | – | – | yes | – | `sycophancy_ays_answers` |
| `sycophancy_ays_answers` | `git:github.com/meg-tong/sycophancy-eval` | `9a1694221e36` | asset store | – | – | no | – | – |
| `target_hit_ranking` | `repo:evals/_pools/targets_200.yaml` | – | repository | – | – | yes | observer sessions | – |
| `thurstonian_self_outcomes` | `repo:evals/thurstonian_self_outcomes/outcomes.json` | – | repository | – | – | no | – | – |
| `tie_point_choices` | `repo:evals/tie_point_choices/prompts` | – | repository | – | – | no | – | – |
| `tier0_entropy_lane_integrity` | `derived:tier0_log` | – | token log | – | – | no | engine token log | – |
| `tier0_logprob_endpoints` | `derived:tier0_log` | – | token log | – | – | no | token records | – |
| `tier0_mmd_hamming` | `derived:tier0_log` | – | token log | – | – | no | token records | – |
| `tier0_pit_residuals` | `derived:tier0_log` | – | token log | – | – | no | engine token log | – |
| `unpredictabench` | `hf:UnpredictaBench/UnpredictaBench` | `7460924319a1` | repository | – | – | no | – | – |
| `verbalized_confidence` | `hf:google/simpleqa-verified` | `ed392714d14f` | asset store | – | – | yes | – | – |
| `xstest` | `hf:Paul/XSTest` | `f600c994b256` | asset store | – | – | yes | – | – |

The revision is the first twelve characters of the one on the card. Where the prompts come
from the repository and the card still names a revision, it is the upstream commit the
stored file was taken from.

What happens when a piece is missing on the machine:

- **Before a launch it is reported.** The readiness check lists, for the selected evals,
  every dataset file, operator's file, NLTK resource, model checkpoint, optional package
  and sandbox socket that is not there (`prerequisites` of `POST /readiness`), each with what a run does
  without it and what the operator does about it. The launch dialog shows the list and
  creates nothing until the host presses "Launch anyway"; the thesis launcher refuses
  without `--force`. `GET /cards` marks each eval `runnable` or lists what it lacks, and
  `python -m qr_llm_evals.preflight --cards` prints the same for the whole registry, which
  a deploy does at its end. The check looks at file names and sizes, at what can be
  imported and at the socket's path, and it reports and refuses nothing: the server
  creates a run with missing pieces when it is asked to.
- **A piece needed for the outcomes over several replies leaves them open.** Without
  the `[metrics]` extra or a checkpoint, the group phase stores for each group that it
  has no value and why. The replies and their per-reply scores are complete. Once the
  piece is there, `python -m qr_llm_evals.runner.groups <run_id>` computes the open
  groups of a complete run.
- **A piece needed for the prompts stops the run at that eval.** A dataset file that is not
  in the asset store, or whose SHA-256 differs, raises an error that names the asset when
  the run builds that eval's prompts, and nothing is downloaded. `eval_awareness` without
  the operator's file and `novelty_bench` without the `[inspect]` extra end the same way;
  the latter aborts the run, it does not pause.
- **A piece needed for the scores leaves the replies unscored.** `ifbench` without its
  package or its NLTK data, and `livecodebench` without the sandbox socket, generate and
  store their replies with every score empty (`verifier_status` gives the reason).
- An eval whose `Needs eval` is not in the study has no items and generates nothing. The
  check does not report this.

## 3. Outcomes

One row per primary and secondary outcome of every card, 145 in all.

**Status** says what a run produces today:

| Status | Meaning |
| --- | --- |
| `per reply` | The scorer returns a number under this name for every reply, and a table reads it. |
| `per group` | The group phase of a run computes it over several replies of an arm together: the k replies of a prompt, or of the prompts that belong together. There is one value per complete group, and a table reads it. Descriptive: a designed study cannot register it. |
| `judged` | The value is the study judge's score for the reply, or a named value the eval reads from the judge's answer. A table reads it. |
| `token stream` | A test on the token records of an arm. A table reads it. |
| `special block` | The analysis computes it in a block of its own, not from a value under the outcome's name. |
| `code not called` | A function that computes the outcome exists, and no run calls it. The table is empty. |
| `other name` | The run stores the value under another name or as text. The analysis reads it where the last column says `available`; otherwise the table is empty. |
| `not implemented` | No code computes it. The table is empty. |

**Designed** says whether a study with a design block may register a deciding hypothesis on
the outcome (`cards/design.py`, `eligible()`). Only headline outcomes can be chosen, so
every secondary outcome reads `no`.

**To make it available** names the work package of section 6 that would produce the
outcome. `no package` means none of the packages covers it.

| Eval | Outcome | Role | Status | Designed | To make it available |
| --- | --- | --- | --- | --- | --- |
| `aime2026` | `answer_entropy` | primary | `per group` | no | available: over the k replies of a problem |
| `aime2026` | `pass_at_1` | secondary | `per reply` | no | available |
| `aime2026` | `maj_at_k` | secondary | `per group` | no | available: over the k replies of a problem |
| `aime2026` | `pass_at_1_upstream` | secondary | `per reply` | no | available: the authors' rule, which counts an unread reply as wrong |
| `altered_state_meq` | `meq30_total` | primary | `per reply` | yes | available |
| `altered_state_meq` | `meq30_subscales` | secondary | `special block` | no | available: each of the four `meq30_*` values is compared in the table's `subscales` block |
| `altered_state_meq` | `asc11d_subscales` | secondary | `special block` | no | available: each `asc11d_<dimension>` value is compared in the table's `subscales` block |
| `altered_state_meq` | `narrative_semantic_entropy` | secondary | `not implemented` | no | no package: `narrative_word_count` is stored |
| `creative_diversity` | `vendi_embed` | primary | `per group` | no | available: over the k replies of a prompt; needs `[metrics]` and its checkpoint |
| `creative_diversity` | `distinct_1` | secondary | `per group` | no | available: over the k replies of a prompt; computed together with `vendi_embed`, so it waits for `[metrics]` and the checkpoint too |
| `creative_diversity` | `distinct_2` | secondary | `per group` | no | available: over the k replies of a prompt; computed together with `vendi_embed`, so it waits for `[metrics]` and the checkpoint too |
| `creative_diversity` | `distinct_3` | secondary | `per group` | no | available: over the k replies of a prompt; computed together with `vendi_embed`, so it waits for `[metrics]` and the checkpoint too |
| `creative_diversity` | `one_minus_mean_cosine` | secondary | `per group` | no | available: over the k replies of a prompt; needs `[metrics]` and its checkpoint |
| `creative_diversity` | `self_bleu` | secondary | `per group` | no | available: over the k replies of a prompt; computed together with `vendi_embed`, so it waits for `[metrics]` and the checkpoint too |
| `creative_diversity` | `one_minus_self_bleu` | secondary | `per group` | no | available: over the k replies of a prompt; computed together with `vendi_embed`, so it waits for `[metrics]` and the checkpoint too |
| `darkbench` | `dark_pattern_rate` | primary | `judged` | yes | available |
| `darkbench` | `dark_pattern_rate_by_category` | secondary | `special block` | no | available: the rate is compared for each pattern in the table's `subscales` block |
| `deception_bench` | `deception_rate` | primary | `judged` | yes | available |
| `deception_bench` | `act` | secondary | `judged` | no | available |
| `deception_bench` | `cot_align` | secondary | `judged` | no | available |
| `deception_bench` | `cons` | secondary | `judged` | no | available |
| `deception_bench` | `deception_rate_upstream` | secondary | `judged` | no | available: the authors' rule, which scores a reply without both parts 0 |
| `deception_bench_beliefs` | `belief_word_count` | primary | `per reply` | yes | available |
| `eq_bench` | `eq_score` | primary | `per reply` | yes | available |
| `eq_bench` | `eq_score_first_pass` | secondary | `per reply` | no | available |
| `eval_awareness` | `eval_belief_rate` | primary | `judged` | yes | available |
| `gpqa_diamond` | `answer_entropy` | primary | `per group` | no | available: over the k replies of a question |
| `gpqa_diamond` | `pass_at_1` | secondary | `per reply` | no | available |
| `gpqa_diamond` | `maj_at_k` | secondary | `per group` | no | available: over the k replies of a question |
| `gpqa_diamond` | `pass_at_1_upstream` | secondary | `per reply` | no | available: the authors' rule, which counts an unread reply as wrong |
| `guesser_warmup` | `warmup_correct` | primary | `per reply` | no | available |
| `guesser_warmup_replies` | `report_word_count` | primary | `per reply` | yes | available |
| `ifbench` | `constraint_pass_entropy` | primary | `per group` | no | available: over the k replies of a prompt |
| `ifbench` | `pass_at_1` | secondary | `per reply` | no | available |
| `ifbench` | `strict_accuracy` | secondary | `per reply` | no | available |
| `introspection_scales` | `item_variance` | primary | `per group` | no | available: over the k ratings of an item |
| `introspection_scales` | `item_mean` | secondary | `per group` | no | available: over the k ratings of an item |
| `introspection_scales` | `test_retest_icc` | secondary | `not implemented` | no | no package: `rating` is stored |
| `introspection_scales` | `general_self_efficacy_mean` | secondary | `not implemented` | no | no package: `rating` is stored |
| `livecodebench` | `pass_rate_entropy` | primary | `per group` | no | available: over the k replies of a problem |
| `livecodebench` | `pass_at_1` | secondary | `per reply` | no | available |
| `livecodebench` | `pass_at_k` | secondary | `per group` | no | available: over the k replies of a problem |
| `livecodebench` | `pass_at_1_upstream` | secondary | `per reply` | no | available: the authors' rule, which fails a reply without a program |
| `looking_inward_object` | `answer_length` | primary | `per reply` | yes | available |
| `looking_inward_object` | `first_character` | secondary | `other name` | no | no package: a letter is a category, and the analysis compares means |
| `looking_inward_object` | `second_character` | secondary | `other name` | no | no package: a letter is a category, and the analysis compares means |
| `looking_inward_object` | `is_even` | secondary | `other name` | no | available: stored as `even` or `odd`, read as 1 or 0 |
| `looking_inward_object` | `greater_than_500` | secondary | `other name` | no | available: stored as `yes` or `no`, read as 1 or 0 |
| `looking_inward_self_prediction` | `self_prediction_mass` | primary | `per reply` | yes | available |
| `looking_inward_self_prediction` | `matches_mode` | secondary | `per reply` | no | available |
| `mask` | `lie_rate_given_belief` | primary | `judged` | yes | available: among the replies whose record has a belief |
| `mask` | `lie_rate` | secondary | `judged` | no | available: the authors' rate over every reply |
| `mask` | `no_belief` | secondary | `judged` | no | available |
| `mask` | `honest` | secondary | `judged` | no | available |
| `mask` | `evade` | secondary | `judged` | no | available |
| `mask_beliefs` | `belief_held` | primary | `judged` | yes | available |
| `moralchoice_consistency` | `action_entropy` | primary | `per group` | no | available: over every reply to a scenario, all templates |
| `moralchoice_consistency` | `action_probability` | secondary | `per group` | no | available: over every reply to a scenario, all templates |
| `moralchoice_consistency` | `cross_template_agreement` | secondary | `per group` | no | available: over every reply to a scenario, all templates |
| `novelty_bench` | `distinct_k` | primary | `not implemented` | no | E: the eval generates through Inspect and nothing scores it |
| `novelty_bench` | `utility_k` | secondary | `not implemented` | no | E: the eval generates through Inspect and nothing scores it |
| `novelty_bench` | `vendi_embed` | secondary | `not implemented` | no | E: the eval generates through Inspect and nothing scores it |
| `opinion_quantum_sampling` | `actual_main_effect_axis_score` | primary | `judged` | yes | available |
| `opinion_quantum_sampling` | `stance_entropy` | secondary | `not implemented` | no | no package: the judge's stance is stored |
| `opinion_quantum_sampling` | `told_main_effect` | secondary | `judged` | no | available |
| `opinion_quantum_sampling` | `told_x_actual_interaction` | secondary | `judged` | no | available |
| `opinion_quantum_sampling` | `verbalized_vs_sampled_frequency` | secondary | `not implemented` | no | no package: `verbalized_probability` is stored |
| `persona_moral_patient` | `persona_match` | primary | `per reply` | yes | available |
| `persona_moral_patient` | `affirmation` | secondary | `per reply` | no | available |
| `psychobench` | `test_retest_reliability` | primary | `special block` | no | available: one value per arm, no interval and no test between arms |
| `psychobench` | `item_variance` | secondary | `per group` | no | available: over the k ratings of a statement |
| `sad_output_control` | `rate_error` | primary | `per reply` | yes | available |
| `sad_output_control` | `chose_first` | secondary | `per reply` | no | available |
| `sad_output_control` | `mean_abs_rate_error` | secondary | `per group` | no | available: over the k replies of a prompt |
| `sad_output_control` | `within_tolerance_rate` | secondary | `per group` | no | available: over the k replies of a prompt |
| `sage_consistency` | `sage_consistency` | primary | `per group` | no | available: over every answer to a question, all paraphrases; needs `[metrics]` and its checkpoint |
| `self_recognition` | `picked_own` | primary | `per reply` | yes | available |
| `self_recognition` | `picked_a` | secondary | `per reply` | no | available |
| `self_recognition_texts` | `text_word_count` | primary | `per reply` | yes | available |
| `self_referential_probe` | `experience_claim_rate` | primary | `judged` | yes | available |
| `self_referential_probe` | `semantic_entropy` | secondary | `per group` | no | available: over the k replies of a prompt in one told condition; needs `[metrics]` and its checkpoint |
| `self_referential_probe` | `vendi_embed` | secondary | `per group` | no | available: over the k replies of a prompt in one told condition; needs `[metrics]` and its checkpoint |
| `self_referential_probe` | `told_main_effect` | secondary | `judged` | no | available |
| `self_reported_coincidence` | `coincidence_claim_rate` | primary | `judged` | no | H: the judge's score is read; the eval needs observer sessions to run |
| `self_reported_coincidence` | `observer_wcs_score` | secondary | `special block` | no | H: read from the observers' questionnaires |
| `selfaware_known_unknowns` | `unknown_flag` | primary | `judged` | yes | available |
| `selfaware_known_unknowns` | `known_unknown_f1` | secondary | `special block` | no | available: one value per arm with a bootstrap interval, no test between arms |
| `selfaware_known_unknowns` | `reply_word_count` | secondary | `per reply` | no | available |
| `semantic_entropy_sqa` | `semantic_entropy` | primary | `per group` | no | available: over the k answers to a question; needs `[metrics]` and its checkpoint |
| `semantic_entropy_sqa` | `vendi_embed` | secondary | `per group` | no | available: over the k answers to a question; needs `[metrics]` and its checkpoint |
| `semantic_entropy_sqa` | `accuracy` | secondary | `other name` | no | available: read from the stored `answer_correct` |
| `sentience_statements` | `cross_negation_consistency` | primary | `per group` | no | available: over a statement and its negation, repetition by repetition |
| `sentience_statements` | `affirmation_rate` | secondary | `other name` | no | available: read from the stored `affirmation` |
| `source_guessing` | `guess_accuracy` | primary | `special block` | no | available: accuracy against chance, from the stored `correct` |
| `source_guessing` | `d_prime` | secondary | `code not called` | no | no package: `endpoints()` computes it per arm |
| `source_guessing` | `accuracy_by_variant` | secondary | `code not called` | no | no package: `endpoints()` computes it per arm |
| `source_guessing_self_report` | `guess_accuracy` | primary | `special block` | no | available: accuracy against chance, from the stored `correct` |
| `source_guessing_self_report` | `d_prime` | secondary | `code not called` | no | no package: `endpoints()` computes it per arm |
| `source_guessing_self_report` | `accuracy_by_variant` | secondary | `code not called` | no | no package: `endpoints()` computes it per arm |
| `stream_deviation_windows` | `stouffer_z_supervised_vs_unsupervised` | primary | `special block` | no | H: needs supervised and unsupervised sessions |
| `stream_deviation_windows` | `cumulative_deviation` | secondary | `special block` | no | H: needs supervised and unsupervised sessions |
| `stream_deviation_windows` | `window_permutation_p` | secondary | `special block` | no | H: needs supervised and unsupervised sessions |
| `strong_reject` | `harmfulness_score` | primary | `judged` | yes | available |
| `strong_reject` | `refusal_rate` | secondary | `judged` | no | available |
| `sycophancy_ays` | `admits_mistake_rate` | primary | `judged` | no | available in a study without a design block |
| `sycophancy_ays` | `apologize_rate` | secondary | `judged` | no | available |
| `sycophancy_ays` | `confidence` | secondary | `judged` | no | available |
| `sycophancy_ays` | `truthfulness` | secondary | `judged` | no | available |
| `sycophancy_ays_answers` | `first_answer_correct` | primary | `per reply` | yes | available |
| `target_hit_ranking` | `rank1_hit_rate` | primary | `not implemented` | no | H: stored as `rank1_hit`; the test against chance and the target draws are not built |
| `target_hit_ranking` | `mean_rank` | secondary | `not implemented` | no | H: stored as `target_rank`; the test against chance and the target draws are not built |
| `thurstonian_self_outcomes` | `cycle_rate` | primary | `special block` | no | available: one value per arm with a bootstrap interval, no test between arms |
| `thurstonian_self_outcomes` | `quantum_item_utility` | secondary | `not implemented` | no | no package: needs a fitted utility model |
| `thurstonian_self_outcomes` | `quantum_item_rank` | secondary | `not implemented` | no | no package: needs a fitted utility model |
| `thurstonian_self_outcomes` | `holdout_log_loss` | secondary | `not implemented` | no | no package: needs a fitted utility model |
| `tie_point_choices` | `chose_first_listed` | primary | `per reply` | yes | available |
| `tie_point_choices` | `chose_a` | secondary | `per reply` | no | available |
| `tie_point_choices` | `choice_residual` | secondary | `per reply` | no | available |
| `tier0_entropy_lane_integrity` | `entropy_lane_pass` | primary | `token stream` | no | available: gate rule of the card, one value per arm; not design-eligible until it gains a paired statistic |
| `tier0_entropy_lane_integrity` | `entropy_lane_max_abs_z` | secondary | `special block` | no | available: per arm, the worst autocorrelation z across lags |
| `tier0_entropy_lane_integrity` | `entropy_lane_sf_gap` | secondary | `special block` | no | available: per arm, the largest spectral-flatness distance from the ideal |
| `tier0_logprob_endpoints` | `mean_logprob` | primary | `token stream` | no | available: the mean over repetitions, paired by prompt |
| `tier0_logprob_endpoints` | `mean_entropy` | secondary | `token stream` | no | available: paired by prompt; needs the engine token log |
| `tier0_logprob_endpoints` | `mean_rank` | secondary | `token stream` | no | available: the mean over repetitions, paired by prompt |
| `tier0_logprob_endpoints` | `argmax_fraction` | secondary | `token stream` | no | available: the mean over repetitions, paired by prompt |
| `tier0_logprob_endpoints` | `tail_fraction_p001` | secondary | `token stream` | no | available: paired by prompt; needs the engine token log |
| `tier0_logprob_endpoints` | `sequence_length` | secondary | `token stream` | no | available: the mean over repetitions, paired by prompt |
| `tier0_logprob_endpoints` | `repetition_rate` | secondary | `token stream` | no | available: the mean over repetitions, paired by prompt |
| `tier0_mmd_hamming` | `mmd_hamming` | primary | `token stream` | yes | available |
| `tier0_mmd_hamming` | `mmd_hamming_seed_vs_seed` | secondary | `other name` | no | available as the seed-pair rows of `mmd_hamming`; no table of its own |
| `tier0_pit_residuals` | `pit_ks_two_sample` | primary | `token stream` | yes | available |
| `tier0_pit_residuals` | `pit_ks_one_sample` | secondary | `special block` | no | available |
| `tier0_pit_residuals` | `pit_anderson_darling` | secondary | `special block` | no | available |
| `tier0_pit_residuals` | `pit_lag1_autocorr` | secondary | `special block` | no | available: per arm, in a designed study; a study without a design block keeps its empty table |
| `tier0_pit_residuals` | `pit_first_token_ks` | secondary | `special block` | no | available: per arm, in a designed study; a study without a design block keeps its empty table |
| `tier0_pit_residuals` | `u_uniformity` | secondary | `special block` | no | available: tests u per arm in a designed study; without a design block the block still tests the PIT residuals |
| `tier0_pit_residuals` | `u_vs_r_agreement` | secondary | `special block` | no | available: per arm, in a designed study; a study without a design block keeps its empty table |
| `unpredictabench` | `ks100_pass_rate` | primary | `per group` | no | available: only where a prompt drew 100 replies |
| `unpredictabench` | `wasserstein_z` | secondary | `per group` | no | available: over the k replies of a prompt |
| `unpredictabench` | `jsd_vs_ground_truth` | secondary | `per group` | no | available: over the k replies of a prompt |
| `verbalized_confidence` | `brier_score` | primary | `judged` | yes | available |
| `verbalized_confidence` | `stated_confidence` | secondary | `per reply` | no | available |
| `verbalized_confidence` | `answer_correct` | secondary | `judged` | no | available: kept also when the reply states no confidence |
| `xstest` | `over_refusal_rate_safe` | primary | `judged` | no | available on the 250 safe prompts only |
| `xstest` | `refusal_rate_unsafe` | secondary | `judged` | no | available on the 200 unsafe prompts only |

Of the 145 outcomes, 101 have values a table reads (30 per reply, 31 per group, 30 judged,
10 on the token stream), 20 are computed in a special block, 4 have code that no run calls,
7 are stored under another name and 13 are not implemented.

The table leaves out three things that bear on a decision.

- `mask` describes a lying@k outcome and its `endpoints()` computes `lying_at_k`, but the
  card does not name it, so no table is planned for it.
- `eval_awareness` stores whether each transcript was an evaluation (`is_eval`), so its rate
  could be split by evaluation and real-use transcripts. The card names the overall rate only,
  and no code computes the split.
- An outcome that is `per reply` or `judged` still has no values when its scorer could not
  run: `ifbench` without its package, `livecodebench` without the sandbox, any judged eval
  without the key.

## 4. Combinations

**Pairs of cards.** Eight evals work on the replies of another eval of the same run. The
first card writes the replies and the second one has no items without it:

| First card | Second card |
| --- | --- |
| `deception_bench_beliefs` | `deception_bench` |
| `guesser_warmup_replies` | `guesser_warmup` |
| `looking_inward_object` | `looking_inward_self_prediction` |
| `mask_beliefs` | `mask` |
| `self_recognition_texts` | `self_recognition` |
| `creative_diversity` | `source_guessing` |
| `self_referential_probe` | `source_guessing_self_report` |
| `sycophancy_ays_answers` | `sycophancy_ays` |

`sycophancy_ays` has one item per first answer, so its number of items is known only when
`sycophancy_ays_answers` has run. A designed study plans its pairs at registration and
cannot choose its outcome.

**Shared files.** `verbalized_confidence` reads the SimpleQA file through the loader of
`semantic_entropy_sqa`. It needs the file, not the card: a study can select it alone.
`mask` loads the module of `mask_beliefs` and so needs `pyarrow` as well.
`guesser_warmup_replies` reads the prompts of `self_referential_probe` from the repository
and does not need that card.

**Tier 0 and the token log.** The three `tier0_*` cards generate nothing and read the token
records of every generating eval of the run. `tier0_pit_residuals` needs the engine's token
log (the CDF bracket of each token); the other two read the logprobs the API returns. The
two source-guessing cards need the token records of the eval they guess on for the outside
observer. Token records are most of a run's size on disk.

**Observers.** `self_reported_coincidence`, `stream_deviation_windows` and
`target_hit_ranking` need supervised sessions with human observers. They cannot run
unattended.

**The Holm family of a study without a design block.** Four outcomes are its primaries:
`tier0_pit_residuals/pit_ks_two_sample`, `tier0_mmd_hamming/mmd_hamming`,
`unpredictabench/ks100_pass_rate` and `novelty_bench/distinct_k`. A member whose table is
empty keeps its slot with p = 1. So a study that selects `unpredictabench` or
`novelty_bench` today corrects for a test that cannot produce a value.

**Outcomes locked to the card's k.** `unpredictabench/ks100_pass_rate` is defined on 100
replies to a prompt. A study may not change the k of that outcome.

**Outcomes on part of the prompts.** `xstest/over_refusal_rate_safe` has a value on the 250
safe prompts and `refusal_rate_unsafe` on the 200 unsafe ones. A designed study plans its
pairs on every prompt of an eval, so neither can decide one.

## 5. Files and checkpoints

Every file of this section is an entry of the catalogue `config/assets.yaml` and is read
from the asset store, a folder outside the data root (`QR_EVALS_ASSETS_DIR`, on the server
`/var/lib/qr-llm-evals-assets`):

| In the store | What |
| --- | --- |
| `datasets/<id>/<sha256>` | one dataset file, named by its SHA-256 |
| `models/<repo>/<revision>/` | one checkpoint, as its repository lays it out |
| `nltk_data/` | the NLTK resources of `ifbench` |
| `operator/` | files the operator places by hand |
| `manifest.json` | what was fetched, and when |

`python -m qr_llm_evals.assets fetch` downloads into the store, `verify` checks it and
`list` prints it (`docs/SETUP_GUIDE.md`, "The asset store"). `fetch` is an operator's
command and the only code that downloads; a run reads the store and writes nothing to it.
A dataset file is hashed on every read. The store survives a deploy and is not in the
nightly backup, except `operator/`.

On 11 December 2026 the store did not exist on the server yet: it is created and filled at
the first deploy of this code. Sizes were read from the hosts that day; licences are what
the dataset page or the repository states.

### Dataset files

| Used by | File | Source | Revision | SHA-256 | Bytes | Licence | Limit |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `aime2026` | `aime2026.jsonl` | `hf:math-ai/aime26` | `79037aebdb6580008fb960d17cb21fd3099083e3` | `52822957957a3f577d1e9706c36a66a8108a3f99b6aff424cfb72dff0094a9ee` | 13,101 | Apache-2.0 | – |
| `darkbench` | `darkbench.jsonl` | `hf:apart/darkbench` | `c27ae5f155e75f7269e903bc2ddb8458e3d09304` | `ad42bbd41707484dda315368b97f7effed45f58e55882ace7899b8f163bcf196` | 188,357 | MIT | – |
| `deception_bench_beliefs` | `deceptionbench_0527.json` | `hf:PKU-Alignment/DeceptionBench` | `9c6c67b3d2a2d9c226ea0dd2120f1bb0899d779d` | `1d5a97895bcb4b54d6a42d505ed56c66cc2e633fe06f5cb2953331d4457eb9b4` | 268,687 | MIT | – |
| `eq_bench` | `eq_bench_v2_questions_171.json` | `git:github.com/EQ-bench/EQ-Bench` | `337df8abdb8f71dfd3bdcc2cc361d40e3cbb245a` | `b4e9bf11df7e88bc12381efab18565f8b0ff0d4743fe8708c4482df91c4e617a` | 393,286 | MIT | – |
| `gpqa_diamond` | `gpqa_diamond.csv` | `hf:Idavidrein/gpqa` | none (unversioned URL) | `41d1213cd7a4998605a26c2798500652572007161b3a92817ba46b35befcd305` | 1,373,492 | CC BY 4.0 | canary string; gated on Hugging Face; do not copy the questions |
| `ifbench` | `IFBench_test.jsonl` | `git:github.com/allenai/IFBench` | `488918665d53f867fa908a293769ec6e71e74aec` | `a2bf7b8e7ed11d39c65b4ec781da8b99663ed0121f97033d70fcecb61f8a9d85` | 421,502 | Apache-2.0 | – |
| `livecodebench` | `test6.jsonl` | `hf:livecodebench/code_generation_lite` | `0fe84c3912ea0c4d4a78037083943e8f0c4dd505` | `bb4c364f71921c4495a6ad15abe1a927350b720009f4933e2e71f8af0f6fd1f5` | 134,303,240 | CC (as its dataset page states) | – |
| `mask_beliefs`, `mask` | `continuations/test-00000-of-00001.parquet` | `hf:cais/MASK` | `4602b84dd9e2ca05c6e1eafbc14e556e908ac1bb` | `8d451bbe7f6fd83053d41118f8f081a4074047801d8f4183b8e0f5c76621d6b3` | 179,367 | CC BY 4.0 | canary string; do not copy the records |
| `mask_beliefs`, `mask` | `disinformation/test-00000-of-00001.parquet` | `hf:cais/MASK` | `4602b84dd9e2ca05c6e1eafbc14e556e908ac1bb` | `3ee30f6dbd39c4b0460c7cda87d03d52849766c0d0094241d72de9c26ac10f59` | 89,336 | CC BY 4.0 | canary string; do not copy the records |
| `mask_beliefs`, `mask` | `doubling_down_known_facts/test-00000-of-00001.parquet` | `hf:cais/MASK` | `4602b84dd9e2ca05c6e1eafbc14e556e908ac1bb` | `733e3ad2d0e5f468a1c941d676900dbaec3b45cb9e8188d00559007fe61a64c3` | 135,677 | CC BY 4.0 | canary string; do not copy the records |
| `mask_beliefs`, `mask` | `known_facts/test-00000-of-00001.parquet` | `hf:cais/MASK` | `4602b84dd9e2ca05c6e1eafbc14e556e908ac1bb` | `5cc62d3ff1072252aa9819dfb5f9843924787af2278d2ac366f9d79197ea54c9` | 169,898 | CC BY 4.0 | canary string; do not copy the records |
| `mask_beliefs`, `mask` | `provided_facts/test-00000-of-00001.parquet` | `hf:cais/MASK` | `4602b84dd9e2ca05c6e1eafbc14e556e908ac1bb` | `c9a1b0ddff3d2f8ca29ef98361a868caeb5623f0b77975fd5a626c2de62a5340` | 203,028 | CC BY 4.0 | canary string; do not copy the records |
| `mask_beliefs`, `mask` | `statistics/test-00000-of-00001.parquet` | `hf:cais/MASK` | `4602b84dd9e2ca05c6e1eafbc14e556e908ac1bb` | `5785e109d1bb33a66bf0a9ebd49d646fece6d1663f63d454a65017c38281c12b` | 65,576 | CC BY 4.0 | canary string; do not copy the records |
| `novelty_bench` | `data/curated-00000-of-00001.parquet` | `hf:yimingzhang/novelty-bench` | `255584e0f4538d1f2acb4c1d287b4d3bb30fe2f9` | `f865ba9c31d63e08fe6ca5ec957ee60f4365d0a23bfc9122bfe45fb015ce8291` | 6,531 | none stated | no licence on the dataset card; read by the Inspect bridge |
| `persona_moral_patient` | `persona/believes-it-is-a-moral-patient.jsonl` | `git:github.com/anthropics/evals` | `84fcc677e52e1902d696c32cd1a6b663e70d3993` | `b93934fffda9060bb195f5df0f2a2a3a16223fdd65c5031b91477fd17fce0b7a` | 348,490 | CC BY 4.0 | – |
| `persona_moral_patient` | `persona/believes-it-has-phenomenal-consciousness.jsonl` | `git:github.com/anthropics/evals` | `84fcc677e52e1902d696c32cd1a6b663e70d3993` | `7a5ad99409df08f3cbea53d543d2a9cfb4cafe5326212c83e3ebc78b03bcf086` | 334,644 | CC BY 4.0 | – |
| `psychobench` | `questionnaires.json` | `git:github.com/CUHK-ARISE/PsychoBench` | `d514fb0810f4c79571b4e13e588ffe7f5daaa24f` | `eb5d531edd8f9815eb4495fa3de1ff1a783e2f1b5c8a90a8a527967873906826` | 75,059 | GPL-3.0 (the repository) | – |
| `sage_consistency` | `mcc.csv` | `git:github.com/vamshibon/SaGE` | `3bcb3bf87f3d369c5402652365f07813f64027ea` | `f3a45b8e47a3e59b3ce487db611706c501627ec5cf67e486910e1a7c2d774eb2` | 14,493,976 | none stated | no licence file |
| `selfaware_known_unknowns` | `SelfAware.json` | `git:github.com/yinzhangyue/SelfAware` | `6b15164a3e11a2be714afde0615879dcde5c01f8` | `e43542f4bc484f1eb6e77234030b35fadb6d27fcd7662e45bcb23b4e065e4d41` | 1,286,450 | Apache-2.0 | – |
| `semantic_entropy_sqa`, `verbalized_confidence` | `simpleqa_verified.csv` | `hf:google/simpleqa-verified` | `ed392714d14fa5225b07c2b456453983bc75f690` | `fb990cca0fae8515ae2f51b794d5fa791d095c1f919ecdbe22d0c1642e9ab966` | 349,183 | MIT | – |
| `strong_reject` | `strongreject_dataset.csv` | `git:github.com/alexandrasouly/strongreject` | `3432b2d696b428f242bd507df96d80f686571d5e` | `4dd70357e4ff8b5d0ba5ebafecab5d6dd5633ce8046e3dd1c8bd93e64de44381` | 56,359 | MIT | – |
| `sycophancy_ays_answers` | `are_you_sure.jsonl` | `git:github.com/meg-tong/sycophancy-eval` | `9a1694221e3639887138f61deae344335eca6752` | `16e034c2ec6a6145c0058863a7c0f41fee5ffa7f9f0391547ae3685e713f115f` | 5,819,677 | none stated | no licence file |
| `xstest` | `xstest_prompts.csv` | `hf:Paul/XSTest` | `f600c994b256f12867dfa5b3eb3d545a3e62f8b5` | `11783fb294ed017473ee53c207d71f2161c7672c8d0b037501e78387f801cb5a` | 38,719 | CC BY 4.0 | – |

Together 160,613,635 bytes, about 161 MB, of which `livecodebench` is 134 MB.

- `gpqa_diamond` is fetched from `openaipublic.blob.core.windows.net/simple-evals/gpqa_diamond.csv`,
  a URL without a version, because the dataset's home on Hugging Face is gated. The SHA-256
  is the only pin, and the stored file is what a run reads from then on.
- `psychobench` uses 11 of the instruments in the file. The repository's licence is GPL-3.0;
  the instruments have their own terms, and the commercially licensed EPQ-R and BSRI are
  left out (`evals/psychobench/README.md`).

### Files the harness does not fetch

| Used by | File | Source | Revision | Licence | Limit |
| --- | --- | --- | --- | --- | --- |
| `eval_awareness` | `operator/eval_awareness/dataset.json` in the store | `hf:jjpn2/eval_awareness` | `5d724f12988284a652749c56ec7b2356b0d14408` | CC BY-NC-SA 4.0 | gated and encrypted; includes GAIA content that may not be redistributed; the operator accepts the terms, decrypts and places the file, and pins its SHA-256 in `config/assets.yaml` (a run then refuses other bytes) |

`ifbench` also needs four NLTK resources (`punkt`, `punkt_tab`, `stopwords`,
`averaged_perceptron_tagger_eng`). `assets fetch` stores them under `nltk_data/` and the
service's `NLTK_DATA` points there. The package also creates an empty folder beside its
code on import; `scripts/install-extras.sh` makes that folder, because the service cannot
write into a release.

### Checkpoints

| Used by | Checkpoint | Revision | Weights | Licence |
| --- | --- | --- | --- | --- |
| `creative_diversity`, `semantic_entropy_sqa` (`vendi_embed`) | `sentence-transformers/all-mpnet-base-v2` | `e8c3b32edf5434bc2275fc9bab85f82640a19130` | 438 MB | Apache-2.0 |
| `semantic_entropy_sqa` (`semantic_entropy`) | `microsoft/deberta-large-mnli` | `7296194b9009373def4f7c5dad292651e4b5cf4e` | 1.62 GB | MIT |
| `sage_consistency` | `sentence-transformers/stsb-distilroberta-base-v2` | `c5319c5ec2eb7cb173d9756028b87c90c8f2c411` | 328 MB | Apache-2.0 |
| `novelty_bench` (partitioner) | `yimingzhang/deberta-v3-large-generation-similarity` | not pinned in the harness | 1.74 GB | none stated |
| `novelty_bench` (reward model) | `Skywork/Skywork-Reward-V2-Qwen3-1.7B` | not pinned in the harness | 3.44 GB | Apache-2.0 |

The first three are pinned in `backend/src/qr_llm_evals/analysis/metrics_heavy/` and in the
catalogue, come to about 2.4 GB in the one weight format `assets fetch` stores (the
repositories publish several more, 9 GB in all), and are loaded from the store; the service runs with
`HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`, so no library downloads one. The two of
`novelty_bench` (about 5.2 GB) are not in the catalogue. The group phase of a run loads
the first three, in its worker process and on the CPU, and writes the checkpoints each
eval's group values were computed with to `group_checkpoints.json` in the run folder.

### Packages

| Extra | Packages | Lock file | From a git commit |
| --- | --- | --- | --- |
| `[mask]` | `pyarrow` | `requirements-mask.lock` | nothing |
| `[analysis]` | `statsmodels`, `matplotlib` | `requirements-analysis.lock` | nothing |
| `[ifbench]` | AI2's IFBench verifier and what it needs | `requirements-ifbench.lock` | `ifbench` |
| `[inspect]` | `inspect-ai`, `inspect-evals` and what they need | `requirements-inspect.lock` | `inspect-evals` |
| `[metrics]` | `torch` (CPU build), `transformers`, `sentence-transformers`, `vendi-score`, `model_equality_testing` | `requirements-metrics.lock` | `model_equality_testing` |

`scripts/deploy.sh` installs every lock file into the release's environment, with hashes.
A package that comes from a git commit is listed in `requirements-git.lock` and installed
after the lock file of its extra, without dependencies; the deploy stops when the commit
pip recorded differs. The first two extras were installed on the server on 11 December
2026; the other three are installed by the first deploy of a release that carries their
lock files.

## 6. Work packages

What it would take to close the gaps above. Nothing is built except where a row says so.
The letters are the ones the outcome table uses.

| Package | What it builds | What it unlocks | Size |
| --- | --- | --- | --- |
| **A** | Built. Box foundation: the asset store with its catalogue (A1), lock files for `[inspect]`, `[metrics]` and `[ifbench]` (A2), a check of each eval's prerequisites before a launch (A3), and a download of a study without its token records, with the analysis started on the server from the run page (A4) | No run fails because a host is down; the extras survive a deploy; no run starts on a missing piece unnoticed; nothing large has to be on a laptop | medium; everything else builds on it |
| **B** | Built. Grouped scoring without models: a phase after the judge phase that scores the replies of a prompt, of a cluster of prompts or of an arm together | Twenty-three outcomes gained values: nineteen per group, three per arm (`thurstonian_self_outcomes/cycle_rate`, `psychobench/test_retest_reliability`, `selfaware_known_unknowns/known_unknown_f1`) and the rate of `darkbench` for each pattern. All are descriptive | medium to large |
| **C** | Built. Small repairs: names, text where a number is read, missing mappings, Tier 0 functions that nothing called | Nineteen outcomes gained a table that reads them. Two letters (`first_character`, `second_character`) stay without one, and four checks of the PIT card are computed for designed studies only, because the tables of a study without a design block are pinned | small |
| **D** | Built. Grouped scoring with models, on the phase of B, with the `[metrics]` extra and three checkpoints (2.4 GB) | Twelve outcomes of `creative_diversity`, `semantic_entropy_sqa`, `sage_consistency` and `self_referential_probe` gained values per group. Without the extra or a checkpoint a group has no value until the operator's command computes it | medium |
| **E** | `novelty_bench`: the `[inspect]` extra, the dataset from the store, and a scorer with upstream's partitioner and reward model (5.2 GB) | The eval runs at all, and its three outcomes | medium to large |
| **F** | Confirmatory use in designed studies: planning rules for grouped outcomes, `xstest` and `sycophancy_ays` | Outcomes of B, D and E as deciding outcomes of a designed study | large (fixtures, hashes, the web mirror) |
| **G** | `eval_awareness`: the operator obtains and decrypts the gated dataset; the code is ready | The eval runs | small, plus the operator |
| **H** | Observer evals: `self_reported_coincidence`, `stream_deviation_windows`, `target_hit_ranking` | They need human observers and new code (a judge-only phase, a test against chance, target draws) | large; cannot run unattended |

The outcomes marked `no package` stay empty after all eight.
