# Documentation

Two ways in. Pick the one that describes you.

## I am a researcher

You use the web app at [evals.entropic.science](https://evals.entropic.science) and nothing else: no
shell, no script, no server.

1. **A study, start to finish.** The thesis study's README,
   [studies/thesis_prompt_or_physics/README.md](../studies/thesis_prompt_or_physics/README.md), walks
   through the web app: load or build a study file, check readiness, read the pre-registration, enter your
   judge key, launch, watch, analyse, read the decision report and download the bundle.
2. **What a study file can say.** The setup in the web app writes and loads it; every field and its
   meaning is shown beside it in the setup, and the rules behind a designed study are in
   [DESIGN.md](DESIGN.md) ("Designed studies"). The evals you can pick and what each
   measures: [evals.md](evals.md); what each one needs before it can run:
   [EVAL_REQUIREMENTS.md](EVAL_REQUIREMENTS.md).
3. **The pre-registration and the statistics.** [ANALYSIS_PLAN.md](ANALYSIS_PLAN.md): what a launch
   freezes, the tests that decide a hypothesis, what is only an estimate, and the limits of a study
   ("Limits of designed studies").
4. **Checks, flags and stops.** [ANALYSIS_PLAN.md](ANALYSIS_PLAN.md), "Result checks" (what a flag means
   and that it excludes nothing) and "Stop rules"; what to do when a check stops your run:
   [SETUP_GUIDE.md](SETUP_GUIDE.md), "When a check stops a run".
5. **Asking an admin.** A start of a large study, a resume after a stop, an abort and a withdrawal wait
   for an admin's approval. You ask on the run page; what needs approval and why:
   [SETUP_GUIDE.md](SETUP_GUIDE.md), "What needs an admin's approval".
6. **Running the smoke.** [HANDOVER.md](../studies/thesis_prompt_or_physics/HANDOVER.md): every
   click of the thesis smoke in the web app, what each page should show, and what to send back.
7. **Supervised sessions and privacy.** [supervised-mode.md](supervised-mode.md),
   [PRIVACY.md](PRIVACY.md).

## I am a developer or an operator

1. **The rules.** [../AGENTS.md](../AGENTS.md) (layering, invariants, tests) and
   [../CLAUDE.md](../CLAUDE.md) (branches, the gate, pins, the box).
2. **How it works.** [PLATFORM_MAP.md](PLATFORM_MAP.md): the whole stack, a run's life, one token's
   draw, what a run stores, every module and setting, with diagrams. The binding design:
   [DESIGN.md](DESIGN.md).
3. **Running the box.** [SETUP_GUIDE.md](SETUP_GUIDE.md) (install, deploy and release, the pilot
   instance, mail, backups, rollback) and [../infra/ENV_REFERENCE.md](../infra/ENV_REFERENCE.md) (every
   setting).
4. **The API.** [API.md](API.md).
5. **Adding an eval.** [add-an-eval.md](add-an-eval.md), then [EVAL_REQUIREMENTS.md](EVAL_REQUIREMENTS.md);
   evals through Inspect: [inspect-bridge.md](inspect-bridge.md).
6. **Statistics and reproducibility.** [ANALYSIS_PLAN.md](ANALYSIS_PLAN.md),
   [determinism.md](determinism.md).
7. **What was learnt the hard way.** [../learnings.md](../learnings.md).
8. **Status and plans.** [ACCEPTANCE.md](ACCEPTANCE.md) (the acceptance ledger),
   [IMPROVEMENTS.md](IMPROVEMENTS.md) (the one list of work still to be done), [../CHANGELOG.md](../CHANGELOG.md).

Generated, never edited by hand: [evals.md](evals.md) and the pre-registration template's output. The
template itself is [prereg-template.md.j2](prereg-template.md.j2).
