"""Which actions on a run need an admin's approval, and the one function that asks.

The rule (``DECISIONS-CONSOLIDATED.md``, "Admin approval"):

========== ==================================================================
start      when the study's estimate is above :data:`PILOT_FREE_TOKENS`
           generated tokens on the shared engine, whatever the run's kind
resume     when a stop rule or the watchdog paused the run: the run has an
           open halt (``Run.open_halts()``). A resume after the user's own
           pause, a restart or a key needs nothing
abort      always
withdraw   always
pause      never: stopping is always allowed
========== ==================================================================

An admin's own action needs none (``Actor.is_admin``: an admin's session, the
host token of a run an admin launched, an operator's bare-key run). What is
gated is the *start* of a run, not ``POST /runs``: the user freezes the study,
publishes its pre-registration, asks, and starts. An approval never acts: the
user's own press does, and a start or a resume still makes its readiness
check (invariants 6 and 11). The backend enforces the rule; the pages only
show it.
"""

from __future__ import annotations

from qr_llm_evals.accounts.approvals import Approval, ApprovalAction
from qr_llm_evals.api.deps import Actor, AppState
from qr_llm_evals.api.errors import ApiError
from qr_llm_evals.api.routes.estimates import estimate_study
from qr_llm_evals.models.schema import StudyConfig
from qr_llm_evals.store.schema import Run

#: A start of a study estimated at more generated tokens on the shared engine than this
#: needs an admin's approval. The smoke (3.43 M) and a pilot below it start freely.
PILOT_FREE_TOKENS = 5_000_000

#: Why each action needs an approval, in the words the pages and the refusal use.
REASONS: dict[ApprovalAction, str] = {
    "start": (
        f"this study is estimated at more than {PILOT_FREE_TOKENS:,} generated tokens on "
        "the shared engine, so its start needs an admin's approval"
    ),
    "resume": (
        "a check or the watchdog stopped this run, so resuming it needs an admin's "
        "approval each time"
    ),
    "abort": (
        "aborting a run that has generated ends it for good, so it needs an admin's approval"
    ),
    "withdraw": "withdrawing a run from its study needs an admin's approval",
}


def estimated_tokens(state: AppState, config: StudyConfig) -> int:
    """The study's estimated generated tokens on the shared engine (the qr-server arms)."""
    providers = {model.id: model.provider for model in config.models}
    by_arm = estimate_study(state, config).by_arm
    return sum(
        by_arm[arm.id].tokens_per_arm
        for arm in config.arms
        if providers.get(arm.model) == "qr_server"
    )


def halt_keys(run: Run) -> list[str]:
    """The open stops of a run, each named by its rule and the moment it fired."""
    return sorted(f"{halt.rule}@{halt.at.isoformat()}" for halt in run.open_halts())


def needs_approval(state: AppState, run: Run, action: str) -> bool:
    """Whether ``action`` on ``run`` needs an approval for a user who is not an admin."""
    if action == "start":
        study = state.store.load_study(run.study_id)
        return estimated_tokens(state, study) > PILOT_FREE_TOKENS
    if action == "resume":
        return bool(run.open_halts())
    if action == "abort":
        # A run that was never started generated nothing: aborting it loses no
        # paid-for reply and frees the launch it holds (AUDIT-2 A2-016, D2).
        return run.state != "created"
    return action == "withdraw"


def usable_approval(
    state: AppState, run: Run, action: ApprovalAction, requester_id: str
) -> Approval | None:
    return state.approvals.usable(
        action,
        run_id=run.run_id,
        requester_id=requester_id,
        config_hash=run.config_hash or "",
        halt_keys=halt_keys(run) if action == "resume" else (),
    )


def require_approval(state: AppState, actor: Actor, run: Run, action: str) -> Approval | None:
    """Refuse (403 ``approval_required``) an action that needs an approval nobody gave.

    Returns the approval that allows the action, which the caller marks used
    once the action took place (a start approval is never used up), or
    ``None`` when the action needs none.
    """
    if actor.is_admin or action not in REASONS or not needs_approval(state, run, action):
        return None
    gated: ApprovalAction = action
    if actor.user is not None:
        found = usable_approval(state, run, gated, actor.user.user_id)
        if found is not None:
            return found
    pending = state.approvals.pending_for(run.run_id, gated)
    waiting = (
        f"; request {pending.approval_id} is waiting for an admin"
        if pending is not None
        else "; ask an admin for it on the run page (POST /approvals)"
    )
    raise ApiError(403, REASONS[gated] + waiting, type_="approval_required", param=action)


def spend(state: AppState, approval: Approval | None) -> None:
    """Mark an approval used by the action it allowed; a start approval stays usable."""
    if approval is not None and approval.action != "start":
        state.approvals.use(approval.approval_id)


__all__ = [
    "PILOT_FREE_TOKENS",
    "REASONS",
    "estimated_tokens",
    "halt_keys",
    "needs_approval",
    "require_approval",
    "spend",
    "usable_approval",
]
