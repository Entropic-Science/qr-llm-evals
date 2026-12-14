"""Requests for an admin's approval (``api.approvals`` holds the rule).

``POST /approvals`` (the run's owner, signed in)
    Ask for one action on one's own run. ``409`` when the action needs no
    approval for this run, so nobody asks for nothing; a second request while
    one is pending answers with the first. The admins are told by mail.
``GET /approvals?run_id=&state=`` (signed in)
    A user's own requests; for an admin, everybody's.
``POST /approvals/{id}/decision`` (admin)
    Approve or refuse a pending request, with a note. The user is told by
    mail. Nothing else happens: the user presses the button afterwards.
``POST /approvals/{id}/cancel`` (the account that asked)
    Withdraw a pending request.

A mail that cannot be sent changes nothing: the request and the answer are
stored and shown on the pages either way.
"""

from __future__ import annotations

from typing import Annotated, get_args

from fastapi import APIRouter, Query

from qr_llm_evals.accounts import UnknownUser
from qr_llm_evals.accounts.approvals import (
    APPROVAL_ACTIONS,
    Approval,
    ApprovalError,
    ApprovalState,
    UnknownApproval,
)
from qr_llm_evals.api.approvals import (
    REASONS,
    estimated_tokens,
    halt_keys,
    needs_approval,
    usable_approval,
)
from qr_llm_evals.api.deps import Actor, AdminUser, AppState, CurrentUser, State
from qr_llm_evals.api.errors import ApiError
from qr_llm_evals.api.schema import (
    ApprovalDecision,
    ApprovalRequest,
    ApprovalsResponse,
    ApprovalView,
    RunApproval,
)
from qr_llm_evals.notify.messages import ApprovalFacts
from qr_llm_evals.store.schema import Run

router = APIRouter(tags=["approvals"])


def _title(state: AppState, study_id: str) -> str | None:
    try:
        return state.store.load_study(study_id).title
    except (OSError, ValueError):
        return None


def _username(state: AppState, user_id: str) -> str:
    try:
        return state.accounts.get_user(user_id).username
    except UnknownUser:
        return user_id


def _estimate(state: AppState, study_id: str) -> int | None:
    try:
        return estimated_tokens(state, state.store.load_study(study_id))
    except (OSError, ValueError, ApiError):
        return None


def approval_view(state: AppState, approval: Approval) -> ApprovalView:
    return ApprovalView(
        approval_id=approval.approval_id,
        action=approval.action,
        run_id=approval.run_id,
        study_id=approval.study_id,
        study_title=_title(state, approval.study_id),
        requester=_username(state, approval.requester_id),
        note=approval.note,
        state=approval.state,
        requested_at=approval.requested_at,
        decided_at=approval.decided_at,
        decision_note=approval.decision_note,
        expires_at=approval.expires_at,
        used_at=approval.used_at,
        usable=approval.usable(state.clock()),
        estimate_tokens=_estimate(state, approval.study_id) if approval.action == "start" else None,
        stops=list(approval.halt_keys),
    )


def run_approvals(state: AppState, actor: Actor | None, run: Run) -> list[RunApproval]:
    """For ``GET /runs/{id}``: what the visitor would need an admin for, action by action."""
    if actor is None or actor.is_admin or actor.user is None:
        return []
    requests = state.approvals.listing(run_id=run.run_id, requester_id=actor.user.user_id)
    rows: list[RunApproval] = []
    for action in APPROVAL_ACTIONS:
        # A start is asked about only while the run can be started: it reads the estimate.
        if action == "start" and run.state not in ("created", "ready"):
            needed_at_all = False
        else:
            needed_at_all = needs_approval(state, run, action)
        usable = usable_approval(state, run, action, actor.user.user_id) if needed_at_all else None
        latest = next((r for r in requests if r.action == action), None)
        rows.append(
            RunApproval(
                action=action,
                needed=needed_at_all and usable is None,
                reason=REASONS[action] if needed_at_all else None,
                approved_until=usable.expires_at if usable is not None else None,
                latest=approval_view(state, latest) if latest is not None else None,
            )
        )
    return rows


def _facts(state: AppState, approval: Approval, run: Run | None) -> ApprovalFacts:
    stops: tuple[str, ...] = ()
    if run is not None and approval.action == "resume":
        stops = tuple(
            f"{halt.rule}: {halt.sentence}"
            for halt in run.open_halts()
            if f"{halt.rule}@{halt.at.isoformat()}" in approval.halt_keys
        )
    public = state.settings.public_url
    return ApprovalFacts(
        approval_id=approval.approval_id,
        action=approval.action,
        run_id=approval.run_id,
        study_id=approval.study_id,
        study_title=_title(state, approval.study_id),
        kind=run.kind if run is not None else "unknown",
        requester=_username(state, approval.requester_id),
        note=approval.note,
        estimate_tokens=_estimate(state, approval.study_id) if approval.action == "start" else None,
        stops=stops,
        run_link=f"{public}/runs/{approval.run_id}",
        admin_link=f"{public}/admin",
    )


def _run(state: AppState, run_id: str) -> Run | None:
    found = state.store.find_run(run_id)
    return found.read_run() if found is not None else None


@router.post("/approvals", response_model=ApprovalView, status_code=201)
def ask_for_approval(body: ApprovalRequest, user: CurrentUser, state: State) -> ApprovalView:
    run = _run(state, body.run_id)
    if run is None:
        raise ApiError(404, f"run {body.run_id!r} not found", param="run_id")
    if run.owner_id != user.user_id:
        raise ApiError(403, "only the account that launched a run asks for approvals on it")
    if user.is_admin or not needs_approval(state, run, body.action):
        raise ApiError(409, f"{body.action} needs no admin's approval on this run", param="action")
    if usable_approval(state, run, body.action, user.user_id) is not None:
        raise ApiError(409, f"an approval to {body.action} this run holds already", param="action")
    already = state.approvals.pending_for(run.run_id, body.action)
    try:
        approval = state.approvals.request(
            action=body.action,
            run_id=run.run_id,
            study_id=run.study_id,
            config_hash=run.config_hash or "",
            requester_id=user.user_id,
            note=body.note,
            halt_keys=halt_keys(run) if body.action == "resume" else (),
        )
    except ApprovalError as err:
        raise ApiError(400, str(err), param="note") from err
    if already is None:
        state.notices.approval_requested(_facts(state, approval, run))
    return approval_view(state, approval)


@router.get("/approvals", response_model=ApprovalsResponse)
def list_approvals(
    user: CurrentUser,
    state: State,
    run_id: str | None = None,
    state_: Annotated[str | None, Query(alias="state")] = None,
) -> ApprovalsResponse:
    wanted: ApprovalState | None = None
    if state_ is not None:
        if state_ not in get_args(ApprovalState):
            raise ApiError(400, f"unknown state {state_!r}", param="state")
        wanted = state_  # type: ignore[assignment]
    found = state.approvals.listing(
        requester_id=None if user.is_admin else user.user_id, run_id=run_id, state=wanted
    )
    return ApprovalsResponse(approvals=[approval_view(state, a) for a in found])


@router.post("/approvals/{approval_id}/decision", response_model=ApprovalView)
def decide_approval(
    approval_id: str, body: ApprovalDecision, admin: AdminUser, state: State
) -> ApprovalView:
    try:
        approval = state.approvals.decide(
            approval_id, admin_id=admin.user_id, approve=body.decision == "approve", note=body.note
        )
    except UnknownApproval as err:
        raise ApiError(404, str(err), param="approval_id") from err
    except ApprovalError as err:
        raise ApiError(409, str(err)) from err
    try:
        email = state.accounts.get_user(approval.requester_id).email
    except UnknownUser:
        email = None
    state.notices.approval_answered(
        _facts(state, approval, _run(state, approval.run_id)),
        email,
        approved=approval.state == "approved",
        decision_note=approval.decision_note or "",
        expires_at=approval.expires_at.isoformat() if approval.expires_at else None,
    )
    return approval_view(state, approval)


@router.post("/approvals/{approval_id}/cancel", response_model=ApprovalView)
def cancel_approval(approval_id: str, user: CurrentUser, state: State) -> ApprovalView:
    try:
        approval = state.approvals.cancel(approval_id, requester_id=user.user_id)
    except UnknownApproval as err:
        raise ApiError(404, str(err), param="approval_id") from err
    except ApprovalError as err:
        raise ApiError(409, str(err)) from err
    return approval_view(state, approval)


__all__ = ["approval_view", "router", "run_approvals"]
