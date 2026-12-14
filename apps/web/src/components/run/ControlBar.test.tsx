import type { ApprovalView, RunApproval } from "@qr-evals/contracts";
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { api } from "../../lib/api";
import { APPROVAL_TEXT } from "../../lib/approvals";
import { ControlBar } from "./ControlBar";

/** The names of the buttons the bar draws, in their order. */
const buttons = () => screen.queryAllByRole("button").map((button) => button.textContent);

describe("ControlBar", () => {
  it("is entirely hidden from a visitor the server says may not act on the run", () => {
    const { container } = render(<ControlBar canControl={false} state="running" onAction={() => undefined} />);
    expect(container).toBeEmptyDOMElement();
    expect(screen.queryByRole("button")).not.toBeInTheDocument();
  });

  it("gives a visitor who may act Pause and Abort on a running run, and nothing else", () => {
    render(<ControlBar canControl state="running" onAction={() => undefined} />);
    expect(buttons()).toEqual(["Pause", "Abort"]);
  });

  // Only a host's press moves a run into running (invariant 6): Start before the run, Resume after a pause.
  it.each([
    ["created", ["Start", "Abort"]],
    ["ready", ["Start", "Abort"]],
    ["pausing", ["Abort"]],
    ["paused", ["Resume", "Abort"]],
    ["needs_keys", []],
    ["complete", []],
    ["aborted", []],
  ])("gives a visitor who may act exactly the controls of a %s run", (state, expected) => {
    render(<ControlBar canControl state={state} onAction={() => undefined} />);
    expect(buttons()).toEqual(expected);
  });
});

describe("ControlBar: an action that needs an admin's approval", () => {
  const request = (state: ApprovalView["state"], extra: Partial<ApprovalView> = {}): ApprovalView => ({
    approval_id: "apr_1", action: "start", run_id: "run_1", study_id: "s_1", study_title: "Study", requester: "taran",
    note: "the smoke passed", state, requested_at: "2026-12-14T09:00:00Z", usable: state === "approved", stops: [], ...extra,
  });
  const row = (over: Partial<RunApproval>): RunApproval => ({ action: "start", needed: true, reason: "this study is estimated at more than 5,000,000 generated tokens on the shared engine, so its start needs an admin's approval", ...over });
  const draw = (approval: RunApproval) => render(<ControlBar canControl state="created" onAction={() => undefined} approvals={[approval]} runId="run_1" bearer="qrs_owner" />);
  afterEach(() => { cleanup(); vi.restoreAllMocks(); });

  it("offers to ask instead of Start, and sends the reason the user types", async () => {
    const ask = vi.spyOn(api, "requestApproval").mockResolvedValue(request("pending"));
    draw(row({}));
    expect(buttons()).toEqual([APPROVAL_TEXT.ask.start, "Abort"]);
    fireEvent.click(screen.getByRole("button", { name: APPROVAL_TEXT.ask.start }));
    fireEvent.change(screen.getByLabelText(APPROVAL_TEXT.reasonLabel), { target: { value: "  the smoke passed " } });
    fireEvent.click(screen.getByRole("button", { name: APPROVAL_TEXT.send }));
    await waitFor(() => expect(ask).toHaveBeenCalledWith({ run_id: "run_1", action: "start", note: "the smoke passed" }, "qrs_owner"));
  });

  it("while a request is pending, says since when and lets the user cancel it", () => {
    draw(row({ latest: request("pending") }));
    expect(screen.getByText(`Waiting for an admin since ${new Date("2026-12-14T09:00:00Z").toLocaleString()}.`)).toBeInTheDocument();
    expect(buttons()).toEqual([APPROVAL_TEXT.cancel, "Abort"]);
  });

  it("once approved, gives the ordinary Start and says until when", () => {
    draw(row({ needed: false, approved_until: "2026-12-17T09:00:00Z", latest: request("approved") }));
    expect(buttons()).toEqual(["Start", "Abort"]);
    expect(screen.getByText(`Approved by an admin until ${new Date("2026-12-17T09:00:00Z").toLocaleString()}.`)).toBeInTheDocument();
  });

  it("after a refusal, shows the admin's note and the way to ask again", () => {
    draw(row({ latest: request("refused", { decision_note: "run the pilot first" }) }));
    expect(screen.getByText(`${APPROVAL_TEXT.adminNote} run the pilot first`)).toBeInTheDocument();
    expect(buttons()).toEqual([`${APPROVAL_TEXT.askAgain}: ${APPROVAL_TEXT.ask.start.toLowerCase()}`, "Abort"]);
  });
});
