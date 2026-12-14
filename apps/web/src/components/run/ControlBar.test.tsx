import { render, screen } from "@testing-library/react";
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
    ["paused", ["Resume", "Abort"]],
    ["needs_keys", []],
    ["complete", []],
    ["aborted", []],
  ])("gives a visitor who may act exactly the controls of a %s run", (state, expected) => {
    render(<ControlBar canControl state={state} onAction={() => undefined} />);
    expect(buttons()).toEqual(expected);
  });
});
