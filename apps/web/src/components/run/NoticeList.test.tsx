import type { RunView } from "@qr-evals/contracts";
import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";
import { NoticeList, noticeText } from "./NoticeList";

afterEach(cleanup);

type Notice = NonNullable<RunView["notices"]>[number];
const at = "2026-12-12T09:00:00Z";
const notice = (over: Partial<Notice>): Notice => ({ kind: "halt", state: "sent", recipients: 2, attempts: 1, queued_at: at, sent_at: at, error: null, ...over });

describe("NoticeList", () => {
  it("shows nothing when the server sent no notice, which is also what a server without mail returns", () => {
    const { container } = render(<NoticeList notices={[]} />);
    expect(container).toBeEmptyDOMElement();
    expect(render(<NoticeList notices={undefined} />).container).toBeEmptyDOMElement();
  });

  it("lists each notice with what it is about and how many addresses it went to, and names none", () => {
    render(<NoticeList notices={[notice({}), notice({ kind: "complete", recipients: 1 })]} />);
    const section = screen.getByRole("region", { name: "Notices sent about this run" });
    expect(section).toHaveTextContent("A check stopped the run");
    expect(section).toHaveTextContent("sent to 2 addresses");
    expect(section).toHaveTextContent("The run is complete");
    expect(section).toHaveTextContent("sent to 1 address ");
    expect(section.textContent).not.toContain("@");
  });

  it("says when a notice was not sent, why, and that the run's record does not depend on it", () => {
    render(<NoticeList notices={[notice({ state: "queued", attempts: 2, sent_at: null, error: "connect: ConnectionRefusedError" }), notice({ kind: "orphaned", state: "failed", attempts: 6, sent_at: null, error: "login: SMTPAuthenticationError 535" })]} />);
    const section = screen.getByRole("region", { name: "A notice about this run was not sent" });
    expect(section).toHaveTextContent("not sent yet: 2 attempts failed (connect: ConnectionRefusedError); the server tries again");
    expect(section).toHaveTextContent("not sent: given up after 6 attempts (login: SMTPAuthenticationError 535)");
    expect(section).toHaveTextContent("A stop is stored and the run pauses whether or not a mail goes out.");
  });

  it("has a sentence for a notice that is waiting for its first attempt", () => {
    expect(noticeText(notice({ state: "queued", attempts: 0, sent_at: null }))).toBe("waiting to be sent to 2 addresses");
  });
});
