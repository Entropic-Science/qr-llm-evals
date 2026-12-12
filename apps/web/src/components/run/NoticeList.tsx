import type { RunView } from "@qr-evals/contracts";

type Notice = NonNullable<RunView["notices"]>[number];

/** What each notice is about, in the words of the mail's subject. */
const ABOUT: Record<Notice["kind"], string> = {
  halt: "A check stopped the run",
  complete: "The run is complete",
  needs_keys: "The run needs a key",
  failed: "The run ended on an error",
  quota: "The run was paused: token quota used up",
  orphaned: "The run was interrupted by a restart",
};

function people(count: number): string { return count === 1 ? "1 address" : `${count} addresses`; }

/** What became of one notice. A mail that failed says so, with the step and the error class the server recorded. */
export function noticeText(notice: Notice): string {
  if (notice.state === "sent") return `sent to ${people(notice.recipients)} at ${new Date(notice.sent_at ?? notice.queued_at).toLocaleString()}`;
  const why = notice.error ? ` (${notice.error})` : "";
  if (notice.state === "failed") return `not sent: given up after ${notice.attempts} ${notice.attempts === 1 ? "attempt" : "attempts"}${why}`;
  return notice.attempts === 0 ? `waiting to be sent to ${people(notice.recipients)}` : `not sent yet: ${notice.attempts} ${notice.attempts === 1 ? "attempt" : "attempts"} failed${why}; the server tries again`;
}

/**
 * The notices the server sent by mail about this run, or tried to. Nothing is shown when there are none, which is
 * also what a server that sends no mail returns. The list names no address: the run page is open.
 */
export function NoticeList({ notices }: { notices: RunView["notices"] }) {
  if (!notices?.length) return null;
  const failing = notices.some((notice) => notice.state !== "sent");
  return <section className={failing ? "run-alert run-alert--warning" : "run-alert run-alert--note"} aria-labelledby="notices-title">
    <p className="eyebrow">Notices by mail</p>
    <h2 id="notices-title">{failing ? "A notice about this run was not sent" : "Notices sent about this run"}</h2>
    <ul>{notices.map((notice, index) => <li key={`${notice.kind}-${notice.queued_at}-${index}`}><strong>{ABOUT[notice.kind]}</strong> <span>{noticeText(notice)}</span></li>)}</ul>
    {failing ? <p>A stop is stored and the run pauses whether or not a mail goes out. The state above is the record.</p> : null}
  </section>;
}
