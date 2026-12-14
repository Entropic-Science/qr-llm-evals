import { vi } from "vitest";
import { APPROVAL_TEXT } from "./approvals";

// How long an approval holds is the backend's (accounts/approvals.py, through constants.json); another value
// shows that the sentence reads it.
vi.mock("@qr-evals/contracts", async (importOriginal) => ({
  ...(await importOriginal<object>()),
  durations: { approvalValidHours: 48, readinessMaxAgeMinutes: 30 },
}));

describe("approval text", () => {
  it("says for how long an approval holds, as the backend sets it", () => {
    expect(APPROVAL_TEXT.adminIntro).toMatch(/, and an approval holds for 48 hours\.$/);
  });
});
