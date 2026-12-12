import { render, screen } from "@testing-library/react";
import { DeterminismBriefing, determinismPopupText } from "./DeterminismBriefing";

describe("DeterminismBriefing", () => {
  it("shows the popup section of the documentation at once, before the renderer is there", () => {
    expect(determinismPopupText).toContain("sampling-deterministic");
    render(<DeterminismBriefing open onClose={() => undefined} />);
    expect(screen.getByRole("dialog")).toHaveTextContent("The QRNG arm is intentionally fresh");
    expect(screen.getByRole("dialog")).toHaveTextContent("sampling-deterministic");
  });

  it("then draws it as a document", async () => {
    render(<DeterminismBriefing open onClose={() => undefined} />);
    const dialog = screen.getByRole("dialog");
    expect(dialog.querySelector(".prose--plain")).not.toBeNull();
    await vi.waitFor(() => expect(dialog.querySelector(".prose--plain")).toBeNull());
    expect(dialog).toHaveTextContent("The QRNG arm is intentionally fresh");
    expect(dialog.querySelector(".prose p")).not.toBeNull();
  });
});
