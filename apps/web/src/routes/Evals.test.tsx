import { cards, type EvalCard } from "@qr-evals/contracts";
import { render, screen, within } from "@testing-library/react";
import { vi } from "vitest";
import { Evals } from "./Evals";

// No card of the registry is planned today, so the registry gets one more: a copy of the first card, planned.
vi.mock("@qr-evals/contracts", async (importOriginal) => {
  const original = await importOriginal<{ cards: readonly EvalCard[] }>();
  const planned: EvalCard = { ...original.cards[0]!, id: "planned_example", status: "planned", selectable: false };
  return { ...original, cards: [...original.cards, planned] };
});

/** The badge and the selectability of a card's row, as the page draws them. */
function status(cardId: string): [string | null, string | null] {
  const row = within(screen.getByRole("table")).getByText(cardId, { selector: "code" }).closest("tr")!;
  const stack = row.querySelector(".status-stack")!;
  return [stack.children[0]!.textContent, stack.children[1]!.textContent];
}

describe("Evals", () => {
  it("gives each card the badge of its status and says whether it can be selected", () => {
    render(<Evals />);
    const selectable = cards.find((card) => card.status === "implemented" && card.selectable)!;
    const fixed = cards.find((card) => card.status === "implemented" && !card.selectable)!;
    expect(status(selectable.id)).toEqual(["implemented", "Selectable"]);
    expect(status(fixed.id)).toEqual(["implemented", "Not selectable"]);
    expect(status("planned_example")).toEqual(["planned", "Not selectable"]);
  });
});
