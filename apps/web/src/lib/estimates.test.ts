import { cards } from "@qr-evals/contracts";
import fixture from "../../../../packages/contracts/fixtures/estimates.json";
import { estimateSelection, itemsCeiling, itemsWithin } from "./estimates";

describe("estimate parity fixtures", () => {
  for (const item of fixture.cases) it(item.name, () => {
    const selected = cards.filter((card) => item.card_ids.includes(card.id));
    const result = estimateSelection(selected, {
      modelId: item.model_id,
      tpsByModel: item.assumptions.tps_by_model,
      readingTps: item.assumptions.reading_tps,
      tiledStreams: item.assumptions.tiled_streams,
      sessionMin: item.assumptions.session_min,
      overrides: item.overrides,
    });
    expect(result.tokens_per_arm).toBe(item.expected.tokens_per_arm);
    expect(result.time_unsupervised_h).toBeCloseTo(item.expected.time_unsupervised_h, 12);
    expect(result.observer_hours_single).toBeCloseTo(item.expected.observer_hours_single, 12);
    expect(result.observer_hours_tiled).toBeCloseTo(item.expected.observer_hours_tiled, 12);
    expect(result.sessions_single).toBe(item.expected.sessions_single);
    expect(result.sessions_tiled).toBe(item.expected.sessions_tiled);
    for (const [cardId, tokens] of Object.entries(item.expected.per_card_tokens)) expect(result.per_card.find(({ card_id }) => card_id === cardId)?.tokens_per_arm).toBe(tokens);
    expect(result.assumptions).toHaveProperty("formula");
  });
});

describe("what the estimate says of itself", () => {
  it("promises no refinement by a pilot: nothing reads a pilot's token counts back", () => {
    const { caveats } = estimateSelection(cards.slice(0, 1), { modelId: "qr-llm", tpsByModel: { "qr-llm": 40 } }).assumptions as { caveats: string[] };
    expect(caveats[0]).toBe("Token counts are registry estimates per arm. No pilot and no run changes them.");
    expect(caveats.join(" ")).not.toMatch(/pilot (refines|updates|corrects)/);
  });
});

describe("the prompt count a study may set", () => {
  // Mirrors Dataset.items_ceiling: a derived card's items are a default cap a study may raise.
  it("has no ceiling on a derived card and the card's own count elsewhere", () => {
    const derived = cards.find((card) => card.id === "source_guessing_self_report")!;
    const fixed = cards.find((card) => card.id === "self_referential_probe")!;
    expect(itemsCeiling(derived)).toBeNull();
    expect(itemsWithin(derived, 7200)).toBe(true);
    expect(itemsWithin(derived, 0)).toBe(false);
    expect(itemsCeiling(fixed)).toBe(fixed.dataset.items);
    expect(itemsWithin(fixed, fixed.dataset.items)).toBe(true);
    expect(itemsWithin(fixed, fixed.dataset.items + 1)).toBe(false);
  });
});
