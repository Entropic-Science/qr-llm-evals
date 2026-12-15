import { cards, type ModelRef } from "@qr-evals/contracts";
import { cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { useState } from "react";
import { afterEach, describe, expect, it, vi } from "vitest";
import mixedJson from "../../../../packages/contracts/fixtures/file-only.aes-with-raw-arms.json";
import rawJson from "../../../../packages/contracts/fixtures/file-only.raw.json";
import { memoryStorage } from "../components/study/study-test-kit";
import { CONVERT_BUTTON, RAW_STATEMENT, rawArmIds } from "../routes/configure/fields/conditioning";
import { setCardMaxTokens, setConditioning, setEstimates, setPilot } from "./config-edits";
import { decodeShareConfig, encodeShareConfig, parseStudyConfig, readDraft, saveConfig, type WizardStudyConfig } from "./config-store";
import { PANELS } from "./panels";
import { rate } from "./recommendations";
import { pathOf } from "./roster";
import { toStudyYaml } from "./study-file";

// The studies only a study file can hold (AGENTS.md invariant 1): raw conditioning, `entropy: raw` on an arm, and
// the `prng_resample` and `prng_markov` sources. The page has no control that makes any of them. It must load
// such a study, show it as what it is, save it as it was, and never turn it into an AES-conditioned study unless
// the researcher presses the one button for that. The two fixtures are studies the backend's schema accepts.

vi.setConfig({ testTimeout: 30_000 });

const fixtures = resolve(process.cwd(), "../../packages/contracts/fixtures");
const QR: ModelRef = { id: "qr-llm", family: "qr_llm", provider: "qr_server", served_name: "qr-llm", checkpoint: null };

function study(json: unknown): WizardStudyConfig {
  const parsed = parseStudyConfig(json);
  if (!parsed) throw new Error("The fixture does not match StudyConfig.");
  return parsed;
}

function withoutNullKeys(value: unknown): unknown {
  if (Array.isArray(value)) return value.map(withoutNullKeys);
  if (value !== null && typeof value === "object") return Object.fromEntries(Object.entries(value).filter(([, item]) => item !== null && item !== undefined).map(([key, item]) => [key, withoutNullKeys(item)]));
  return value;
}

const STUDIES = [
  { name: "a raw study", json: rawJson as unknown, file: "file-only.raw.study.yaml", paths: { qrng_raw: "raw", ctrl_uniform: "raw", ctrl_resample: "raw", ctrl_markov: "raw", ctrl_engine: "engine" } },
  {
    name: "an AES-conditioned study with raw arms", json: mixedJson as unknown, file: "file-only.aes-with-raw-arms.study.yaml",
    paths: { qrng_aes: "conditioned", ctrl_aes_a: "conditioned", ctrl_aes_b: "conditioned", qrng_raw: "raw", ctrl_raw_a: "raw", ctrl_raw_b: "raw", ctrl_raw_markov: "raw" },
  },
] as const;

/** The conditioning panel and the arm table over one study held in state, as the setup holds it. */
function mount(initial: WizardStudyConfig) {
  const state = { latest: initial };
  function Shell() {
    const [config, setConfig] = useState(initial);
    const update = (next: WizardStudyConfig) => { state.latest = next; setConfig(next); };
    const recs = rate(config, cards);
    return <>{["conditioning", "arm-table"].map((id) => { const { Component } = PANELS.find((panel) => panel.id === id)!; return <Component key={id} config={config} updateConfig={update} cards={cards} modelOptions={[QR]} recs={recs} />; })}</>;
  }
  render(<Shell />);
  return state;
}

afterEach(cleanup);

describe.each(STUDIES)("$name from a study file", ({ json, file, paths }) => {
  const golden = () => readFileSync(resolve(fixtures, file), "utf8");

  it("is read as it is written: no setting is added, dropped or changed", () => {
    // A key that is null says the same as a key that is absent, and a saved file has neither.
    expect(withoutNullKeys(study(json))).toEqual(withoutNullKeys(json));
  });

  it("has every source the page has no picker for, on the path the backend puts it on", () => {
    const config = study(json);
    expect(Object.fromEntries(config.arms.map((arm) => [arm.id, pathOf(arm, config.conditioning)]))).toEqual(paths);
    expect(rawArmIds(config)).toEqual(Object.entries(paths).filter(([, path]) => path === "raw").map(([id]) => id));
    const sources = new Set(config.arms.map((arm) => arm.source));
    expect(sources.has("prng_resample")).toBe(true);
    expect(sources.has("prng_markov")).toBe(true);
  });

  it("comes back the same from the browser's draft, from a share link and from a saved file", () => {
    const config = study(json);
    const storage = memoryStorage();
    expect(saveConfig(config, storage)).toBe(true);
    expect(readDraft(storage)).toEqual(config);
    const shared = encodeShareConfig(config);
    expect(shared).not.toBeNull();
    expect(decodeShareConfig(shared!)).toEqual(config);
    expect(toStudyYaml(config)).toBe(golden());
  });

  it("keeps its conditioning and its arms through the edits of other settings", () => {
    const config = study(json);
    const firstCard = config.cards[0]!.card_id;
    const edited = setPilot(setEstimates(setCardMaxTokens(config, firstCard, 256), { reading_tps: 30 }), { prompts: 12 });
    expect(edited).not.toEqual(config);
    expect(edited.conditioning).toEqual(config.conditioning);
    expect(edited.arms).toEqual(config.arms);
    // An edit of the block itself changes the one key and leaves the mode and the raw keys alone.
    const redrawn = setConditioning(config, { draw_bytes: 9600 });
    expect(redrawn.conditioning).toEqual({ ...config.conditioning, draw_bytes: 9600 });
  });

  it("is shown with its raw arms named, and an edit on the page leaves the raw path as it was", () => {
    const config = study(json);
    const state = mount(config);
    const raw = Object.entries(paths).filter(([, path]) => path === "raw").map(([id]) => id);
    expect(screen.getByText(new RegExp(`^Raw arms: ${raw.join(", ")}\\.`))).toBeInTheDocument();
    // The sources only a file names are shown as what they are.
    for (const arm of config.arms) expect((within(screen.getByRole("group", { name: arm.id })).getByLabelText("Source") as HTMLSelectElement).value).toBe(arm.source);
    // No picker offers a file-only source to an arm that does not have it.
    const uniform = config.arms.find((arm) => arm.source === "prng_uniform")!;
    const offered = Array.from((within(screen.getByRole("group", { name: uniform.id })).getByLabelText("Source") as HTMLSelectElement).options).map((option) => option.value);
    expect(offered).not.toContain("prng_resample");
    expect(offered).not.toContain("prng_markov");
    // No control of the page has the value raw.
    for (const control of document.querySelectorAll("select, input")) expect((control as HTMLInputElement).value).not.toBe("raw");
    fireEvent.change(within(screen.getByRole("group", { name: uniform.id })).getByLabelText("Seed"), { target: { value: "77" } });
    expect(state.latest.arms.find((arm) => arm.id === uniform.id)?.study_seed).toBe(77);
    expect(state.latest.conditioning).toEqual(config.conditioning);
    expect(state.latest.arms.filter((arm) => arm.id !== uniform.id)).toEqual(config.arms.filter((arm) => arm.id !== uniform.id));
    expect(rawArmIds(state.latest)).toEqual(raw);
  });
});

describe("the one way from raw to AES-conditioned", () => {
  it("is the button of a raw study, which says what it does and has no way back", () => {
    const config = study(rawJson);
    const state = mount(config);
    expect(screen.getByText(RAW_STATEMENT)).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: CONVERT_BUTTON }));
    expect(state.latest.conditioning).toEqual({ mode: "aes128", key: "0".repeat(32), discard_bits: 88, draw_bytes: 25_600 });
    // The arms and their sources stay: the button changes the conditioning and nothing else.
    expect(state.latest.arms).toEqual(config.arms);
    expect(screen.queryByRole("button", { name: CONVERT_BUTTON })).not.toBeInTheDocument();
    expect(screen.queryByText(RAW_STATEMENT)).not.toBeInTheDocument();
  });

  it("is not offered to an AES-conditioned study, whose raw arms stay raw", () => {
    mount(study(mixedJson));
    expect(screen.queryByRole("button", { name: CONVERT_BUTTON })).not.toBeInTheDocument();
    expect(screen.queryByText(RAW_STATEMENT)).not.toBeInTheDocument();
  });
});
