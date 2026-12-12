import type { Progress, RunView } from "@qr-evals/contracts";
import type { RunEvent } from "./api";
import { listedTaints, reduceRunEvent, runEventState, settledSamples, withServerView } from "./run-events";

const snapshot: RunView = {
  live: true,
  run: {
    run_id: "run_fixture",
    study_id: "study_fixture",
    kind: "full",
    state: "created",
    created_at: "2026-01-01T00:00:00Z",
    key_name: "fixture",
    host_token_hash: "0".repeat(64),
    config_hash: "1".repeat(64),
  },
};

const progress = (done: number, aborted = 0): Progress => ({ by_arm: { qrng: { by_card: { poetry: { done, total: 4, aborted } } } } });
const taint = { kind: "engine_fallback", sample_ref: "s-1", detail: "fallback counter advanced", at: "2026-01-01T00:01:00Z" };

const recorded: RunEvent[] = [
  { id: "1", type: "run.state", data: { state: "running" } },
  { id: "2", type: "run.progress", data: { done: 2, total: 8, by_arm: progress(2).by_arm } },
  { id: "3", type: "sample.started", data: { sample_ref: "s-1", arm_id: "qrng", card_id: "poetry" } },
  { id: "4", type: "sample.finished", data: { sample_ref: "s-1", provenance: { source_label: "quantum" } } },
  { id: "5", type: "taint", data: taint },
  { id: "6", type: "resync", data: { dropped: 17 } },
];

describe("run event reducer", () => {
  it("reduces a recorded stream and signals a durable refetch after resync", () => {
    const reduced = recorded.reduce(reduceRunEvent, runEventState(snapshot));
    expect(reduced.view.run.state).toBe("running");
    expect(reduced.view.run.progress?.by_arm?.qrng?.by_card?.poetry?.done).toBe(2);
    expect(listedTaints(reduced)[0]?.kind).toBe("engine_fallback");
    expect(reduced.sourceByArm.qrng).toBe("quantum");
    expect(reduced.refetchRequired).toBe(true);
    expect(reduced.events).toHaveLength(6);
    expect(withServerView(reduced, snapshot).refetchRequired).toBe(false);
  });

  it("keeps only the samples under way, however many have finished", () => {
    let state = runEventState(snapshot);
    for (let index = 0; index < 500; index += 1) {
      state = reduceRunEvent(state, { type: "sample.started", data: { sample_ref: `s-${index}`, arm_id: "qrng" } });
      if (index % 2 === 0) state = reduceRunEvent(state, { type: "sample.started", data: { sample_ref: `c-${index}`, arm_id: "control" } });
      state = reduceRunEvent(state, { type: "sample.finished", data: { sample_ref: `s-${index}`, provenance: { source_label: "quantum" } } });
      if (index % 2 === 0) state = reduceRunEvent(state, { type: "sample.finished", data: { sample_ref: `c-${index}`, provenance: { source_label: "server_uniform_prng" } } });
    }
    expect(state.sampleArms).toEqual({});
    expect(state.sourceByArm).toEqual({ qrng: "quantum", control: "server_uniform_prng" });
    // One still under way is still known by its arm when it finishes.
    state = reduceRunEvent(state, { type: "sample.started", data: { sample_ref: "late", arm_id: "qrng" } });
    expect(state.sampleArms).toEqual({ late: "qrng" });
  });

  it("leaves the text of a reply under way out of the activity list and changes nothing for it", () => {
    const state = recorded.reduce(reduceRunEvent, runEventState(snapshot));
    // The same object, so a page drawn from it is not drawn again twenty times a second per stream.
    expect(reduceRunEvent(state, { type: "sample.delta", data: { sample_ref: "s-2", text: "word" } })).toBe(state);
  });
});

describe("the run record read again", () => {
  it("counts the samples a progress record accounts for", () => {
    expect(settledSamples(undefined)).toBe(0);
    expect(settledSamples({})).toBe(0);
    expect(settledSamples(progress(2, 1))).toBe(3);
  });

  it("keeps the counts of the stream when the record has none or older ones", () => {
    const live = reduceRunEvent(runEventState(snapshot), { type: "run.progress", data: { by_arm: progress(3).by_arm } });
    // The record of a run under way: written at the last change of state, before any sample.
    for (const stale of [undefined, { by_arm: {} }, progress(1)]) {
      const record: RunView = { ...snapshot, run: { ...snapshot.run, state: "running", ...(stale ? { progress: stale } : {}) } };
      const merged = withServerView(live, record);
      expect(merged.view.run.progress).toEqual(progress(3));
      // Everything else is the record's.
      expect(merged.view.run.state).toBe("running");
    }
  });

  it("takes the counts of the record when it is as far along or further", () => {
    const live = reduceRunEvent(runEventState(snapshot), { type: "run.progress", data: { by_arm: progress(3).by_arm } });
    for (const fresh of [progress(3), progress(4), progress(3, 1)]) {
      const record: RunView = { ...snapshot, run: { ...snapshot.run, progress: fresh } };
      expect(withServerView(live, record).view).toBe(record);
    }
  });

  it("keeps a sample's taint from the stream, which the run record does not hold", () => {
    const live = reduceRunEvent(runEventState(snapshot), { type: "taint", data: taint });
    const runLevel = { kind: "prereg_stale", detail: "hash differs", at: "2026-01-01T00:00:00Z" };
    const record = { ...snapshot, run: { ...snapshot.run, taints: [runLevel] } } as RunView;
    expect(listedTaints(withServerView(live, record))).toEqual([runLevel, taint]);
    // A taint the record has as well is listed once.
    const both = { ...snapshot, run: { ...snapshot.run, taints: [runLevel, taint] } } as RunView;
    expect(listedTaints(withServerView(live, both))).toEqual([runLevel, taint]);
  });
});
