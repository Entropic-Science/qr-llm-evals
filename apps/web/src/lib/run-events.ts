import type { Progress, Provenance, RunView, Taint } from "@qr-evals/contracts";
import type { RunEvent } from "./api";

export interface RunEventState {
  /** The run record as the server last gave it, with the state and the progress the stream has reported since. */
  view: RunView;
  events: RunEvent[];
  refetchRequired: boolean;
  /** The arm of every sample that has started and not finished. */
  sampleArms: Record<string, string>;
  sourceByArm: Record<string, Provenance["source_label"]>;
  /** The newest taints the stream reported. A sample's taint is in `taints.jsonl` and not in the run record. */
  taints: Taint[];
}

const MAX_RECENT_EVENTS = 80;
const MAX_STREAM_TAINTS = 200;
/** Every provenance label (`SourceLabel` of `models/schema.py`). */
const SOURCE_LABEL_VALUES: ReadonlySet<string> = new Set<Provenance["source_label"]>([
  "quantum", "seeded_prng", "system_prng", "seeded_prng_biased", "resampled_prng", "provider_prng", "server_uniform_prng", "server_markov_prng",
]);

function object(value: unknown): Record<string, unknown> | undefined {
  return typeof value === "object" && value !== null ? value as Record<string, unknown> : undefined;
}

const runStates = new Set(["created", "ready", "running", "paused", "needs_keys", "analysing", "complete", "aborted"] as const);
type RunState = NonNullable<RunView["run"]["state"]>;
function isRunState(value: unknown): value is RunState {
  return typeof value === "string" && runStates.has(value as RunState);
}

export function runEventState(view: RunView): RunEventState {
  return { view, events: [], refetchRequired: false, sampleArms: {}, sourceByArm: {}, taints: [] };
}

/** The samples a progress record accounts for, finished or given up, over every arm and eval. */
export function settledSamples(progress: Progress | null | undefined): number {
  let settled = 0;
  for (const arm of Object.values(progress?.by_arm ?? {})) {
    for (const card of Object.values(arm?.by_card ?? {})) settled += (card?.done ?? 0) + (card?.aborted ?? 0);
  }
  return settled;
}

export function reduceRunEvent(state: RunEventState, event: RunEvent): RunEventState {
  // The text of a reply while it is generated is for the live view. Here it would only push the other events out of the list.
  if (event.type === "sample.delta") return state;
  const data = object(event.data);
  const events = [...state.events, event].slice(-MAX_RECENT_EVENTS);
  if (event.type === "resync") return { ...state, events, refetchRequired: true };
  if (event.type === "sample.started" && typeof data?.sample_ref === "string" && typeof data.arm_id === "string") {
    return { ...state, events, sampleArms: { ...state.sampleArms, [data.sample_ref]: data.arm_id } };
  }
  if (event.type === "sample.finished" && typeof data?.sample_ref === "string") {
    // A finished sample leaves the map, so the map holds the samples under way and not every sample of the run.
    const { [data.sample_ref]: armId, ...sampleArms } = state.sampleArms;
    const source = object(data.provenance)?.source_label;
    const labelled = armId !== undefined && typeof source === "string" && SOURCE_LABEL_VALUES.has(source) && state.sourceByArm[armId] !== source;
    const sourceByArm = labelled ? { ...state.sourceByArm, [armId]: source as Provenance["source_label"] } : state.sourceByArm;
    return { ...state, events, sampleArms, sourceByArm };
  }
  if (event.type === "run.state" && isRunState(data?.state)) {
    return { ...state, events, view: { ...state.view, run: { ...state.view.run, state: data.state }, control_state: data.state } };
  }
  if (event.type === "run.progress" && data?.by_arm && typeof data.by_arm === "object") {
    const progress: Progress = { by_arm: data.by_arm as NonNullable<Progress["by_arm"]> };
    return { ...state, events, view: { ...state.view, run: { ...state.view.run, progress } } };
  }
  if (event.type === "taint" && typeof data?.kind === "string" && typeof data.at === "string") {
    return { ...state, events, taints: [...state.taints, data as unknown as Taint].slice(-MAX_STREAM_TAINTS) };
  }
  return { ...state, events };
}

/**
 * The state after the run record was read again. The record decides everything except the progress: the server
 * writes the counts into the record when the run changes state and sends them on the stream every two seconds, so
 * a record read during a run has older counts, or none. Whichever accounts for more samples is kept.
 */
export function withServerView(state: RunEventState, view: RunView): RunEventState {
  const seen = state.view.run.progress;
  const ahead = seen !== undefined && seen !== null && settledSamples(seen) > settledSamples(view.run.progress);
  return { ...state, view: ahead ? { ...view, run: { ...view.run, progress: seen } } : view, refetchRequired: false };
}

const taintKey = (taint: Taint) => `${taint.kind}|${taint.sample_ref ?? taint.window_id ?? ""}|${taint.at}`;

/** The taints to list: those of the run record, then those the stream reported that the record does not have. */
export function listedTaints(state: RunEventState): Taint[] {
  const stored = state.view.run.taints ?? [];
  if (!state.taints.length) return stored;
  const known = new Set(stored.map(taintKey));
  return [...stored, ...state.taints.filter((taint) => !known.has(taintKey(taint)))];
}
