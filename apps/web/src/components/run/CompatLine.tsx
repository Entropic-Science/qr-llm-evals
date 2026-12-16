import type { CompatView } from "@qr-evals/contracts";
import { useState } from "react";
import { api } from "../../lib/api";

/** The keys of `Run.compat` in words, for the sentence that names the ones that differ. */
const KEY_WORDS: Readonly<Record<string, string>> = {
  sampler: "the sampler",
  entropy_server: "the entropy server",
  token_log: "the token log",
  checks: "the result checks",
  schedule: "the schedule",
  envelope: "the sampling envelope",
};

function keyWords(key: string): string {
  return key.startsWith("card:") ? `the eval ${key.slice("card:".length)}` : KEY_WORDS[key] ?? key;
}

/** What the page says of a comparison: comparable, or which versions differ. */
export function compatSentence(view: CompatView): string {
  if (view.comparable) return `Comparable with run ${view.other_run_id}: every version of its compatibility key is the same.`;
  if (view.differing.length === 0) return `Not comparable with run ${view.other_run_id}: this run has no compatibility key, because it never started.`;
  const words = view.differing.map(keyWords);
  const listed = words.length === 1 ? words[0] : `${words.slice(0, -1).join(", ")} and ${words[words.length - 1]}`;
  return `Not comparable with run ${view.other_run_id}: ${listed} ${words.length === 1 ? "differs" : "differ"}.`;
}

/** One line of the run page: whether this run's data are comparable with another run's (`GET /runs/{id}/compat`). */
export function CompatLine({ runId }: { runId: string }) {
  const [other, setOther] = useState("");
  const [said, setSaid] = useState<string | null>(null);
  const ask = async () => {
    const wanted = other.trim();
    if (!wanted) return;
    try {
      setSaid(compatSentence(await api.runCompat(runId, wanted)));
    } catch (error) {
      setSaid(error instanceof Error ? error.message : "The comparison could not be made.");
    }
  };
  return <form className="run-compat" onSubmit={(event) => { event.preventDefault(); void ask(); }}>
    <label>Compare with run <input value={other} onChange={(event) => setOther(event.target.value)} placeholder="run_…" /></label>
    <button type="submit" className="text-button">Compare</button>
    {said ? <span role="status">{said}</span> : null}
  </form>;
}
