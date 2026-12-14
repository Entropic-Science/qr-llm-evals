import { evalGroupOf, evalGroups, type EvalGroup } from "@qr-evals/contracts";

// The category of every eval, read from the backend (`cards/eval_groups.py`, exported as `eval-groups.json`).
// The eval picker, the registry page and the study map group evals by it, so all three agree.

/** The category an eval belongs to, or `undefined` for an eval the registry does not know. */
export function groupOf(cardId: string): EvalGroup | undefined {
  const id = Object.hasOwn(evalGroupOf, cardId) ? evalGroupOf[cardId] : undefined;
  return evalGroups.find((group) => group.id === id);
}

/** The category of the unusual evals; the pages mark it so it is not mistaken for a standard benchmark. */
export const EXPERIMENTAL = "experimental";

/** The categories that hold at least one of `cardIds`, in page order. */
export function groupsOf(cardIds: readonly string[]): EvalGroup[] {
  const present = new Set(cardIds.map((id) => groupOf(id)?.id));
  return evalGroups.filter((group) => present.has(group.id));
}
