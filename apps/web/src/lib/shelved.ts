import { shelved } from "@qr-evals/contracts";

// The evals whose card says implemented and which no run can make.
//
// The list is the backend's (`cards/shelved.py`, exported to the contracts package as `shelved.json`); it is
// read here, never written. A study file that names such an eval still loads and runs: the eval produces
// nothing, and the page says so wherever the eval is shown.

/** Why no run can make this eval, as the end of a sentence, or `undefined` for an eval that runs. */
export function shelvedReason(cardId: string): string | undefined {
  return Object.hasOwn(shelved, cardId) ? shelved[cardId] : undefined;
}

/** The sentence the page shows for a shelved eval. */
export function shelvedText(cardId: string): string | undefined {
  const why = shelvedReason(cardId);
  return why === undefined ? undefined : `Shelved: no run can produce its outcomes, because ${why}.`;
}
