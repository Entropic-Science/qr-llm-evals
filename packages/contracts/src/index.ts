/**
 * @qr-evals/contracts — the typed surface shared by apps/web and the backend.
 *
 * Everything under ./generated is produced by `python scripts/export_schemas.py`
 * from the pydantic schemas in backend/src/qr_llm_evals; never hand-edit it.
 * Hand-written helpers (zod refinements, fixtures) live beside this file.
 *
 * - `types.ts`  — TypeScript types compiled from `schema/_bundle.json`.
 * - `zod.ts`    — `<Name>Schema` zod validators built from `schema/<Name>.json`.
 * - `cards.json` — the eval registry (`evals/*.yaml`) as the SPA consumes it.
 * - `endpoint-meta.json` — what each headline endpoint is (`cards/endpoint_meta.py`).
 * - `token-limits.json` — the token limits a study may set per eval (`cards/token_limits.py`).
 * - `shelved.json` — the evals no run can make, with the reason (`cards/shelved.py`).
 * - `eval-groups.json` — the category of every eval, categories in page order (`cards/eval_groups.py`).
 * - `constants.json` — values the web app repeats by hand, each from the module that owns it;
 *   the web tests compare their copies with it (`scripts/export_schemas.py`, `constants_export`).
 */

import { z } from "zod";

import cardsJson from "./generated/cards.json";
import constantsJson from "./generated/constants.json";
import endpointMetaJson from "./generated/endpoint-meta.json";
import evalGroupsJson from "./generated/eval-groups.json";
import shelvedJson from "./generated/shelved.json";
import tokenLimitsJson from "./generated/token-limits.json";
import type { EndpointMeta, EvalCard, TokenLimit } from "./generated/types";
import { EndpointMetaSchema, EvalCardSchema, TokenLimitSchema } from "./generated/zod";

export const CONTRACTS_VERSION = "0.1.0";

export type * from "./generated/types";
export * from "./generated/zod";

/** The eval registry, validated against the EvalCard contract at load. */
export const cards: readonly EvalCard[] = EvalCardSchema.array().parse(cardsJson);

/** Cards a study may select today (`status: implemented` and `selectable: true`). */
export const selectableCards: readonly EvalCard[] = cards.filter(
  (c) => c.status === "implemented" && c.selectable,
);

export function cardById(id: string): EvalCard | undefined {
  return cards.find((c) => c.id === id);
}

/**
 * Label, scale, unit of analysis and range of every headline endpoint, keyed
 * `card/endpoint`. `executable` is false where the harness cannot compute the
 * endpoint yet, so it cannot decide a study.
 */
export const endpointMeta: Readonly<Record<string, EndpointMeta>> = z
  .record(z.string(), EndpointMetaSchema)
  .parse(endpointMetaJson);

/**
 * The token limits a study may set for each generating eval, keyed by card id:
 * the standard (the card's own), the recommended safe value and the bounds.
 * An eval that generates nothing has no entry.
 */
export const tokenLimits: Readonly<Record<string, TokenLimit>> = z
  .record(z.string(), TokenLimitSchema)
  .parse(tokenLimitsJson);

/**
 * The evals whose card says implemented and which no run can make, keyed by card
 * id, with the reason as the end of a sentence (`cards/shelved.py`). A study that
 * names one still loads and runs; the eval produces nothing.
 */
export const shelved: Readonly<Record<string, string>> = z.record(z.string(), z.string()).parse(shelvedJson);

/** A category of evals: what kind of thing they measure (`cards/eval_groups.py`). */
export interface EvalGroup { id: string; label: string; description: string }

const EvalGroupsSchema = z.object({
  groups: z.array(z.object({ id: z.string(), label: z.string(), description: z.string() })),
  of: z.record(z.string(), z.string()),
});
const evalGroupsData = EvalGroupsSchema.parse(evalGroupsJson);

/** The categories, in the order the pages list them. */
export const evalGroups: readonly EvalGroup[] = evalGroupsData.groups;

/** Eval id → category id; every card of the registry has one. */
export const evalGroupOf: Readonly<Record<string, string>> = evalGroupsData.of;

/** Durations the pages state, from the modules that own them (`constants.json`). */
export const durations = z.object({
  approvalValidHours: z.number().int().positive(),
  readinessMaxAgeMinutes: z.number().int().positive(),
}).parse({
  approvalValidHours: constantsJson.approvals.valid_hours,
  readinessMaxAgeMinutes: constantsJson.readiness.max_age_minutes,
});
