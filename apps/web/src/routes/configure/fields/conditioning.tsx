import type { WizardStudyConfig } from "../../../lib/config-store";
import { setConditioning } from "../../../lib/config-edits";
import {
  AES_DEFAULT, DISCARD_BITS_ALLOWED, REFERENCE_CHOICE, REFERENCE_LABELS, conditioningProblems, drawBytes, keptBits, modeLabel,
  rawBytesPerToken, resolveConditioning,
} from "../../../lib/conditioning";
import { pathOf } from "../../../lib/roster";
import { Field, ReadOnlyField, type FieldProps } from "./Field";

// How the bytes of the entropy server reach the arms that draw from it: AES-conditioned, or as the card measured them.

const count = (value: number) => value.toLocaleString("en-US");
const UNUSED = "Not used for raw bytes.";
/** What the page says of a raw study. It has no control: the mode of a raw study is written in its file. */
export const RAW_STATEMENT = "This study runs on raw entropy: the quantum arm samples from the bytes exactly as the card measured them, compared with the reference the study names. Raw entropy is set in the study file only; this page makes AES-conditioned studies and has no setting for it.";
export const RAW_ABSENT = "This study has no conditioning block: it is from before the setting, and it runs on raw bytes compared with a fair byte.";
export const CONVERT_BUTTON = "Use AES-conditioned entropy";

/**
 * The arms of the study that are on the raw path: every arm that draws from the entropy server in a raw study, and
 * the `entropy: raw` arms of an AES-conditioned one (`on_raw_path` of `models/envelope.py`). A study without the
 * block has no reference to show, so it lists none.
 */
export function rawArmIds(config: WizardStudyConfig): string[] {
  if (config.conditioning === null || config.conditioning === undefined) return [];
  return config.arms.filter((arm) => pathOf(arm, config.conditioning) === "raw").map((arm) => arm.id);
}

/**
 * The block of a raw study taken to AES: its key, and the decided discard and draw (AES_DEFAULT: 88 bits and
 * 25,600 bytes), not the values the raw block carried; without the keys of the raw path.
 */
function toAes(config: WizardStudyConfig): WizardStudyConfig {
  const block = config.conditioning;
  if (block === null || block === undefined) return { ...config, conditioning: { ...AES_DEFAULT } };
  return { ...config, conditioning: { ...AES_DEFAULT, key: block.key ?? AES_DEFAULT.key } };
}

/**
 * What the quantum arm is served, as a statement. The page makes AES-conditioned studies only and has no
 * control that sets raw: a raw study comes from a study file (or from before the setting, without the block).
 * It is shown as what it is and stays raw through every other edit; the one change offered is to AES.
 */
export function ConditioningModeField({ config, updateConfig }: FieldProps) {
  const { mode, discard_bits } = resolveConditioning(config.conditioning);
  const absent = config.conditioning === null || config.conditioning === undefined;
  if (mode === "aes128") {
    return <ReadOnlyField
      path="conditioning.mode"
      label="Entropy served to the quantum arm"
      value={modeLabel(config.conditioning)}
      note={`The entropy server encrypts every 16-byte block of its raw read on its own with AES-128 under a public key, serves the first ${keptBits(discard_bits)} bits of each result and discards the other ${discard_bits}. The served bytes are uniform whatever the card's own byte distribution is. There is no chaining, no key renewal and no secret.`}
    />;
  }
  return <>
    <ReadOnlyField path="conditioning.mode" label="Entropy served to the quantum arm" value={modeLabel(config.conditioning)} />
    <p className="validation-note" role="note">{RAW_STATEMENT}{absent ? ` ${RAW_ABSENT}` : ""}</p>
    <div className="field">
      <button type="button" className="button button--secondary" onClick={() => updateConfig(toAes(config))}>{CONVERT_BUTTON}</button>
      <p className="field-note">This changes the study to AES-conditioned entropy. The page has no way back to raw.</p>
    </div>
  </>;
}

export function ConditioningKeyField({ config, updateConfig }: FieldProps) {
  const { mode, key } = resolveConditioning(config.conditioning);
  return <Field path="conditioning.key" label="AES-128 key" note={mode === "raw" ? UNUSED : "32 hexadecimal characters. The key is public: it is printed in the pre-registration and echoed by the server."}>
    <input
      value={key}
      disabled={mode === "raw"}
      spellCheck={false}
      maxLength={32}
      pattern="[0-9A-Fa-f]{32}"
      onChange={(event) => updateConfig(setConditioning(config, { key: event.target.value }))}
    />
  </Field>;
}

export function ConditioningDiscardField({ config, updateConfig }: FieldProps) {
  const { mode, discard_bits } = resolveConditioning(config.conditioning);
  const options = DISCARD_BITS_ALLOWED.includes(discard_bits) ? DISCARD_BITS_ALLOWED : [...DISCARD_BITS_ALLOWED, discard_bits];
  return <Field path="conditioning.discard_bits" label="Bits discarded of each block" note={mode === "raw" ? UNUSED : "64 to 120, in whole bytes. At least half of every block is discarded."}>
    <select value={discard_bits} disabled={mode === "raw"} onChange={(event) => updateConfig(setConditioning(config, { discard_bits: Number(event.target.value) }))}>
      {options.map((bits) => <option key={bits} value={bits}>{bits} discarded, {keptBits(bits)} kept</option>)}
    </select>
  </Field>;
}

/**
 * The raw path of a study file: its reference, window, fingerprints and card, as statements. A study without a
 * raw arm has none of them; the page says so and sets none.
 */
export function ConditioningReferenceField({ config }: FieldProps) {
  const raw = rawArmIds(config);
  const block = config.conditioning ?? null;
  const fingerprints = Object.entries(block?.fingerprints ?? {});
  const fields = (none: string) => {
    const reference = block?.reference ?? null;
    return <>
      <ReadOnlyField
        path="conditioning.reference"
        label="Reference of the raw arms"
        value={reference === null ? none : REFERENCE_LABELS[reference]}
        note={raw.length > 0 ? `Raw arms: ${raw.join(", ")}.${reference === "frozen" || reference === "sliding" ? ` ${REFERENCE_CHOICE}` : ""}` : undefined}
      />
      <ReadOnlyField path="conditioning.window_draws" label="Sliding window" value={block?.window_draws ? `${count(block.window_draws)} draws` : none} />
      <ReadOnlyField
        path="conditioning.fingerprints"
        label="Fingerprint files (SHA-256)"
        value={fingerprints.length > 0 ? fingerprints.map(([card, digest]) => `${card}: ${digest}`).join("; ") : none}
      />
      <ReadOnlyField path="conditioning.card" label="Card of the raw quantum arm" value={block?.card ?? none} />
    </>;
  };
  if (raw.length > 0) return fields("Not set");
  return <details className="settings-details">
    <summary>Raw arms</summary>
    <p className="field-note">This study has no raw arm. Raw arms, and their reference, are set in a study file only.</p>
    {fields("None")}
  </details>;
}

/** What a token costs in card bytes, and what the server would refuse. */
export function ConditioningSummary({ config }: FieldProps) {
  const resolved = resolveConditioning(config.conditioning);
  const problems = conditioningProblems(config.conditioning);
  const draw = drawBytes(config.conditioning);
  const note = resolved.mode === "raw"
    ? `Each token draws ${count(draw)} bytes from the card and uses them as they are.`
    : `Each token draws ${count(draw)} bytes, so ${count(rawBytesPerToken(config.conditioning))} raw bytes are read from the card for one token. The seeded and system pseudo-random arms are made inside the engine and are not conditioned.`;
  const statement = <ReadOnlyField path="conditioning.draw_bytes" label="Bytes drawn per token" value={count(draw)} note={note} />;
  return <>
    {statement}
    {problems.map((problem) => <p className="field-note" role="alert" key={problem.path}>{problem.message}</p>)}
  </>;
}
