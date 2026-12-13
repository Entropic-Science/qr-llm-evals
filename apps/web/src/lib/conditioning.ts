import type { Conditioning } from "@qr-evals/contracts";

// Entropy conditioning: what the entropy server does to its raw bytes before it serves them to an arm.
//
// The rules mirror `Conditioning` in `backend/src/qr_llm_evals/models/schema.py`, which mirrors the entropy
// server's own: every 16-byte raw block is encrypted on its own with AES-128 under a public key, and of each
// result the first bytes are served and the rest discarded. At least half of every block is discarded, in
// whole bytes.

export type RawReference = NonNullable<Conditioning["reference"]>;
/** The block with every setting filled in. The keys of the raw path stay optional: absent means not set. */
export type ResolvedConditioning = Required<Pick<Conditioning, "mode" | "key" | "discard_bits" | "draw_bytes">> & Conditioning;

/** Bytes of one AES block. */
export const AES_BLOCK_BYTES = 16;
/** Bits of each block that may be discarded: whole bytes, at least half of the block. */
export const DISCARD_BITS_ALLOWED: readonly number[] = [64, 72, 80, 88, 96, 104, 112, 120];
/** Bytes drawn per token by a study without the block (`LEGACY_SAMPLE_COUNT` in `models/envelope.py`). */
export const LEGACY_DRAW_BYTES = 10_000;
/** The refusal texts every repo of the stack shares. */
export const HALF_RULE_MESSAGE = "Bits discarded must be a whole number of bytes between 64 and 120. Serving more than half of each block may compromise the integrity of the signal.";
export const KEY_LENGTH_MESSAGE = "conditioning.key must be exactly 128 bits (32 hexadecimal characters).";
/** R38, verbatim wherever a raw reference is shown. */
export const REFERENCE_CHOICE = "A frozen baseline sees a sustained push, and it also reads the card's drift as a push. A sliding baseline removes drift, and with it any push that lasts longer than the window.";

/** What a new study starts with: AES-128 under the zero key, 88 bits discarded (5 bytes of each block served), a 25,600-byte draw (`STANDARD_DRAW_BYTES` of `models/schema.py`). */
export const AES_DEFAULT: ResolvedConditioning = { mode: "aes128", key: "0".repeat(32), discard_bits: 88, draw_bytes: 25_600 };

/** Bits served of each block (40 at the default). */
export function keptBits(discardBits: number): number {
  return 128 - discardBits;
}

/** What a study's mode is called, with the numbers of its own settings. The page offers no choice of mode. */
export function modeLabel(conditioning: Conditioning | null | undefined): string {
  const { mode, discard_bits } = resolveConditioning(conditioning);
  if (mode === "raw") return "Raw: the card's measured bytes";
  return `AES-128: uniform bytes, ${keptBits(discard_bits)} of 128 bits kept`;
}

export const REFERENCE_LABELS: Readonly<Record<RawReference, string>> = {
  ideal: "Ideal: a fair byte (mean 127.5)",
  frozen: "Frozen: the serving card's characterised baseline",
  sliding: "Sliding: the serving card's own recent draws",
};

/** The conditioning a study runs under. A study without the block is from before the setting and ran on raw bytes. */
export function resolveConditioning(conditioning: Conditioning | null | undefined): ResolvedConditioning {
  if (conditioning === null || conditioning === undefined) return { ...AES_DEFAULT, mode: "raw", draw_bytes: LEGACY_DRAW_BYTES };
  return { ...AES_DEFAULT, ...conditioning };
}

/** Bytes the amplifier draws per token: the block's `draw_bytes`, 10,000 for a study without the block. */
export function drawBytes(conditioning: Conditioning | null | undefined): number {
  return resolveConditioning(conditioning).draw_bytes;
}

/** Raw card bytes read for one token: 81,920 at the defaults, the draw itself for raw. */
export function rawBytesPerToken(conditioning: Conditioning | null | undefined): number {
  const { mode, discard_bits, draw_bytes } = resolveConditioning(conditioning);
  const kept = AES_BLOCK_BYTES - Math.floor(discard_bits / 8);
  if (mode === "raw" || !(kept >= 1)) return draw_bytes;
  return Math.ceil(draw_bytes / kept) * AES_BLOCK_BYTES;
}

/** What the server would refuse in the block, each with the study key it is about. Raw ignores the AES settings. */
export function conditioningProblems(conditioning: Conditioning | null | undefined): { message: string; path: string }[] {
  if (conditioning === null || conditioning === undefined) return [];
  const { mode, key, discard_bits, draw_bytes } = resolveConditioning(conditioning);
  const out: { message: string; path: string }[] = [];
  if (!/^[0-9A-Fa-f]{32}$/.test(key)) out.push({ message: KEY_LENGTH_MESSAGE, path: "conditioning.key" });
  if (!DISCARD_BITS_ALLOWED.includes(discard_bits)) out.push({ message: HALF_RULE_MESSAGE, path: "conditioning.discard_bits" });
  if (!Number.isInteger(draw_bytes) || draw_bytes < 1) {
    out.push({ message: "conditioning.draw_bytes must be a whole number of bytes, at least 1.", path: "conditioning.draw_bytes" });
  } else if (mode === "aes128" && DISCARD_BITS_ALLOWED.includes(discard_bits)) {
    const kept = AES_BLOCK_BYTES - discard_bits / 8;
    if (draw_bytes % kept !== 0) {
      out.push({
        message: `conditioning.draw_bytes (${draw_bytes}) must be a whole number of blocks: a multiple of the ${kept} bytes kept from each block.`,
        path: "conditioning.draw_bytes",
      });
    }
  }
  return out;
}
