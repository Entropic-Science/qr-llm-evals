import type { MissingPrerequisite } from "@qr-evals/contracts";

const KIND_LABELS: Record<MissingPrerequisite["kind"], string> = {
  dataset: "dataset file",
  operator_file: "operator's file",
  nltk_data: "NLTK data",
  checkpoint: "model checkpoint",
  package: "package",
  sandbox: "sandbox service",
};

/** What happens to the eval when a run reaches it without this piece. */
export function prerequisiteEffect(piece: MissingPrerequisite): string {
  if (piece.needed_for === "group_scores") return "its outcomes over several replies are not computed until it is there";
  return piece.needed_for === "prompts" ? "the run stops at this eval" : "its replies are stored without scores";
}

/** One missing piece as a sentence: the eval, what is missing, and what a run does without it. */
export function prerequisiteLine(piece: MissingPrerequisite): string {
  return `${piece.card}: ${KIND_LABELS[piece.kind]} ${piece.name} is missing (${prerequisiteEffect(piece)}).`;
}
