import { determinismDoc } from "../lib/docs";
import { getMarkdownSection } from "../lib/markdown-section";
import { LazyMarkdown } from "./LazyMarkdown";
import { Modal } from "./Modal";
export const determinismPopupText = getMarkdownSection(determinismDoc(), "Popup text");
export function DeterminismBriefing({ open, onClose }: { open: boolean; onClose: () => void }) { return <Modal open={open} onClose={onClose} eyebrow="Before you select deterministic" title="What this guarantee means" footer={<button className="button button--primary" type="button" onClick={onClose}>I understand</button>}><LazyMarkdown source={determinismPopupText} className="prose--compact" /></Modal>; }
