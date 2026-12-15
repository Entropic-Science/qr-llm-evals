import { useEffect, useMemo } from "react";
import { renderMarkdown } from "../../lib/markdown";

// The pre-registration document as the pages draw it: the draft page (routes/Prereg.tsx) and the published
// study page (routes/studies/Study.tsx) both use it.
/** The sections of a designed pre-registration that say what decides the study. */
const DECIDING_SECTIONS: readonly string[] = ["Hypotheses", "Decision rules", "Sample size"];

interface PublishedPrereg {
  markdown: string;
  prereg_hash: string;
  config_hash: string;
}

export interface PreregSection {
  id: string;
  title: string;
}

/** The anchor of a section of the pre-registration, from its H2 title. */
export function preregSectionId(title: string): string {
  const slug = title.trim().toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "");
  return `prereg-${slug || "section"}`;
}

/**
 * Give every H2 of the rendered (already sanitised) document an anchor and
 * list them. Both document kinds are handled alike: the legacy one has
 * "Hypotheses H0–H6", the designed one "Hypotheses", "Decision rules" and
 * "Sample size".
 */
export function anchorPreregSections(html: string): { html: string; sections: PreregSection[] } {
  const parsed = new DOMParser().parseFromString(html, "text/html");
  const sections: PreregSection[] = [];
  const used = new Set<string>();
  for (const heading of parsed.body.querySelectorAll("h2")) {
    const title = heading.textContent?.trim() ?? "";
    if (!title) continue;
    const base = preregSectionId(title);
    let id = base;
    for (let n = 2; used.has(id); n += 1) id = `${base}-${n}`;
    used.add(id);
    heading.id = id;
    sections.push({ id, title });
  }
  return { html: parsed.body.innerHTML, sections };
}

/**
 * The element the address names after `#`. A fragment that cannot be decoded
 * (an escape cut short, as in a mangled link) is taken as written: it names
 * no section, and it must not throw inside an effect, where nothing would
 * catch it.
 */
function hashTarget(): string {
  const raw = window.location.hash.slice(1);
  try { return decodeURIComponent(raw); } catch { return raw; }
}

function SectionLink({ section }: { section: PreregSection }) {
  return <li><a href={`#${section.id}`}>{section.title}</a></li>;
}

function PreregContents({ sections }: { sections: readonly PreregSection[] }) {
  if (sections.length === 0) return null;
  // Only a designed document has decision rules; a legacy one gets the plain list.
  const designed = sections.some((section) => section.title === "Decision rules");
  const deciding = designed ? DECIDING_SECTIONS.flatMap((title) => sections.filter((section) => section.title === title)) : [];
  return <nav className="prereg-contents" aria-label="Sections of this document">
    {deciding.length > 0 && <div className="prereg-contents__deciding">
      <p className="eyebrow">What decides this study</p>
      <ul>{deciding.map((section) => <SectionLink key={section.id} section={section} />)}</ul>
    </div>}
    <details open={!designed}>
      <summary>All {sections.length} sections</summary>
      <ol>{sections.map((section) => <SectionLink key={section.id} section={section} />)}</ol>
    </details>
  </nav>;
}

interface PreregRendererProps {
  document: PublishedPrereg | null;
  error?: string | null;
  isRendering?: boolean;
  isStale?: boolean;
  readOnly?: boolean;
  onRender?: () => void;
}

/** Shared document surface: the draft page and the published study page both use it. */
export function PreregRenderer({ document, error, isRendering = false, isStale = false, readOnly = false, onRender }: PreregRendererProps) {
  const markdown = document?.markdown ?? null;
  const rendered = useMemo(() => (markdown === null ? null : anchorPreregSections(renderMarkdown(markdown))), [markdown]);

  // A link from elsewhere (the results page links to the decision rules)
  // arrives before the document exists, so the browser cannot scroll to it.
  useEffect(() => {
    if (!rendered) return;
    const target = hashTarget();
    if (!rendered.sections.some((section) => section.id === target)) return;
    window.document.getElementById(target)?.scrollIntoView?.();
  }, [rendered]);

  return <section className="prereg-document" aria-labelledby="prereg-preview-title" aria-busy={isRendering}>
    <div className="prereg-document__bar">
      <div>
        <p className="eyebrow">Server-authored record</p>
        <h2 id="prereg-preview-title">Preregistration document</h2>
      </div>
      {!readOnly && <span className={`render-state ${isStale ? "render-state--stale" : document ? "render-state--current" : ""}`} role="status">
        {isRendering ? "Rendering…" : isStale ? "Stale · update required" : document ? "Current with configuration" : "Awaiting first render"}
      </span>}
    </div>
    {error && <p className="prereg-error" role="alert">{error}</p>}
    {!document && !isRendering && <div className="prereg-empty"><span className="prereg-empty__index">00</span><p>The Markdown preview will appear here once the server has rendered the statistical plan of this study.</p>{!readOnly && onRender && <button type="button" className="text-link prereg-empty__action" onClick={onRender}>Render the document <span aria-hidden="true">→</span></button>}</div>}
    {isRendering && !document && <div className="prereg-loading" role="status"><span />Verifying configuration and composing the statistical plan…</div>}
    {rendered && <>
      <PreregContents sections={rendered.sections} />
      <article className="prose prereg-preview" dangerouslySetInnerHTML={{ __html: rendered.html }} />
    </>}
  </section>;
}
