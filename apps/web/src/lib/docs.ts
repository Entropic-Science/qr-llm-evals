import { useEffect, useState } from "react";
import determinism from "../../../../docs/determinism.md?raw";

// The repository's documents (`docs/*.md`). Each is a file of its own in the build and is fetched when it is
// first read, so the half megabyte of them is not part of what every page loads. The determinism note is the
// exception: the setup shows a section of it before a choice is made, so it is always there.

const ALWAYS: Readonly<Record<string, string>> = { determinism };
const loaders = import.meta.glob<string>(["../../../../docs/*.md", "!../../../../docs/determinism.md"], { query: "?raw", import: "default" });
const bySlug = new Map<string, () => Promise<string>>([
  ...Object.entries(ALWAYS).map(([slug, source]) => [slug, () => Promise.resolve(source)] as const),
  ...Object.entries(loaders).map(([path, load]) => [path.match(/\/([^/]+)\.md$/)?.[1] ?? path, load] as const),
]);

export function getDocSlugs(): readonly string[] { return [...bySlug.keys()].sort(); }

/** The text of a document, or nothing when this build has no document of that name. */
export async function loadDoc(slug: string): Promise<string | undefined> {
  return await bySlug.get(slug.replace(/^\/+|\/+$/g, ""))?.();
}

/** The determinism note, which needs no loading. */
export function determinismDoc(): string { return determinism; }

export type DocState =
  | { status: "loading" }
  | { status: "ready"; source: string }
  /** This build has no document of that name. */
  | { status: "missing" }
  /** The document is part of the build and its file could not be fetched. */
  | { status: "failed" };

/** A document as it loads. */
export function useDoc(slug: string | undefined): DocState {
  const [state, setState] = useState<{ slug: string | undefined; doc: DocState }>({ slug, doc: { status: "loading" } });
  useEffect(() => {
    let current = true;
    const settle = (doc: DocState) => { if (current) setState({ slug, doc }); };
    if (slug === undefined) settle({ status: "missing" });
    else loadDoc(slug).then((source) => settle(source === undefined ? { status: "missing" } : { status: "ready", source }), () => settle({ status: "failed" }));
    return () => { current = false; };
  }, [slug]);
  // Until the effect has run for a new name, the state is still the last document's.
  return state.slug === slug ? state.doc : { status: "loading" };
}
