import { lazy, Suspense } from "react";
import { LoadBoundary } from "./LoadBoundary";

const Rendered = lazy(async () => ({ default: (await import("./Markdown")).Markdown }));

/**
 * A Markdown text for a view that is part of the first page. The renderer is fetched when the text is first
 * shown. Until it is there, and if it cannot be fetched, the text is shown as it is written, so it can always be read.
 */
export function LazyMarkdown({ source, className = "" }: { source: string; className?: string }) {
  const plain = <article className={`prose prose--plain ${className}`}>{source}</article>;
  return <LoadBoundary fallback={plain}><Suspense fallback={plain}><Rendered source={source} className={className} /></Suspense></LoadBoundary>;
}
