/** The text under a second-level heading of a Markdown document, up to the next one; empty when there is no such heading. */
export function getMarkdownSection(source: string, heading: string): string {
  const lines = source.split(/\r?\n/);
  const start = lines.findIndex((line) => line.trim().toLocaleLowerCase() === `## ${heading}`.toLocaleLowerCase());
  if (start < 0) return "";
  const relativeEnd = lines.slice(start + 1).findIndex((line) => /^##\s+/.test(line));
  const end = relativeEnd < 0 ? lines.length : start + 1 + relativeEnd;
  return lines.slice(start + 1, end).join("\n").trim();
}
