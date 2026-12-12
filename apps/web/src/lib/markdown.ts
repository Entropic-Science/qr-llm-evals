import DOMPurify from "dompurify";
import MarkdownIt from "markdown-it";

// Markdown to sanitised HTML. The two libraries are a tenth of the build, so only the views that show a
// document import this module, and the setup (the first page) reaches it through `LazyMarkdown`.

const markdown = new MarkdownIt({ html: false, linkify: true, typographer: true });
export function renderMarkdown(source: string): string { return DOMPurify.sanitize(markdown.render(source), { USE_PROFILES: { html: true }, FORBID_TAGS: ["script", "style", "iframe", "object", "embed"] }); }
