import { cleanup, render, screen } from "@testing-library/react";
import { afterEach } from "vitest";
import { App } from "./App";

function renderAt(path: string) { window.history.pushState({}, "", path); return render(<App />); }
afterEach(() => { cleanup(); window.history.pushState({}, "", "/"); });

// Every page but the setup is fetched when it is opened, and a document after that, so these wait for the heading.
// Fetching a page's chunk the first time takes most of a second alone and more beside the rest of the suite, so the
// wait is bounded at five seconds, not the one second a query waits by default.
const FETCHED = { timeout: 5_000 };
describe("public routes", () => {
  it("renders the configure wizard at once, as part of the first file", () => { renderAt("/"); expect(screen.getByRole("heading", { level: 1 })).toHaveTextContent("Build the comparison"); });
  it("renders the documentation route", async () => { renderAt("/docs/determinism"); expect(await screen.findByRole("heading", { level: 1 }, FETCHED)).toHaveTextContent("Determinism in the evaluation harness"); });
  it("renders a document that is fetched on its own", async () => { renderAt("/docs/ANALYSIS_PLAN"); expect(await screen.findByRole("heading", { level: 1 }, FETCHED)).toBeInTheDocument(); expect(screen.getByRole("link", { name: "Analysis plan" })).toHaveClass("is-active"); });
  it("says so for a document that is not part of the build", async () => { renderAt("/docs/no-such-note"); expect(await screen.findByRole("heading", { level: 1 }, FETCHED)).toHaveTextContent("Document not found"); });
  it("renders the eval registry", async () => { renderAt("/evals"); expect(await screen.findByRole("heading", { level: 1 }, FETCHED)).toHaveTextContent("Evaluation registry"); });
  it("renders the contribution route, with the brief to copy once it is there", async () => { renderAt("/evals/add"); expect(await screen.findByRole("heading", { level: 1, name: "Add an eval to qr-llm-evals" }, FETCHED)).toBeInTheDocument(); expect(screen.getByRole("button", { name: "Copy agent brief" })).toBeEnabled(); });
  // `/home` was a page before the setup existed; none is left over.
  it.each(["/not-registered", "/home"])("renders a quiet fallback at %s", async (path) => { renderAt(path); expect(await screen.findByRole("heading", { level: 1 }, FETCHED)).toHaveTextContent("not registered"); });
});
