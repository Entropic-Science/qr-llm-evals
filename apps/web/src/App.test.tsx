import { cleanup, render, screen } from "@testing-library/react";
import { afterEach } from "vitest";
import { App } from "./App";

function renderAt(path: string) { window.history.pushState({}, "", path); return render(<App />); }
afterEach(() => { cleanup(); window.history.pushState({}, "", "/"); });

// Every page but the setup is fetched when it is opened, and a document after that, so these wait for the heading.
describe("public routes", () => {
  it("renders the configure wizard at once, as part of the first file", () => { renderAt("/"); expect(screen.getByRole("heading", { level: 1 })).toHaveTextContent("Build the comparison"); });
  it("renders the documentation route", async () => { renderAt("/docs/determinism"); expect(await screen.findByRole("heading", { level: 1 })).toHaveTextContent("Determinism in the evaluation harness"); });
  it("renders a document that is fetched on its own", async () => { renderAt("/docs/ANALYSIS_PLAN"); expect(await screen.findByRole("heading", { level: 1 })).toBeInTheDocument(); expect(screen.getByRole("link", { name: "Analysis plan" })).toHaveClass("is-active"); });
  it("says so for a document that is not part of the build", async () => { renderAt("/docs/no-such-note"); expect(await screen.findByRole("heading", { level: 1 })).toHaveTextContent("Document not found"); });
  it("renders the eval registry", async () => { renderAt("/evals"); expect(await screen.findByRole("heading", { level: 1 })).toHaveTextContent("Evaluation registry"); });
  it("renders the contribution route, with the brief to copy once it is there", async () => { renderAt("/evals/add"); expect(await screen.findByRole("heading", { level: 1, name: "Add an eval to qr-llm-evals" })).toBeInTheDocument(); expect(screen.getByRole("button", { name: "Copy agent brief" })).toBeEnabled(); });
  it("renders a quiet fallback", async () => { renderAt("/not-registered"); expect(await screen.findByRole("heading", { level: 1 })).toHaveTextContent("not registered"); });
  it("has no page left over from before the setup existed", async () => { renderAt("/home"); expect(await screen.findByRole("heading", { level: 1 })).toHaveTextContent("not registered"); });
});
