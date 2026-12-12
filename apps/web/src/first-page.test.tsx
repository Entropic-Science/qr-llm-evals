import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

// What the first page must not bring with it. A mocked module is built when it is first imported, so each of
// these fails the test the moment the setup, or anything it imports, imports it directly again.
const loaded = vi.hoisted(() => (name: string) => () => { throw new Error(`${name} is loaded with the first page`); });
vi.mock("markdown-it", loaded("the Markdown renderer"));
vi.mock("dompurify", loaded("the HTML sanitiser"));
vi.mock("./routes/Run", loaded("the run page"));
vi.mock("./routes/Live", loaded("the live page"));
vi.mock("./routes/Join", loaded("the observer page"));
vi.mock("./routes/Docs", loaded("the documents page"));
vi.mock("./routes/Prereg", loaded("the pre-registration page"));
vi.mock("./routes/studies/Study", loaded("the results page"));
vi.mock("./routes/Account", loaded("the account page"));
vi.mock("./routes/Admin", loaded("the admin page"));

afterEach(() => { cleanup(); window.history.pushState({}, "", "/"); });

describe("the first page", () => {
  it("is the setup alone: no other page and no document renderer is loaded with it", async () => {
    const { App } = await import("./App");
    window.history.pushState({}, "", "/");
    render(<App />);
    expect(screen.getByRole("heading", { level: 1 })).toHaveTextContent("Build the comparison");
  });

  it("keeps the rest of the app when a page cannot be fetched, and says to reload", async () => {
    const { App } = await import("./App");
    const quiet = vi.spyOn(console, "error").mockImplementation(() => undefined);
    window.history.pushState({}, "", "/runs/run-1");
    render(<App />);
    const failure = await screen.findByRole("alert");
    expect(failure).toHaveTextContent("This page could not be loaded.");
    expect(screen.getByRole("button", { name: "Reload" })).toBeInTheDocument();
    // The header and its navigation are still there.
    expect(screen.getByRole("navigation", { name: "Primary navigation" })).toBeInTheDocument();
    quiet.mockRestore();
  });
});
