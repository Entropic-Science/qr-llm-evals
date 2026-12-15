import { render, screen, within } from "@testing-library/react";
import { Route, Router, Switch } from "wouter";
import { memoryLocation } from "wouter/memory-location";
import { getDocSlugs } from "../lib/docs";
import { Docs } from "./Docs";

/** The docs page at `path`, under the one route the app gives it. */
function at(path: string) {
  const { hook } = memoryLocation({ path });
  return render(<Router hook={hook}><Switch><Route path="/docs/*?" component={Docs} /><Route>not found</Route></Switch></Router>);
}

describe("Docs", () => {
  it("lists every document of the build, the privacy note among them, under the one route of /docs", async () => {
    at("/docs");
    const index = within(screen.getByRole("navigation", { name: "Documentation" }));
    expect(index.getAllByRole("link").map((link) => link.getAttribute("href"))).toEqual(getDocSlugs().map((slug) => `/docs/${slug}`));
    expect(index.getByRole("link", { name: "Privacy" })).toHaveAttribute("href", "/docs/PRIVACY");
    expect(screen.queryByText("not found")).toBeNull();
  });

  it("opens a document by its name under the same route", async () => {
    at("/docs/PRIVACY");
    expect(within(screen.getByRole("navigation", { name: "Documentation" })).getByRole("link", { name: "Privacy" })).toHaveClass("is-active");
  });
});
