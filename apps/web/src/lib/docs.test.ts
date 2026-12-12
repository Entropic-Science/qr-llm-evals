import { determinismDoc, getDocSlugs, loadDoc } from "./docs";

describe("the repository's documents", () => {
  it("lists every document, the one that is always loaded among them", () => {
    const slugs = getDocSlugs();
    expect(slugs).toEqual([...slugs].sort());
    for (const slug of ["determinism", "ANALYSIS_PLAN", "SETUP_GUIDE", "add-an-eval", "evals"]) expect(slugs).toContain(slug);
  });

  it("loads a document when it is asked for", async () => {
    await expect(loadDoc("ANALYSIS_PLAN")).resolves.toMatch(/^# Frozen statistical plan/);
    await expect(loadDoc("/add-an-eval/")).resolves.toMatch(/^# Add an eval/);
    await expect(loadDoc("determinism")).resolves.toBe(determinismDoc());
  });

  it("has nothing for a name that is not a document", async () => {
    await expect(loadDoc("no-such-note")).resolves.toBeUndefined();
    await expect(loadDoc("../package")).resolves.toBeUndefined();
  });
});
