import { readdirSync, readFileSync } from "node:fs";
import { dirname, join, relative, resolve } from "node:path";

// A page module is loaded on its own when its route is opened (App.tsx). A page that imports another page pulls
// that page into its own load, so what two pages share lives in components/ or lib/.

const routes = resolve(process.cwd(), "src/routes");

function sources(dir: string): string[] {
  return readdirSync(dir, { withFileTypes: true }).flatMap((entry) => {
    const path = join(dir, entry.name);
    if (entry.isDirectory()) return sources(path);
    return /\.tsx?$/.test(entry.name) && !/\.test\.tsx?$/.test(entry.name) ? [path] : [];
  });
}

/** The page modules: the files of routes/ that App.tsx loads as pages, with no extension. */
const pages = new Set(
  [...readFileSync(resolve(process.cwd(), "src/App.tsx"), "utf-8").matchAll(/import\("\.\/routes\/([^"]+)"\)/g)].map((match) => match[1]!),
);

describe("page modules", () => {
  it("are imported by no other page", () => {
    const offenders: string[] = [];
    for (const file of sources(routes)) {
      for (const match of readFileSync(file, "utf-8").matchAll(/from "(\.[^"]+)"/g)) {
        const target = relative(routes, resolve(dirname(file), match[1]!)).replaceAll("\\", "/");
        if (pages.has(target) && target !== relative(routes, file).replace(/\.tsx?$/, "").replaceAll("\\", "/")) offenders.push(`${relative(routes, file)} → ${target}`);
      }
    }
    expect(pages.has("Prereg") && pages.has("studies/Study")).toBe(true); // the scan found the pages
    expect(offenders).toEqual([]);
  });
});
