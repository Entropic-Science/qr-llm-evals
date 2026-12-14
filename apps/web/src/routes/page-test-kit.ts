/**
 * The app fetches the file of every page but the setup when that page is first opened (`page()` in `App.tsx`). A
 * test that opens pages through `<App />` loads them all once, before it starts, so a page is there as soon as it
 * is opened and no query has to wait for an import under the load of the whole suite.
 */
const pages = import.meta.glob(["./*.tsx", "./studies/*.tsx", "!./**/*.test.tsx"]);

export async function preloadPages(): Promise<void> {
  await Promise.all(Object.values(pages).map((load) => load()));
}
