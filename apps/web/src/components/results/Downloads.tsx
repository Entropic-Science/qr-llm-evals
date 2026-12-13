import { downloadUrl } from "../../lib/results";
/**
 * `registration` is true for a study that has a registration text: a study with a decision module, whose text
 * was written when it was frozen.
 */
export function Downloads({ studyId, registration = false }: { studyId: string; registration?: boolean }) {
  return (
    <section className="results-downloads">
      <h2>Data & licence</h2>
      <p>
        Published data are licensed under{" "}
        <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>:
        share and adapt with attribution, a licence link, and an indication of
        changes. Published prose is CC BY-SA 4.0. Preserve provenance when
        reanalysing or redistributing results; consult the archived licence for
        the full terms.
      </p>
      <ul>
        {[
          ["bundle.tar.zst", "Complete reproducibility bundle"],
          ["bundle.tar.zst?parts=slim", "Bundle without token records (smaller)"],
          ["prereg.md", "Published preregistration (Markdown)"],
          ...(registration
            ? [["registration.md", "Registration text: the hashes of the frozen study, what each one fixes and how to recompute it (Markdown)"]]
            : []),
          ["LICENSE-data", "Data licence (LICENSE-data)"],
        ].map(([file, label]) => (
          <li key={file}>
            <a href={downloadUrl(studyId, file!)}>{label}</a>
          </li>
        ))}
      </ul>
    </section>
  );
}
