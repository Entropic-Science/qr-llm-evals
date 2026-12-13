import type { StudyReportStatus } from "../../lib/results";
import { Markdown } from "../Markdown";
import { SvgFigure } from "./SvgFigure";

/**
 * The report of the study's own decision module for the selected analysis.
 *
 * A study file can name a decision module of the harness (`decision` in the study). The server runs it after
 * the analysis and stores what it wrote beside the tables; this shows the module's summary, its figures and
 * its files. The numbers and the figures are the module's script output: nothing here computes or rewords one.
 */
export function StudyReport({
  report,
  summary,
  fileUrl,
  figureUrl,
}: {
  report: StudyReportStatus;
  /** The module's Markdown summary; `null` when it could not be loaded. */
  summary: string | null;
  fileUrl: (name: string) => string;
  figureUrl: (name: string) => string;
}) {
  const heading = report.title ?? "The study's own decision report";
  return (
    <section className="results-study-report" aria-label={heading}>
      <p className="eyebrow">The study's own decision | script-computed</p>
      <h2>{heading}</h2>
      <p>
        Computed by the study's own module <code>{report.module}</code> after
        the analysis, from the stored replies of this run and with the
        constants that were frozen with the study. It is the study's own
        reading: the harness's verdicts and tables on this page do not read
        it, and it changes none of them.
      </p>
      {report.status === "complete" ? (
        <>
          {report.partial && (
            <p className="validation-note" role="note">
              <strong>Not a result of the study.</strong>{" "}
              {report.partial.note ??
                "This report belongs to a partial analysis of a run that did not complete."}
            </p>
          )}
          {summary !== null ? (
            <Markdown source={summary} />
          ) : (
            <p role="status">
              The summary of this report could not be loaded. Its files are
              listed below.
            </p>
          )}
          {report.figures.map((name) => (
            <SvgFigure
              key={name}
              url={figureUrl(name)}
              caption={`${name.replaceAll("_", " ")} | drawn by the study's script from the report above`}
            />
          ))}
          <h3>Files of this report</h3>
          <ul>
            {report.files.map((name) => (
              <li key={name}>
                <a href={fileUrl(name)}>{name}</a>
              </li>
            ))}
          </ul>
        </>
      ) : report.status === "failed" ? (
        <p role="alert">
          The report could not be computed
          {report.reason ? `: ${report.reason}` : "."} The tables, figures and
          verdicts of the analysis are not affected. It is computed again
          when the run is analysed again.
        </p>
      ) : (
        <p role="status">
          The report is not there yet: it is being computed, or the server
          stopped while it was. It is computed again when the run is analysed
          again.
        </p>
      )}
    </section>
  );
}
