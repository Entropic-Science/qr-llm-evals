import { useState } from "react";

/**
 * A value as the JSON the analysis wrote, behind a disclosure. The text is built when the disclosure is first
 * opened: a table can be a megabyte, and a results page has about a hundred of them.
 */
export function ExactJson({ value, summary = "Exact table JSON" }: { value: unknown; summary?: string }) {
  const [opened, setOpened] = useState(false);
  return (
    <details onToggle={(event) => { if (event.currentTarget.open) setOpened(true); }}>
      <summary>{summary}</summary>
      {opened ? <pre className="results-json">{JSON.stringify(value, null, 2)}</pre> : null}
    </details>
  );
}
