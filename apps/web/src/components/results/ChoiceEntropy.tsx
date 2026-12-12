/**
 * The `tier0_choice_entropy` table (backend `tier0/endpoints.py`,
 * `choice_entropy_table`): per eval and arm, the tokens whose engine log
 * reported their choice entropy, its mean in nats and the effective number of
 * choices (exp of the mean). It describes the arms; it is no test, enters no
 * verdict and leaves nothing out. A run whose token logs predate the field has
 * no such table.
 */
export const CHOICE_ENTROPY_TABLE = "tier0_choice_entropy";

interface ChoiceRow {
  card_id: string;
  arm_id: string;
  n_tokens: number;
  mean_nats: number;
  effective_choices: number;
}

function rowsOf(table: Record<string, unknown>): ChoiceRow[] {
  return Array.isArray(table.rows) ? (table.rows as ChoiceRow[]) : [];
}

function number(value: number, digits: number) {
  return value.toLocaleString("en", { maximumFractionDigits: digits });
}

export function ChoiceEntropy({ table }: { table: Record<string, unknown> }) {
  const rows = rowsOf(table);
  return (
    <section aria-labelledby="choice-entropy">
      <h2 id="choice-entropy">How many choices each token had</h2>
      <p>
        For every token the engine records the entropy, in nats, of the
        distribution its random number selected from, after temperature and
        truncation. The mean over an arm&apos;s tokens, and its exponential, the
        effective number of choices, describe how much room the sampling left
        for the source to act on. This table describes the arms. It is not a
        test, it enters no verdict and no token is left out because of it.
      </p>
      {rows.length === 0 ? (
        <p>No token of this run carries a choice entropy.</p>
      ) : (
        <div className="results-table" tabIndex={0}>
          <table>
            <caption>Choice entropy, by eval and arm</caption>
            <thead>
              <tr>
                <th>Eval</th>
                <th>Arm</th>
                <th>Tokens</th>
                <th>Mean choice entropy (nats)</th>
                <th>Effective number of choices</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((row) => (
                <tr key={`${row.card_id}/${row.arm_id}`}>
                  <th scope="row">
                    <code>{row.card_id}</code>
                  </th>
                  <td>
                    <code>{row.arm_id}</code>
                  </td>
                  <td>{row.n_tokens.toLocaleString("en")}</td>
                  <td>{number(row.mean_nats, 4)}</td>
                  <td>{number(row.effective_choices, 2)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}
