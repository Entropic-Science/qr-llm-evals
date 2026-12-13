# Generated — do not edit

Every file in this directory is written by `python scripts/export_schemas.py`
from the pydantic models under `backend/src/qr_llm_evals/**/schema.py`
(JSON Schema → TypeScript types + zod validators), from the eval registry
(`cards.json`), from `cards/endpoint_meta.py` (`endpoint-meta.json`), from
`cards/token_limits.py` (`token-limits.json`), from `cards/shelved.py`
(`shelved.json`) and from the modules that own the values the web app repeats
by hand (`constants.json`: the design constants, the test tables of the
built-in plan, the allowed discard bits, the arm roles, the event types and
the terminal states of a run, the mark of an unconfirmed study). CI
runs `scripts/export_schemas.py --check` and fails on drift.

A web test that needs a value of the backend reads it here. It never reads a
`.py` file: add the value to `constants_export()` in the script instead.

To change a contract, change the pydantic model and regenerate.
