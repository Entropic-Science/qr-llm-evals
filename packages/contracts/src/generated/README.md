# Generated — do not edit

Every file in this directory is written by `python scripts/export_schemas.py`
from the pydantic models under `backend/src/qr_llm_evals/**/schema.py`
(JSON Schema → TypeScript types + zod validators), from the eval registry
(`cards.json`), from `cards/endpoint_meta.py` (`endpoint-meta.json`), from
`cards/token_limits.py` (`token-limits.json`) and from `cards/shelved.py`
(`shelved.json`). CI
runs `scripts/export_schemas.py --check` and fails on drift.

To change a contract, change the pydantic model and regenerate.
