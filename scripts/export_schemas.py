#!/usr/bin/env python
"""Export the pydantic contracts to ``packages/contracts`` (spec §4 intro, AGENTS.md invariant 7).

Pipeline (one command, deterministic bytes)::

    pydantic models ──► packages/contracts/schema/<Model>.json      (one JSON Schema per contract)
                    ──► packages/contracts/schema/_bundle.json      (all contracts, shared $defs)
    evals/*.yaml    ──► packages/contracts/src/generated/cards.json (the registry, for the SPA)
    ENDPOINT_META   ──► packages/contracts/src/generated/endpoint-meta.json (keys ``card/endpoint``)
    token limits    ──► packages/contracts/src/generated/token-limits.json  (keys card id)
    shelved evals   ──► packages/contracts/src/generated/shelved.json       (card id → why)
    eval categories ──► packages/contracts/src/generated/eval-groups.json   (groups, card id → group)
    constants       ──► packages/contracts/src/generated/constants.json     (values the web app repeats)
    _bundle.json    ──► packages/contracts/src/generated/types.ts   (json-schema-to-typescript)
    <Model>.json    ──► packages/contracts/src/generated/zod.ts     (z.fromJSONSchema wrappers)

The TypeScript half runs ``packages/contracts/scripts/generate.ts`` through pnpm
so the JSON → TS rules live in one place. ``--check`` regenerates everything
into a temporary tree and fails on any byte difference (the ``schemas`` row of
``scripts/check.py``); nothing is written in check mode.

Usage::

    python scripts/export_schemas.py            # write
    python scripts/export_schemas.py --check    # verify committed output is current
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, get_args

from pydantic import BaseModel
from pydantic.json_schema import GenerateJsonSchema, models_json_schema

from qr_llm_evals.accounts.approvals import APPROVAL_VALID
from qr_llm_evals.api.approvals import PILOT_FREE_TOKENS
from qr_llm_evals.api.registry import TERMINAL_STATES
from qr_llm_evals.api.schema import (
    AdminPasswordReset,
    AdminUsersResponse,
    AdminUserUpdate,
    AdminUserView,
    AnalyseResponse,
    ApprovalDecision,
    ApprovalRequest,
    ApprovalsResponse,
    AuthResponse,
    CardItemsResponse,
    CardsResponse,
    CardView,
    ConfigParseRequest,
    ConfigParseResponse,
    CreateSessionRequest,
    EstimatesResponse,
    HealthResponse,
    JudgeCheckRequest,
    JudgeCheckResponse,
    LaunchRequest,
    LaunchResponse,
    LinkKeyRequest,
    LoginRequest,
    ModelsResponse,
    MyRunsResponse,
    PasswordChangeRequest,
    PreregRenderRequest,
    PreregRenderResponse,
    ReadinessRequest,
    ReadinessResponse,
    RunControlRequest,
    RunControlResponse,
    RunKeysRequest,
    RunKeysResponse,
    RunView,
    SavedKeysResponse,
    SaveKeyRequest,
    SessionControlRequest,
    SessionControlResponse,
    SessionJoinRequest,
    SessionJoinResponse,
    SessionPresenceRequest,
    SessionPresenceResponse,
    SessionQuestionnaireRequest,
    SessionView,
    SettleRequest,
    SignupRequest,
    StorageResponse,
    StudyView,
    UsageResponse,
    UserView,
    WithdrawRequest,
    WithdrawResponse,
)
from qr_llm_evals.cards import (
    EvalCard,
    SelectionEstimate,
    arm_roles,
    design,
    load_cards,
    statistical_plan,
)
from qr_llm_evals.cards.design_schema import DecisionsTable, HypothesisTest
from qr_llm_evals.cards.endpoint_meta import EndpointMeta, endpoint_meta_export
from qr_llm_evals.cards.eval_groups import eval_groups_export
from qr_llm_evals.cards.shelved import SHELVED
from qr_llm_evals.cards.token_limits import TokenLimit, token_limits_export
from qr_llm_evals.models.envelope import LEGACY_SAMPLE_COUNT
from qr_llm_evals.models.schema import DISCARD_BITS_ALLOWED, UNCONFIRMED_MARK, StudyConfig
from qr_llm_evals.readiness.gate import READINESS_MAX_AGE
from qr_llm_evals.runner.events import EVENT_TYPES
from qr_llm_evals.store.health import HealthSummary
from qr_llm_evals.store.schema import (
    GenerationRow,
    Halt,
    JudgeRow,
    ReadinessReport,
    ResultFlag,
    Run,
    Taint,
)
from qr_llm_evals.supervised.schema import Observer, Questionnaire, Session
from qr_llm_evals.tier0.schema import Tier0Record

REPO_ROOT = Path(__file__).resolve().parent.parent
CONTRACTS_DIR = REPO_ROOT / "packages" / "contracts"
SCHEMA_SUBDIR = "schema"
GENERATED_SUBDIR = Path("src") / "generated"
GENERATOR = CONTRACTS_DIR / "scripts" / "generate.ts"
BUNDLE_NAME = "_bundle.json"
CARDS_NAME = "cards.json"
ENDPOINT_META_NAME = "endpoint-meta.json"
TOKEN_LIMITS_NAME = "token-limits.json"
SHELVED_NAME = "shelved.json"
EVAL_GROUPS_NAME = "eval-groups.json"
CONSTANTS_NAME = "constants.json"
JSON_SCHEMA_DIALECT = "https://json-schema.org/draft/2020-12/schema"

#: The contracts, in the order they appear in ``_bundle.json`` / ``types.ts`` / ``zod.ts``.
#: Adding a model here is the only registration step; everything else is generated.
EXPORTS: tuple[type[BaseModel], ...] = (
    StudyConfig,
    EvalCard,
    SelectionEstimate,
    Run,
    GenerationRow,
    JudgeRow,
    Taint,
    ReadinessReport,
    Tier0Record,
    Session,
    Observer,
    Questionnaire,
    # HTTP wire shapes (spec §4.7), from api/schema.py
    HealthResponse,
    CardView,
    PreregRenderRequest,
    PreregRenderResponse,
    CardsResponse,
    ModelsResponse,
    EstimatesResponse,
    ConfigParseRequest,
    ConfigParseResponse,
    ReadinessRequest,
    ReadinessResponse,
    LaunchRequest,
    LaunchResponse,
    RunView,
    RunControlRequest,
    RunControlResponse,
    RunKeysRequest,
    RunKeysResponse,
    JudgeCheckRequest,
    JudgeCheckResponse,
    CreateSessionRequest,
    SessionView,
    SessionControlRequest,
    SessionControlResponse,
    SessionJoinRequest,
    SessionJoinResponse,
    SessionPresenceRequest,
    SessionPresenceResponse,
    SessionQuestionnaireRequest,
    AnalyseResponse,
    StudyView,
    WithdrawRequest,
    WithdrawResponse,
    # accounts
    SignupRequest,
    LoginRequest,
    LinkKeyRequest,
    PasswordChangeRequest,
    AdminPasswordReset,
    UserView,
    AuthResponse,
    UsageResponse,
    AdminUserView,
    AdminUsersResponse,
    AdminUserUpdate,
    SettleRequest,
    StorageResponse,
    SavedKeysResponse,
    SaveKeyRequest,
    MyRunsResponse,
    ApprovalRequest,
    ApprovalDecision,
    ApprovalsResponse,
    # designed studies
    EndpointMeta,
    TokenLimit,
    CardItemsResponse,
    DecisionsTable,
    # result checks
    ResultFlag,
    Halt,
    HealthSummary,
)

#: Hand-written files that live next to the generated ones and must survive ``--check``.
KEEP_IN_GENERATED: frozenset[str] = frozenset({"README.md"})


def _dump(data: Any) -> str:
    """Stable, diff-friendly JSON: 2-space indent, insertion order, UTF-8, LF."""
    return json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n"


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")


def model_schema(model: type[BaseModel]) -> dict[str, Any]:
    """Standalone JSON Schema for one contract (own ``$defs``), dialect declared."""
    schema = model.model_json_schema(schema_generator=GenerateJsonSchema, mode="validation")
    return {"$schema": JSON_SCHEMA_DIALECT, "$id": f"{model.__name__}.json", **schema}


def bundle_schema() -> dict[str, Any]:
    """One document with every contract as a property and all nested models in ``$defs``.

    ``json-schema-to-typescript`` compiles this into a single ``types.ts`` so a
    model shared by several contracts (``Provenance``, ``ModelRef`` …) gets one
    TypeScript name instead of one per file.
    """
    ref_map, defs = models_json_schema(
        [(m, "validation") for m in EXPORTS],
        ref_template="#/$defs/{model}",
        schema_generator=GenerateJsonSchema,
    )
    properties = {m.__name__: ref_map[(m, "validation")] for m in EXPORTS}
    return {
        "$schema": JSON_SCHEMA_DIALECT,
        "$id": BUNDLE_NAME,
        "title": "Contracts",
        "description": "Every qr-llm-evals contract, generated by scripts/export_schemas.py.",
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
        "$defs": defs["$defs"],
    }


def cards_export() -> list[dict[str, Any]]:
    """The registry as JSON, sorted by id (spec §5.2 'UI ↔ docs consistency')."""
    return [card.model_dump(mode="json") for _, card in sorted(load_cards().items())]


def constants_export() -> dict[str, Any]:
    """Values the web app repeats by hand, each read from the module that owns it.

    The web tests compare their copies with this file (``apps/web/src/lib/backend-parity.test.ts``
    and others), so no web test has to find a constant in Python source by its spelling. A table
    keeps the order of its module; a set is sorted.
    """

    def rows(table: Any) -> list[list[str]]:
        return [[card, endpoint, test] for (card, endpoint), test in table.items()]

    return {
        "approvals": {
            "pilot_free_tokens": PILOT_FREE_TOKENS,
            "valid_hours": int(APPROVAL_VALID.total_seconds() // 3600),
        },
        "arm_roles": {
            "quantum_source": arm_roles.QUANTUM_SOURCE,
            "same_route_controls": sorted(arm_roles.SAME_ROUTE_CONTROLS),
        },
        "conditioning": {
            "discard_bits_allowed": list(DISCARD_BITS_ALLOWED),
            "legacy_sample_count": LEGACY_SAMPLE_COUNT,
        },
        "design": {
            "control_permutations_per_level": design.CONTROL_PERMUTATIONS_PER_LEVEL,
            "hypothesis_tests": list(get_args(HypothesisTest)),
            "max_confirmatory": design.MAX_CONFIRMATORY,
            "max_permutations": design.MAX_PERMUTATIONS,
            "min_permutations": design.MIN_PERMUTATIONS,
            "paired_test": design.PAIRED_TEST,
            "permutations_per_level": design.PERMUTATIONS_PER_LEVEL,
            "preferred_epsilon": design.PREFERRED_EPSILON,
        },
        "plan": {
            "confirmatory_secondaries": sorted(
                map(list, statistical_plan.CONFIRMATORY_SECONDARIES)
            ),
            "primary_tests": rows(statistical_plan.PRIMARY_TESTS),
            "special_tests": rows(statistical_plan.SPECIAL_TESTS),
        },
        "readiness": {"max_age_minutes": int(READINESS_MAX_AGE.total_seconds() // 60)},
        "run": {
            "event_types": sorted(EVENT_TYPES),
            "terminal_states": sorted(TERMINAL_STATES),
        },
        "unconfirmed_mark": UNCONFIRMED_MARK,
    }


def render_python_outputs() -> dict[Path, str]:
    """Relative path → file text for everything Python produces."""
    out: dict[Path, str] = {}
    for model in EXPORTS:
        out[Path(SCHEMA_SUBDIR) / f"{model.__name__}.json"] = _dump(model_schema(model))
    out[Path(SCHEMA_SUBDIR) / BUNDLE_NAME] = _dump(bundle_schema())
    out[GENERATED_SUBDIR / CARDS_NAME] = _dump(cards_export())
    out[GENERATED_SUBDIR / ENDPOINT_META_NAME] = _dump(endpoint_meta_export())
    out[GENERATED_SUBDIR / TOKEN_LIMITS_NAME] = _dump(token_limits_export(load_cards()))
    # The evals no run can make, with the reason (cards/shelved.py), sorted by id.
    out[GENERATED_SUBDIR / SHELVED_NAME] = _dump(dict(sorted(SHELVED.items())))
    # The category of every eval (cards/eval_groups.py), groups in page order.
    out[GENERATED_SUBDIR / EVAL_GROUPS_NAME] = _dump(eval_groups_export())
    out[GENERATED_SUBDIR / CONSTANTS_NAME] = _dump(constants_export())
    return out


def run_ts_generator(root: Path) -> bool:
    """Run ``generate.ts`` with Node (24+ strips types natively). False if Node is missing.

    Node resolves ``json-schema-to-typescript`` / ``zod`` from the generator's own
    location (``packages/contracts/node_modules``), so ``pnpm install`` must have run.
    """
    if shutil.which("node") is None or not (CONTRACTS_DIR / "node_modules").is_dir():
        print(
            "WARNING: node or packages/contracts/node_modules missing; skipping types.ts / "
            "zod.ts generation (CI regenerates them — run `pnpm install` to check locally).",
            file=sys.stderr,
        )
        return False
    cmd = [
        "node",
        str(GENERATOR),
        "--schema-dir",
        str(root / SCHEMA_SUBDIR),
        "--out-dir",
        str(root / GENERATED_SUBDIR),
    ]
    subprocess.run(cmd, cwd=CONTRACTS_DIR, check=True)  # noqa: S603 - fixed argv, no user input
    return True


def _tree(root: Path, sub: Path) -> dict[Path, bytes]:
    base = root / sub
    if not base.is_dir():
        return {}
    return {p.relative_to(root): p.read_bytes() for p in sorted(base.rglob("*")) if p.is_file()}


def write_all() -> int:
    for rel, text in render_python_outputs().items():
        _write(CONTRACTS_DIR / rel, text)
    run_ts_generator(CONTRACTS_DIR)
    print(f"wrote contracts to {CONTRACTS_DIR.relative_to(REPO_ROOT)}")
    return 0


def check_all() -> int:
    with tempfile.TemporaryDirectory(prefix="qr-evals-contracts-") as tmp:
        root = Path(tmp)
        for rel, text in render_python_outputs().items():
            _write(root / rel, text)
        # Files not produced here but present in the real tree (README.md) are
        # copied so the comparison sees only generated content.
        for name in KEEP_IN_GENERATED:
            src = CONTRACTS_DIR / GENERATED_SUBDIR / name
            if src.is_file():
                _write(root / GENERATED_SUBDIR / name, src.read_text(encoding="utf-8"))
        ts_ok = run_ts_generator(root)

        expected: dict[Path, bytes] = {}
        actual: dict[Path, bytes] = {}
        for sub in (Path(SCHEMA_SUBDIR), GENERATED_SUBDIR):
            expected.update(_tree(root, sub))
            actual.update(_tree(CONTRACTS_DIR, sub))
        if not ts_ok:
            ts_files = {p for p in actual if p.suffix == ".ts"}
            actual = {p: b for p, b in actual.items() if p not in ts_files}

    drift = sorted({*expected, *actual}, key=str)
    problems = [
        f"{'missing' if p not in actual else 'stale' if p not in expected else 'differs'}: {p.as_posix()}"
        for p in drift
        if expected.get(p) != actual.get(p)
    ]
    if problems:
        print("contracts are out of date — run `python scripts/export_schemas.py`:")
        print("\n".join(f"  {p}" for p in problems))
        return 1
    print(f"contracts up to date ({len(expected)} files)")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--check", action="store_true", help="Verify instead of write.")
    args = parser.parse_args(argv)
    return check_all() if args.check else write_all()


if __name__ == "__main__":
    sys.exit(main())
