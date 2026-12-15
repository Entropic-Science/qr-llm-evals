"""Results/secrets hygiene gate over *git-tracked* files (spec §5.2).

1. ``results/``, ``data/``, ``logs/`` are never tracked.
2. No ``*.jsonl`` outside ``backend/tests/fixtures/`` or ``packages/contracts/fixtures/``.
3. No Inspect ``*.eval`` logs.
4. No key files (``api-keys.json``, ``*.env`` other than ``*.env.example``).
5. No credential-shaped strings in tracked text files. Test fixtures that need a
   key-shaped value build it by concatenation (``"qrk_" + "..."``) so the source
   never contains the shape.
"""

from __future__ import annotations

import ast
import functools
import re
import subprocess
import tomllib
from pathlib import Path, PurePosixPath

REPO_ROOT = Path(__file__).resolve().parents[2]

FIXTURE_ROOTS = (("backend", "tests", "fixtures"), ("packages", "contracts", "fixtures"))
NEVER_TRACKED_DIRS = ("results", "data", "logs")
SECRET_PATTERNS = (
    re.compile(r"\bqrk_[A-Za-z0-9_-]{24,}\b"),  # qr-llm-api bearer keys
    re.compile(r"\bsk-ant-api\d{2}-[A-Za-z0-9_-]{20,}\b"),  # Anthropic
    re.compile(r"\bsk-or-v1-[a-f0-9]{32,}\b"),  # OpenRouter
    re.compile(r"\bsk-proj-[A-Za-z0-9_-]{32,}\b"),  # OpenAI project keys
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),  # AWS
)
TEXT_SUFFIXES = {".py", ".ts", ".tsx", ".md", ".yml", ".yaml", ".json", ".toml", ".txt", ".j2"}


@functools.cache
def _tracked() -> tuple[PurePosixPath, ...]:
    out = subprocess.run(  # noqa: S603 - fixed argv, no shell
        ["git", "ls-files", "-z"],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    ).stdout
    return tuple(PurePosixPath(p) for p in out.split("\0") if p)


def _under_fixtures(rel: PurePosixPath) -> bool:
    return any(rel.parts[: len(root)] == root for root in FIXTURE_ROOTS)


def test_artifact_directories_never_tracked() -> None:
    bad = [str(r) for r in _tracked() if r.parts and r.parts[0] in NEVER_TRACKED_DIRS]
    assert not bad, f"artifact directories must stay gitignored: {bad}"


def test_no_jsonl_outside_fixtures() -> None:
    bad = [str(r) for r in _tracked() if r.suffix == ".jsonl" and not _under_fixtures(r)]
    assert not bad, f"*.jsonl artifacts committed outside fixtures/: {bad}"


def test_no_inspect_eval_logs() -> None:
    bad = [str(r) for r in _tracked() if r.suffix == ".eval"]
    assert not bad, f"Inspect *.eval logs must never be committed: {bad}"


def _is_key_file(name: str) -> bool:
    """A file that holds keys, or settings with secrets: never tracked. A template is."""
    if name.endswith(".example"):
        return False
    return name == "api-keys.json" or name.endswith(".env") or ".env." in name


def test_the_rule_for_key_files_knows_every_usual_name() -> None:
    held = ["api-keys.json", ".env", "qr-llm-evals.env", ".env.local", ".env.production"]
    held += ["secrets.env.bak", "box.env.old"]
    free = ["qr-llm-evals.env.example", ".env.example", "environment.py", "ENV_REFERENCE.md"]
    assert [name for name in held if not _is_key_file(name)] == []
    assert [name for name in free if _is_key_file(name)] == []


def test_no_key_files() -> None:
    bad = [str(r) for r in _tracked() if _is_key_file(r.name)]
    assert not bad, f"key/env files must never be committed: {bad}"


def test_no_credential_shaped_strings() -> None:
    hits: list[str] = []
    for rel in _tracked():
        if rel.suffix not in TEXT_SUFFIXES:
            continue
        path = REPO_ROOT / rel
        if not path.is_file():
            # Tracked, but deleted in the working tree and not committed yet:
            # there is nothing left in it to scan.
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        hits.extend(f"{rel}: matches /{rx.pattern}/" for rx in SECRET_PATTERNS if rx.search(text))
    assert not hits, "credential-shaped strings in tracked files:\n" + "\n".join(hits)


#: The import name of a declared distribution where the two differ.
IMPORT_NAME = {"pyyaml": "yaml", "inspect-ai": "inspect_ai", "inspect-evals": "inspect_evals"}
#: Declared and imported by no line of ours, each for its reason.
IMPORTED_BY_ANOTHER = {
    "torch": "imported by sentence-transformers and model_equality_testing, pinned for both",
    "inspect-evals": "loaded by inspect_ai from the card's task name inspect_evals/novelty_bench",
}
#: The task modules whose ``endpoints()`` no code calls and which a document names as such
#: (docs/EVAL_REQUIREMENTS.md, status "code not called"; mask's card notes).
UNCALLED_ENDPOINTS = {"mask", "source_guessing", "source_guessing_self_report"}


def _our_sources() -> list[Path]:
    roots = (REPO_ROOT / "backend" / "src", REPO_ROOT / "evals", REPO_ROOT / "scripts")
    return [path for root in roots for path in sorted(root.rglob("*.py"))]


def _imported_names() -> set[str]:
    names: set[str] = set()
    for path in _our_sources():
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                names.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
                names.add(node.module.split(".")[0])
            elif (
                isinstance(node, ast.Call)
                and getattr(node.func, "attr", None) == "import_module"
                and node.args
                and isinstance(node.args[0], ast.Constant)
            ):
                names.add(str(node.args[0].value).split(".")[0])
    return names


def test_every_declared_package_is_imported() -> None:
    """A dependency of the package or of an extra that no line imports is dead weight on the box
    (audit A2-027: statsmodels, vendi-score and respx were declared and never imported)."""
    project = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    extras = {
        name: deps for name, deps in project["optional-dependencies"].items() if name != "dev"
    }
    declared = [*project["dependencies"], *(dep for deps in extras.values() for dep in deps)]
    imported = _imported_names()
    unused = []
    for requirement in declared:
        dist = re.split(r"[\s\[<>=@;]", requirement, maxsplit=1)[0].lower()
        module = IMPORT_NAME.get(dist, dist.replace("-", "_"))
        if dist not in IMPORTED_BY_ANOTHER and module not in imported:
            unused.append(dist)
    assert unused == []


def test_no_test_file_imports_another_test_file() -> None:
    """A helper two test files need lives in a helper module (AGENTS.md, "Tests", rule 9)."""
    importing = []
    for path in sorted((REPO_ROOT / "backend" / "tests").rglob("test_*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            names = (
                [alias.name for alias in node.names]
                if isinstance(node, ast.Import)
                else [node.module or ""]
                if isinstance(node, ast.ImportFrom)
                else []
            )
            if any(name.split(".")[-1].startswith("test_") for name in names):
                importing.append(path.name)
    assert importing == []


def test_a_task_module_has_no_endpoints_function_that_no_code_calls() -> None:
    """``endpoints()`` of a task module is called by its own ``group_scores()``; one that nothing
    calls computes an outcome no table shows (audit A2-027)."""
    uncalled = []
    for path in sorted((REPO_ROOT / "evals").glob("*/task.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        defined = any(
            isinstance(node, ast.FunctionDef) and node.name == "endpoints" for node in tree.body
        )
        called = any(
            isinstance(node, ast.Call) and getattr(node.func, "id", None) == "endpoints"
            for node in ast.walk(tree)
        )
        if defined and not called:
            uncalled.append(path.parent.name)
    assert sorted(uncalled) == sorted(UNCALLED_ENDPOINTS)
