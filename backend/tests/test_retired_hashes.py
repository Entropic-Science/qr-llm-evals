"""Acceptance 3: no file offers a hash as entropy conditioning any more.

The hash conditioning (``hash_truncate`` with SHA-256, SHA-512, SHA3-256 or
BLAKE2b) was replaced by AES-128 and retired. This walks the sources, the
documents and the study files, and fails on any line that names the retired
mode or one of its keys, or names one of the four hashes on a line about
conditioning. A line within two lines of the word "retire" is a refusal or
its explanation and is allowed. SHA-256 for integrity (config, plan, prereg,
file and key hashes) is not about conditioning and is not looked for.
``CHANGELOG.md`` keeps the history and is not walked.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

#: Where a hash could be offered: the backend, the web app, the contracts, the
#: scripts, the documents and the study files.
WALKED = (
    "backend/src",
    "apps/web/src",
    "packages/contracts/src",
    "packages/contracts/schema",
    "packages/contracts/fixtures",
    "scripts",
    "docs",
    "studies",
    "evals",
    "config",
    "infra",
    "AGENTS.md",
    "README.md",
)
SUFFIXES = {".py", ".ts", ".tsx", ".md", ".j2", ".yaml", ".yml", ".json", ".txt", ".example"}
#: The retired mode and keys, wherever they appear.
RETIRED = re.compile(
    r"hash_truncate|qr_conditioning_(?:hash|in_bytes|keep_bytes)|qr-conditioning-(?:hash|in-bytes|keep-bytes)"
)
#: The four hashes, counted on a line that is about conditioning.
HASHES = re.compile(r"sha-?256|sha-?512|sha3[-_]?256|blake2b", re.IGNORECASE)
CONDITIONING = re.compile(r"condition", re.IGNORECASE)
RETIRE = re.compile(r"retire", re.IGNORECASE)


def _files() -> Iterator[Path]:
    for name in WALKED:
        path = REPO_ROOT / name
        if path.is_file():
            yield path
        elif path.is_dir():
            for found in sorted(path.rglob("*")):
                if (
                    found.is_file()
                    and found.suffix in SUFFIXES
                    and "node_modules" not in found.parts
                    and "__pycache__" not in found.parts
                ):
                    yield found


def offending_lines(text: str) -> list[int]:
    """1-based numbers of the lines that offer a retired hash conditioning."""
    lines = text.splitlines()
    near_retire = {
        k for i, line in enumerate(lines) if RETIRE.search(line) for k in range(i - 2, i + 3)
    }
    out = []
    for i, line in enumerate(lines):
        offers = RETIRED.search(line) or (HASHES.search(line) and CONDITIONING.search(line))
        if offers and i not in near_retire:
            out.append(i + 1)
    return out


def test_the_search_finds_what_it_is_for() -> None:
    assert offending_lines("mode: hash_truncate") == [1]
    assert offending_lines('"qr_conditioning_keep_bytes": 16') == [1]
    assert offending_lines("conditioning hashes each block with SHA-256") == [1]
    assert offending_lines("the config hash is a SHA-256") == []
    assert offending_lines("x\n`hash_truncate` was retired.\ny") == []


def test_no_file_offers_a_hash_as_conditioning() -> None:
    found = [
        f"{path.relative_to(REPO_ROOT).as_posix()}:{number}"
        for path in _files()
        for number in offending_lines(path.read_text(encoding="utf-8", errors="replace"))
    ]
    assert found == [], "a retired hash conditioning is still offered at:\n" + "\n".join(found)
