"""The register of what each eval needs says what the registry and the code say.

``docs/EVAL_REQUIREMENTS.md`` has one row per card ("Evals") and one row per
primary and secondary outcome ("Outcomes"). Each test here fails when a card,
an outcome, a pin or a rule of the code changes and the register does not.
The register may not call an outcome available that a run does not produce
(AGENTS.md invariant 10).

What the tests can check is what the code states: the cards and their
outcomes, the dataset source and revision, the judge, the eval a derived card
works on, the outcomes a designed study may register, the judged outcomes and
every pinned hash. The sizes, the licences and the state of the server are
read by a person.
"""

from __future__ import annotations

import re

import pytest

from qr_llm_evals.analysis.endpoints import JUDGED_ENDPOINTS
from qr_llm_evals.analysis.metrics_heavy import embeddings, nli, sage
from qr_llm_evals.cards import EvalCard, design, load_cards
from qr_llm_evals.cards.endpoint_meta import ENDPOINT_META
from qr_llm_evals.cards.loader import REPO_ROOT
from test_group_scores import GROUP_OUTCOMES

REGISTER = REPO_ROOT / "docs" / "EVAL_REQUIREMENTS.md"

#: The statuses of the "Outcomes" table, as its legend defines them.
STATUSES = frozenset(
    {
        "per reply",
        "per group",
        "judged",
        "token stream",
        "special block",
        "code not called",
        "other name",
        "not implemented",
    }
)
#: Statuses under which a table of the analysis has values today.
HAS_VALUES = frozenset({"per reply", "per group", "judged", "token stream"})
#: The letters of the "Work packages" table.
PACKAGES = frozenset("ABCDEFGH")
DASH = "–"


@pytest.fixture(scope="module")
def cards() -> dict[str, EvalCard]:
    return load_cards()


@pytest.fixture(scope="module")
def register() -> str:
    return REGISTER.read_text(encoding="utf-8").replace("\r\n", "\n")


def _part(doc: str, heading: str) -> str:
    """The text under ``heading``, up to the next heading of the same or a higher level."""
    level = heading.split(" ", 1)[0]
    start = doc.index(f"\n{heading}\n") + 1
    following = re.compile(rf"^#{{1,{len(level)}}} ", re.MULTILINE)
    end = following.search(doc, start + len(heading))
    return doc[start : end.start() if end else len(doc)]


def _table(part: str, first_column: str) -> list[dict[str, str]]:
    """The rows of the table whose header starts with ``first_column``, keyed by header."""
    lines = part.split("\n")
    start = next(i for i, line in enumerate(lines) if line.startswith(f"| {first_column} |"))
    header = [cell.strip() for cell in lines[start].strip("|").split("|")]
    rows: list[dict[str, str]] = []
    for line in lines[start + 2 :]:
        if not line.startswith("|"):
            break
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        assert len(cells) == len(header), line
        rows.append(dict(zip(header, cells, strict=True)))
    return rows


def _code(cell: str) -> str:
    """A cell that is one code span, without its marks."""
    assert cell.startswith("`") and cell.endswith("`") and cell.count("`") == 2, cell
    return cell.strip("`")


def _companion(card: EvalCard, cards: dict[str, EvalCard]) -> str | None:
    source = card.dataset.source
    name = source.removeprefix("derived:")
    return name if source.startswith("derived:") and name in cards else None


def test_every_card_has_a_row_that_matches_it(register: str, cards: dict[str, EvalCard]) -> None:
    rows = _table(_part(register, "## 2. Evals"), "Eval")
    assert [_code(row["Eval"]) for row in rows] == list(cards), (
        "one row per card, in registry order"
    )
    for row in rows:
        card = cards[_code(row["Eval"])]
        assert _code(row["Dataset source"]) == card.dataset.source, card.id
        revision = (card.dataset.revision or "").removeprefix("sha256:")
        assert row["Revision"] == (f"`{revision[:12]}`" if revision else DASH), card.id
        assert row["Judge"] == ("yes" if card.judge.kind == "llm" else "no"), card.id
        companion = _companion(card, cards)
        assert row["Needs eval"] == (f"`{companion}`" if companion else DASH), card.id
        if companion:
            assert row["Prompts come from"] == "earlier eval", card.id
        if card.engine == "inspect":
            assert "`[inspect]`" in row["Extra"], card.id


def test_every_outcome_has_a_row_that_matches_the_code(
    register: str, cards: dict[str, EvalCard]
) -> None:
    rows = _table(_part(register, "## 3. Outcomes"), "Eval")
    expected = [
        (card.id, endpoint, role)
        for card in cards.values()
        for role, endpoints in (
            ("primary", card.endpoints.primary),
            ("secondary", card.endpoints.secondary),
        )
        for endpoint in endpoints
    ]
    listed = [(_code(row["Eval"]), _code(row["Outcome"]), row["Role"]) for row in rows]
    assert listed == expected, "one row per outcome, in registry order"

    for row in rows:
        card_id, endpoint = _code(row["Eval"]), _code(row["Outcome"])
        card = cards[card_id]
        where = f"{card_id}/{endpoint}"
        status = _code(row["Status"])
        assert status in STATUSES, where
        # The register and the planning code agree on what a designed study may register.
        assert row["Designed"] == ("yes" if design.eligible(card, endpoint) else "no"), where
        if (card_id, endpoint) in JUDGED_ENDPOINTS:
            assert status == "judged", where
        if status == "judged":
            assert card.judge.kind == "llm", where
        if status == "per group":
            # The eval's task module has the group function, and the test of it names the outcome.
            assert endpoint in GROUP_OUTCOMES.get(card_id, ()), where
            assert row["Designed"] == "no", where
        if status == "per reply":
            # The scorer names the value it returns.
            task = (REPO_ROOT / "evals" / card_id / "task.py").read_text(encoding="utf-8")
            assert f'"{endpoint}"' in task, where
        meta = ENDPOINT_META.get((card_id, endpoint))
        if meta is not None and meta.executable:
            assert status in HAS_VALUES, where
        # Nothing is called available that a run does not produce.
        takes = row["To make it available"]
        if takes.startswith("available"):
            assert status in HAS_VALUES | {"special block", "other name"}, where
        else:
            assert status not in {"per reply", "token stream"} or ":" in takes, where
        package = re.match(r"([A-H]): ", takes)
        assert package or takes.startswith(("available", "no package: ")), where
        if package:
            assert package.group(1) in PACKAGES, where


def test_the_work_packages_are_the_ones_the_outcomes_name(register: str) -> None:
    rows = _table(_part(register, "## 6. Work packages"), "Package")
    assert {row["Package"].strip("*") for row in rows} == PACKAGES
    outcomes = _table(_part(register, "## 3. Outcomes"), "Eval")
    for letter in "BCD":
        count = sum(row["To make it available"].startswith(f"{letter}: ") for row in outcomes)
        row = next(row for row in rows if row["Package"].strip("*") == letter)
        if count == 0:
            # A package with no outcome left to it says that it is built.
            assert row["What it builds"].startswith("Built"), letter
        else:
            assert f"The {count} outcomes marked {letter}" in row["What it unlocks"], letter


def test_the_counts_of_the_outcomes_are_those_of_the_table(register: str) -> None:
    part = _part(register, "## 3. Outcomes")
    rows = _table(part, "Eval")
    count = {status: sum(_code(row["Status"]) == status for row in rows) for status in STATUSES}
    plain = " ".join(part.split())
    assert f"Of the {len(rows)} outcomes" in plain
    for phrase in (
        f"{sum(count[status] for status in HAS_VALUES)} have values a table reads",
        f"{count['per reply']} per reply",
        f"{count['per group']} per group",
        f"{count['judged']} judged",
        f"{count['token stream']} on the token stream",
        f"{count['special block']} are computed in a special block",
        f"{count['code not called']} have code that no run calls",
        f"{count['other name']} are stored under another name",
        f"{count['not implemented']} are not implemented",
    ):
        assert phrase in plain, phrase


def test_every_pin_of_the_code_is_in_the_register(
    register: str, cards: dict[str, EvalCard]
) -> None:
    files = _part(register, "## 5. Files and checkpoints")
    for card in cards.values():
        task = REPO_ROOT / "evals" / card.id / "task.py"
        if not task.is_file():
            continue
        source = task.read_text(encoding="utf-8")
        for digest in re.findall(r"\b[0-9a-f]{64}\b", source):
            assert digest in files, f"{card.id}: SHA-256 {digest} is not in the register"
        if "urllib.request" in source:
            # A card that downloads its file names the revision it downloads.
            revision = (card.dataset.revision or "").removeprefix("sha256:")
            assert revision and revision in files, card.id
    for model, revision in (
        (embeddings.EMBEDDING_MODEL_ID, embeddings.EMBEDDING_MODEL_REVISION),
        (nli.NLI_MODEL_ID, nli.NLI_MODEL_REVISION),
        (sage.SAGE_MODEL_ID, sage.SAGE_MODEL_REVISION),
    ):
        assert f"`{model}` | `{revision}`" in files, model


def test_the_pairs_of_cards_are_the_derived_cards(
    register: str, cards: dict[str, EvalCard]
) -> None:
    rows = _table(_part(register, "## 4. Combinations"), "First card")
    listed = {(_code(row["First card"]), _code(row["Second card"])) for row in rows}
    expected = {
        (companion, card.id)
        for card in cards.values()
        if (companion := _companion(card, cards)) is not None
    }
    assert listed == expected
    assert f"{_number(len(expected))} evals work on the replies" in register


def _number(value: int) -> str:
    words = ("Zero", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine", "Ten")
    return words[value] if value < len(words) else str(value)
