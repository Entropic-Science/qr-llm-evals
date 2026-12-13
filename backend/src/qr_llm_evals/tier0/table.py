"""Token records as columns: what an analysis holds in memory (audit E-01).

A run has one :class:`~qr_llm_evals.tier0.schema.Tier0Record` for each token
of each reply, and a study has tens of millions. As Python objects they take
600 bytes and more each, which is more memory than the server has for a full
study. A :class:`TokenTable` holds the same records as one numpy array for
each field, about 130 bytes a token, and the measurements in
:mod:`~qr_llm_evals.tier0.endpoints` read those arrays.

What a table promises:

* **Nothing is lost.** Every field of a record has a column, and
  :meth:`TokenTable.records` gives the records back, equal to the ones that
  went in. A field that no record of a table sets has no array at all.
* **A missing value stays missing.** ``NaN`` in a column of floats, ``-1`` in
  a column of whole numbers, of text codes or of yes/no values. No record can
  hold either as a value: the stored rows refuse ``NaN`` and every whole
  number of a record is zero or more.
* **Order is kept.** Rows are in the order the records were added. The
  statistics sum floats, and a float sum depends on the order of its terms, so
  a table that kept another order would move the last digit of a result.
* **A table is not changed after it is built.** A slice shares the arrays of
  the table it was cut from, so cutting a table by eval costs no memory, and
  :meth:`TokenTable.concat` of slices that lie side by side in one table gives
  a view of that table instead of a copy.

A table is also a sequence of records (``len``, a loop, an index), so code
that was written for a list of records reads it unchanged. A loop builds the
records one at a time and is for a few rows, not for a run.

Layer 1, numpy only.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Iterator, Sequence
from collections.abc import Set as AbstractSet
from typing import Any, Literal, cast, overload

import numpy as np
from numpy.typing import NDArray

from qr_llm_evals.tier0.schema import Tier0Record

Kind = Literal["float", "int", "text", "flag", "object"]

#: How each field of a record is held. A test compares the keys with the record's fields.
COLUMN_KINDS: dict[str, Kind] = {
    "sample_ref": "text",
    "token_index": "int",  # nosec B105 - a field name, not a credential
    "token_id": "int",  # nosec B105 - a field name, not a credential
    "logprob": "float",
    "rank_raw": "int",
    "p_post": "float",
    "rank_post": "int",
    "n_candidates": "int",
    "entropy_post": "float",
    "entropy_raw_top20": "float",
    "temperature": "float",
    "min_p": "float",
    "u": "float",
    "cdf_lo": "float",
    "cdf_hi": "float",
    "top_entries": "object",
    "timestamp_ns": "int",
    "session_id": "text",
    "window": "text",
    "entropy_source_used": "text",
    "is_fallback": "flag",
    "entropy_device": "text",
    "conditioning": "text",
    "keying": "text",
    "sample_mean": "float",
    "ref_kind": "text",
    "ref_applied": "text",
    "ref_mean": "float",
    "ref_se": "float",
    "z_frozen": "float",
    "z_sliding": "float",
    "ref_fingerprint": "text",
    "ref_window": "int",
    "ref_fill": "int",
    "choice_entropy": "float",
}
#: The key of a record: always a column, whatever columns a caller asks for.
SAMPLE = "sample_ref"
#: Records converted at a time while a table is built.
_CHUNK = 1 << 13
_INT32_MAX = np.iinfo(np.int32).max


def _missing(kind: Kind, n: int) -> NDArray[Any]:
    """``n`` missing values of a column of ``kind``."""
    if kind == "float":
        return np.full(n, np.nan, dtype=np.float64)
    if kind == "object":
        return np.full(n, None, dtype=object)
    return np.full(n, -1, dtype=np.int8 if kind == "flag" else np.int32)


def _narrow(column: NDArray[Any]) -> NDArray[Any]:
    """A column of whole numbers in 32 bits when every value fits."""
    if column.dtype == np.int64 and (column.size == 0 or int(column.max()) <= _INT32_MAX):
        return column.astype(np.int32)
    return column


class TokenTable(Sequence[Tier0Record]):
    """The token records of some replies, one array for each field. See the module."""

    __slots__ = ("_columns", "_grouped", "_labels", "_n", "_parent", "_start")

    def __init__(
        self,
        n: int,
        columns: dict[str, NDArray[Any]],
        labels: dict[str, tuple[str, ...]],
        *,
        parent: TokenTable | None = None,
        start: int = 0,
    ) -> None:
        self._n = n
        self._columns = columns
        self._labels = labels
        #: The table this one is a slice of, and where it begins there.
        self._parent = parent
        self._start = start
        self._grouped: tuple[TokenTable, list[str], NDArray[np.int64]] | None = None

    # -- building ----------------------------------------------------------

    @classmethod
    def empty(cls) -> TokenTable:
        return cls(0, {}, {})

    @classmethod
    def from_records(cls, records: Iterable[Tier0Record]) -> TokenTable:
        builder = TokenTableBuilder()
        for record in records:
            builder.add(record)
        return builder.build()

    @classmethod
    def concat(
        cls, tables: Sequence[TokenTable], columns: Collection[str] | None = None
    ) -> TokenTable:
        """The rows of ``tables``, one table after the other.

        ``columns`` names the fields to keep (the sample key is always kept);
        a measurement that reads three fields of a pooled table need not copy
        thirty. Slices that lie side by side in one table, in this order, are
        returned as a view of that table: nothing is copied.
        """
        tables = [table for table in tables if len(table)]
        if not tables:
            return cls.empty()
        if len(tables) == 1 and columns is None:
            return tables[0]
        if columns is None:
            view = _adjacent(tables)
            if view is not None:
                return view
        names = [
            name
            for name in COLUMN_KINDS
            if (columns is None or name == SAMPLE or name in columns)
            and any(name in table._columns for table in tables)
        ]
        merged: dict[str, NDArray[Any]] = {}
        labels: dict[str, tuple[str, ...]] = {}
        for name in names:
            if COLUMN_KINDS[name] == "text":
                merged[name], labels[name] = _concat_text(tables, name)
            else:
                merged[name] = _narrow(np.concatenate([table.column(name) for table in tables]))
        return cls(sum(len(table) for table in tables), merged, labels)

    # -- reading columns ---------------------------------------------------

    def column(self, name: str) -> NDArray[Any]:
        """The array of a field; all missing when no record of the table sets the field.

        Floats with ``NaN`` for a missing value; whole numbers, text codes
        (:meth:`labels`) and yes/no values with ``-1``.
        """
        found = self._columns.get(name)
        return _missing(COLUMN_KINDS[name], self._n) if found is None else found

    def present(self, name: str) -> NDArray[np.bool_]:
        """Which rows have a value for the field."""
        found = self._columns.get(name)
        if found is None:
            return np.zeros(self._n, dtype=np.bool_)
        kind = COLUMN_KINDS[name]
        if kind == "float":
            return cast(NDArray[np.bool_], ~np.isnan(found))
        if kind == "object":
            return np.fromiter((value is not None for value in found), np.bool_, self._n)
        return found >= 0

    def labels(self, name: str) -> tuple[str, ...]:
        """The texts a column of text codes stands for: code ``i`` is ``labels[i]``.

        A slice keeps the labels of its table, so a label may have no row here.
        """
        return self._labels.get(name, ())

    def texts(self, name: str) -> list[str | None]:
        """The values of a text field, row by row. For a few rows, not for a run."""
        labels = self.labels(name)
        return [None if code < 0 else labels[code] for code in self.column(name).tolist()]

    @property
    def nbytes(self) -> int:
        """The bytes the arrays hold. The lists of ``top_entries`` are not counted."""
        return sum(int(column.nbytes) for column in self._columns.values())

    # -- samples -----------------------------------------------------------

    def sample_refs(self, rows: NDArray[np.bool_] | None = None) -> list[str]:
        """The samples that have a row (among ``rows``), in the order they first appear."""
        codes = self.column(SAMPLE)
        if rows is not None:
            codes = codes[rows]
        found, first = np.unique(codes, return_index=True)
        labels = self.labels(SAMPLE)
        return [labels[code] for code in found[np.argsort(first, kind="stable")].tolist()]

    def sample_count(self, rows: NDArray[np.bool_] | None = None) -> int:
        """How many samples have a row (among ``rows``)."""
        codes = self.column(SAMPLE)
        return int(np.unique(codes if rows is None else codes[rows]).size)

    def grouped(self) -> tuple[TokenTable, list[str], NDArray[np.int64]]:
        """The table with each sample's rows together, in token order.

        Returns ``(table, refs, bounds)``: sample ``i`` is ``refs[i]`` and its
        rows are ``bounds[i]`` to ``bounds[i + 1]`` of ``table``. The samples
        are in the order they first appear, and rows with the same token index
        keep their order: what grouping a list of records by sample and
        sorting each group gives. A table that is in that order already, as a
        stored run is, is returned as it is.
        """
        if self._grouped is None:
            self._grouped = self._group()
        return self._grouped

    def _group(self) -> tuple[TokenTable, list[str], NDArray[np.int64]]:
        if not self._n:
            return self, [], np.zeros(1, dtype=np.int64)
        codes = self.column(SAMPLE)
        index = self.column("token_index")
        found, first, inverse = np.unique(codes, return_index=True, return_inverse=True)
        # The place of each row's sample among the samples, by first appearance.
        rank = np.empty(found.size, dtype=np.int64)
        rank[np.argsort(first, kind="stable")] = np.arange(found.size)
        place = rank[inverse]
        step_sample = np.diff(place)
        in_order = bool(np.all((step_sample > 0) | ((step_sample == 0) & (np.diff(index) >= 0))))
        table = self
        if not in_order:
            order = np.lexsort((index, place))  # stable: equal keys keep their order
            table, place = self.select(order), place[order]
        starts = np.flatnonzero(np.diff(place)) + 1
        bounds = np.concatenate(([0], starts, [self._n])).astype(np.int64)
        labels = self.labels(SAMPLE)
        refs = [labels[code] for code in table.column(SAMPLE)[bounds[:-1]].tolist()]
        return table, refs, bounds

    # -- cutting -----------------------------------------------------------

    def select(self, rows: NDArray[Any]) -> TokenTable:
        """The rows a mask keeps, or the rows of an index array in its order.

        A mask that keeps every row returns the table itself.
        """
        if rows.dtype == np.bool_ and bool(rows.all()):
            return self
        columns = {name: column[rows] for name, column in self._columns.items()}
        n = int(rows.sum()) if rows.dtype == np.bool_ else int(rows.size)
        return TokenTable(n, columns, self._labels)

    def without(self, refs: AbstractSet[str]) -> TokenTable:
        """The table without the samples in ``refs``; itself when it has none of them."""
        labels = self.labels(SAMPLE)
        dropped = [code for code, label in enumerate(labels) if label in refs]
        if not dropped:
            return self
        return self.select(~np.isin(self.column(SAMPLE), dropped))

    # -- a sequence of records ---------------------------------------------

    def __len__(self) -> int:
        return self._n

    def __bool__(self) -> bool:
        return self._n > 0

    @overload
    def __getitem__(self, item: int) -> Tier0Record: ...
    @overload
    def __getitem__(self, item: slice) -> TokenTable: ...
    def __getitem__(self, item: int | slice) -> Tier0Record | TokenTable:
        if isinstance(item, slice):
            start, stop, step = item.indices(self._n)
            if step != 1:
                return self.select(np.arange(start, stop, step))
            stop = max(stop, start)
            if (start, stop) == (0, self._n):
                return self
            columns = {name: column[start:stop] for name, column in self._columns.items()}
            root = self if self._parent is None else self._parent
            return TokenTable(
                stop - start, columns, self._labels, parent=root, start=self._start + start
            )
        if not -self._n <= item < self._n:
            raise IndexError("row index out of range")
        row = item % self._n
        return next(self[row : row + 1].records())

    def __iter__(self) -> Iterator[Tier0Record]:
        return self.records()

    def records(self) -> Iterator[Tier0Record]:
        """The records of the table, row by row, equal to the ones it was built from."""
        names = list(self._columns)
        for start in range(0, self._n, _CHUNK):
            stop = min(start + _CHUNK, self._n)
            values: dict[str, list[Any]] = {}
            for name in names:
                kind = COLUMN_KINDS[name]
                raw = self._columns[name][start:stop].tolist()
                if kind == "float":
                    values[name] = [None if value != value else value for value in raw]
                elif kind == "int":
                    values[name] = [None if value < 0 else value for value in raw]
                elif kind == "flag":
                    values[name] = [None if value < 0 else bool(value) for value in raw]
                elif kind == "text":
                    labels = self._labels[name]
                    values[name] = [None if code < 0 else labels[code] for code in raw]
                else:
                    values[name] = raw
            for row in range(stop - start):
                yield Tier0Record.model_validate(
                    {
                        name: column[row]
                        for name, column in values.items()
                        if column[row] is not None
                    }
                )


def _adjacent(tables: Sequence[TokenTable]) -> TokenTable | None:
    """The slice of their common table that ``tables`` cover, when they lie side by side."""
    parent = tables[0]._parent
    if parent is None:
        return None
    at = tables[0]._start
    for table in tables:
        if table._parent is not parent or table._start != at:
            return None
        at += len(table)
    return parent[tables[0]._start : at]


def _concat_text(
    tables: Sequence[TokenTable], name: str
) -> tuple[NDArray[np.int32], tuple[str, ...]]:
    """One column of text codes over the labels of all the tables."""
    codes_of: dict[str, int] = {}
    parts: list[NDArray[np.int32]] = []
    for table in tables:
        labels = table.labels(name)
        column = table.column(name)
        # One entry more than there are labels: the code -1 reads it, and it is -1.
        mapping = np.full(len(labels) + 1, -1, dtype=np.int32)
        seen, where = np.unique(column, return_index=True)
        for code in seen[np.argsort(where, kind="stable")].tolist():
            if code >= 0:
                mapping[code] = codes_of.setdefault(labels[code], len(codes_of))
        parts.append(mapping[column])
    return np.concatenate(parts), tuple(codes_of)


class TokenTableBuilder:
    """Builds a :class:`TokenTable` from records, a chunk at a time.

    The records of a chunk are turned into arrays and dropped, so building a
    table of millions of records never holds more than one chunk of them.
    """

    def __init__(self) -> None:
        self._pending: list[Tier0Record] = []
        self._chunks: dict[str, list[tuple[int, NDArray[Any]]]] = {}
        self._codes: dict[str, dict[str, int]] = {
            name: {} for name, kind in COLUMN_KINDS.items() if kind == "text"
        }
        self._sizes: list[int] = []
        self._n = 0

    def __len__(self) -> int:
        """Records added so far."""
        return self._n

    def add(self, record: Tier0Record) -> None:
        self._pending.append(record)
        self._n += 1
        if len(self._pending) >= _CHUNK:
            self._flush()

    def _flush(self) -> None:
        if not self._pending:
            return
        rows = [record.__dict__ for record in self._pending]
        at = len(self._sizes)
        for name, kind in COLUMN_KINDS.items():
            values = [row[name] for row in rows]
            if all(value is None for value in values):
                continue
            column: NDArray[Any]
            if kind == "float":
                column = np.array(
                    [np.nan if value is None else value for value in values], dtype=np.float64
                )
            elif kind == "int":
                column = _narrow(
                    np.array([-1 if value is None else value for value in values], dtype=np.int64)
                )
            elif kind == "flag":
                column = np.array(
                    [-1 if value is None else int(value) for value in values], dtype=np.int8
                )
            elif kind == "text":
                codes = self._codes[name]
                column = np.array(
                    [
                        -1 if value is None else codes.setdefault(value, len(codes))
                        for value in values
                    ],
                    dtype=np.int32,
                )
            else:
                column = np.empty(len(values), dtype=object)
                for row, value in enumerate(values):
                    column[row] = value
            self._chunks.setdefault(name, []).append((at, column))
        self._sizes.append(len(rows))
        self._pending = []

    def build(self) -> TokenTable:
        """The table of every record added. The builder is not used after it."""
        self._flush()
        columns: dict[str, NDArray[Any]] = {}
        for name, chunks in self._chunks.items():
            have = dict(chunks)
            columns[name] = np.concatenate(
                [
                    have[at] if at in have else _missing(COLUMN_KINDS[name], size)
                    for at, size in enumerate(self._sizes)
                ]
            )
            chunks.clear()
        labels = {name: tuple(codes) for name, codes in self._codes.items() if name in columns}
        return TokenTable(self._n, columns, labels)


def as_table(records: TokenTable | Iterable[Tier0Record]) -> TokenTable:
    """``records`` as a table: itself when it is one, built from the records otherwise."""
    if isinstance(records, TokenTable):
        return records
    return TokenTable.from_records(records)


__all__ = ["COLUMN_KINDS", "SAMPLE", "TokenTable", "TokenTableBuilder", "as_table"]
