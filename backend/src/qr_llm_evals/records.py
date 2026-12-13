"""The stored form of a record: the one place an empty field is left out.

A root module: it imports nothing of the harness, so every layer may import it
(``backend/tests/test_layering.py``).

A record class may name fields that are left out of what is stored while they
are empty (``OMIT_WHEN_EMPTY`` on the class). That is how a field added later
leaves the files, and the printed documents, of records that do not use it as
they were. :func:`stored_form` applies the rule to a record and to every record
inside it. It is what a file of the run folder holds (``store.artifacts.dump_row``)
and what a pre-registration prints of a readiness report.

``model_dump()`` is the other form: every field, empty or not. The API answers
with it, so a client sees ``null`` or ``[]`` where a file has no key.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel


def is_empty(value: Any) -> bool:
    """``None``, an empty list or an empty mapping: what ``OMIT_WHEN_EMPTY`` leaves out."""
    return value is None or value == [] or value == {}


def stored_form(record: BaseModel) -> dict[str, Any]:
    """The JSON form of ``record`` without the empty fields its classes leave out."""
    data = record.model_dump(mode="json")
    _omit_empty(record, data)
    return data


def _omit_empty(model: BaseModel, data: dict[str, Any]) -> None:
    """Drop the empty ``OMIT_WHEN_EMPTY`` fields of ``model`` and of the records inside it."""
    for key in getattr(type(model), "OMIT_WHEN_EMPTY", ()):
        if key in data and is_empty(data[key]):
            del data[key]
    for name in type(model).model_fields:
        if name not in data:
            continue
        value, dumped = getattr(model, name), data[name]
        if isinstance(value, BaseModel) and isinstance(dumped, dict):
            _omit_empty(value, dumped)
        elif isinstance(value, list | tuple) and isinstance(dumped, list):
            for item, item_dumped in zip(value, dumped, strict=False):
                if isinstance(item, BaseModel) and isinstance(item_dumped, dict):
                    _omit_empty(item, item_dumped)
        elif isinstance(value, dict) and isinstance(dumped, dict):
            for item_key, item in value.items():
                item_dumped = dumped.get(str(item_key))
                if isinstance(item, BaseModel) and isinstance(item_dumped, dict):
                    _omit_empty(item, item_dumped)


__all__ = ["is_empty", "stored_form"]
