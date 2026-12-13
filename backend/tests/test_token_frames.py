"""The token records of a run are JSON lines in zstd frames (audit E-02).

They are nearly all the bytes of a run, so they are stored compressed. What a
file of plain lines promised must still hold: an append is one write that is
read whole or not at all, a cut last write is forgiven, damage anywhere else
is skipped and said, and a run made before the frames is read as it was.
"""

from __future__ import annotations

import io
import json
import logging
import random
from pathlib import Path
from typing import Any

import pytest
import zstandard

from qr_llm_evals.store import frames
from qr_llm_evals.store.frames import (
    FRAME_MAGIC,
    append_frame,
    encode_frame,
    has_token_rows,
    iter_framed_rows,
    iter_frames,
    iter_token_rows,
)
from qr_llm_evals.store.paths import TOKEN_FRAMES_NAME, TOKEN_ROWS_NAME


def _rows(ref: str, n: int, seed: int = 0) -> list[dict[str, Any]]:
    """Token rows as a run writes them: floats of full precision, few keys without a value."""
    rng = random.Random(f"{ref}/{seed}")
    out = []
    for index in range(n):
        lo = rng.random() * 0.6
        out.append(
            {
                "sample_ref": ref,
                "token_index": index,
                "token_id": rng.randrange(150_000),
                "logprob": -rng.random() * 3,
                "rank_raw": rng.randrange(4),
                "p_post": rng.random(),
                "rank_post": rng.randrange(4),
                "n_candidates": rng.randrange(1, 40),
                "entropy_raw_top20": rng.random() * 2,
                "temperature": 1.0 + rng.random() * 0.3,
                "min_p": rng.random() * 0.05,
                "u": rng.random(),
                "cdf_lo": lo,
                "cdf_hi": lo + rng.random() * 0.4,
                "timestamp_ns": 1_797_000_000_000_000_000 + index * 70_000_000,
                "window": "unsupervised",
                "is_fallback": False,
                "entropy_device": "dragonfly-0",
                "choice_entropy": rng.random() * 2,
            }
        )
    return out


def _file(path: Path, sizes: list[int]) -> list[list[dict[str, Any]]]:
    """A file of one frame for each size; the rows of each frame."""
    written = [_rows(f"qrng/card/p{i}/0", n, seed=i) for i, n in enumerate(sizes)]
    for rows in written:
        assert append_frame(path, rows) == len(rows)
    return written


def _offsets(path: Path, written: list[list[dict[str, Any]]]) -> list[int]:
    """Where each frame begins: every append is the frame :func:`encode_frame` makes."""
    offsets, at = [], 0
    for rows in written:
        offsets.append(at)
        at += len(encode_frame(rows)[0])
    assert at == path.stat().st_size
    return offsets


@pytest.fixture(params=[(1 << 20, 1 << 15), (64, 16), (7, 3)], ids=["real", "small", "tiny"])
def read_sizes(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """The reader with its real read sizes, and with sizes far below a frame.

    Small sizes put a frame's end, the next frame's start and the four bytes of
    a frame start across reads, which the real sizes do only in a large file.
    """
    read, feed = request.param
    monkeypatch.setattr(frames, "_READ_BYTES", read)
    monkeypatch.setattr(frames, "_FEED_BYTES", feed)


def test_rows_come_back_as_written_and_an_append_is_one_frame(
    tmp_path: Path, read_sizes: None
) -> None:
    path = tmp_path / TOKEN_FRAMES_NAME
    written = _file(path, [6, 1, 40, 3])
    assert list(iter_framed_rows(path)) == [row for rows in written for row in rows]
    contents = list(iter_frames(path))
    assert len(contents) == 4
    assert [len(content.splitlines()) for content in contents] == [6, 1, 40, 3]
    assert append_frame(path, []) == 0 and len(list(iter_frames(path))) == 4


def test_any_zstd_reader_reads_the_file_as_json_lines(tmp_path: Path) -> None:
    """``zstd -dc tier0.jsonl.zst`` prints the lines: the file is frames and nothing else."""
    path = tmp_path / TOKEN_FRAMES_NAME
    written = _file(path, [5, 9])
    with (
        open(path, "rb") as fh,
        zstandard.ZstdDecompressor().stream_reader(fh, read_across_frames=True) as reader,
    ):
        text = io.TextIOWrapper(reader, encoding="utf-8").read()
    assert [json.loads(line) for line in text.splitlines()] == [r for rows in written for r in rows]
    assert path.read_bytes().startswith(FRAME_MAGIC)


def test_frames_take_a_fraction_of_the_bytes_of_plain_lines(tmp_path: Path) -> None:
    """Measured on the canary: 435 bytes a token as lines, 68 in frames."""
    path = tmp_path / TOKEN_FRAMES_NAME
    rows = _rows("qrng/card/p0/0", 2_000)
    append_frame(path, rows)
    plain = sum(len(json.dumps(row)) + 1 for row in rows)
    # Random floats compress worse than a model's, so the bound is far from the measured 6.4.
    assert path.stat().st_size * 3 < plain


def test_a_row_that_cannot_be_written_leaves_no_frame(tmp_path: Path) -> None:
    path = tmp_path / TOKEN_FRAMES_NAME
    rows = _rows("qrng/card/p0/0", 3)
    rows[2]["u"] = float("nan")
    with pytest.raises(ValueError, match="Out of range float"):
        append_frame(path, rows)
    assert not path.exists()


def test_a_cut_last_frame_is_forgiven_and_the_next_append_is_read(
    tmp_path: Path, read_sizes: None, caplog: pytest.LogCaptureFixture
) -> None:
    """A crash cut the write of the last reply. Its rows are gone, and no other row is."""
    path = tmp_path / TOKEN_FRAMES_NAME
    written = _file(path, [6, 4, 8])
    whole = path.read_bytes()
    cut_at = _offsets(path, written)[2]
    path.write_bytes(whole[: len(whole) - 25])

    unreadable: list[int] = []
    with caplog.at_level(logging.WARNING, logger="qr_llm_evals.store"):
        rows = list(iter_framed_rows(path, unreadable=unreadable))
    assert rows == written[0] + written[1]
    # Nothing follows it: it is being written, or was cut. Not damage.
    assert unreadable == [] and not caplog.records

    # The run is resumed and appends. The fragment stays in the file, the new
    # frame is read, and the fragment is now damage in the middle of the file.
    later = _rows("qrng/card/p9/0", 5, seed=9)
    append_frame(path, later)
    with caplog.at_level(logging.WARNING, logger="qr_llm_evals.store"):
        rows = list(iter_framed_rows(path, unreadable=unreadable))
    assert rows == written[0] + written[1] + later
    assert unreadable == [cut_at]
    assert [record.event for record in caplog.records] == ["store.damaged_frame"]  # type: ignore[attr-defined]


def test_a_damaged_frame_loses_its_own_rows_only_and_is_said_once(
    tmp_path: Path, read_sizes: None, caplog: pytest.LogCaptureFixture
) -> None:
    path = tmp_path / TOKEN_FRAMES_NAME
    written = _file(path, [6, 12, 4, 9])
    offsets = _offsets(path, written)
    raw = bytearray(path.read_bytes())
    raw[offsets[1] + 20] ^= 0xFF  # one byte inside the second frame
    path.write_bytes(bytes(raw))

    unreadable: list[int] = []
    with caplog.at_level(logging.WARNING, logger="qr_llm_evals.store"):
        first = list(iter_framed_rows(path, unreadable=unreadable))
        second = list(iter_framed_rows(path))
    assert first == second == written[0] + written[2] + written[3]
    assert unreadable == [offsets[1]]
    # Read twice, logged once.
    assert len(caplog.records) == 1 and str(offsets[1]) in caplog.records[0].getMessage()


def test_frame_start_bytes_inside_damage_do_not_hide_the_frames_after_it(
    tmp_path: Path, read_sizes: None
) -> None:
    """The reader looks for the next frame by its first four bytes. Bytes that only look
    like a frame start are tried, fail, and the search goes on."""
    path = tmp_path / TOKEN_FRAMES_NAME
    first, last = _rows("a/c/p0/0", 5), _rows("a/c/p1/0", 7, seed=1)
    append_frame(path, first)
    with open(path, "ab") as fh:
        fh.write(b"\x00garbage" + FRAME_MAGIC + b"not a frame" + FRAME_MAGIC[:3] + b"\x01\x02")
    append_frame(path, last)
    unreadable: list[int] = []
    assert list(iter_framed_rows(path, unreadable=unreadable)) == first + last
    assert unreadable == [len(encode_frame(first)[0])]


@pytest.mark.parametrize("seed", range(8))
def test_every_readable_frame_is_read_whatever_is_damaged(
    tmp_path: Path, seed: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Any mix of whole, damaged and cut frames: exactly the rows of the whole frames."""
    rng = random.Random(seed)
    monkeypatch.setattr(frames, "_READ_BYTES", rng.choice([5, 33, 257, 1 << 20]))
    monkeypatch.setattr(frames, "_FEED_BYTES", rng.choice([2, 19, 1 << 15]))
    path = tmp_path / TOKEN_FRAMES_NAME
    expected: list[dict[str, Any]] = []
    raw = b""
    for index in range(12):
        rows = _rows(f"a/c/p{index}/0", rng.randrange(1, 30), seed=seed)
        frame = bytearray(encode_frame(rows)[0])
        fate = rng.choice(["whole", "whole", "flipped", "cut"])
        if fate == "flipped":
            frame[rng.randrange(4, len(frame))] ^= 0x55
        elif fate == "cut":
            frame = frame[: rng.randrange(1, len(frame) - 1)]
        else:
            expected.extend(rows)
        raw += bytes(frame)
    path.write_bytes(raw)
    assert list(iter_framed_rows(path)) == expected


def test_a_run_with_plain_lines_and_frames_reads_both_in_order(tmp_path: Path) -> None:
    """A run begun before the frames and resumed after has its older rows as plain lines."""
    older, newer = _rows("a/c/p0/0", 4), _rows("a/c/p1/0", 3, seed=1)
    assert not has_token_rows(tmp_path) and list(iter_token_rows(tmp_path)) == []
    (tmp_path / TOKEN_ROWS_NAME).write_text(
        "".join(json.dumps(row) + "\n" for row in older), encoding="utf-8"
    )
    assert has_token_rows(tmp_path) and list(iter_token_rows(tmp_path)) == older
    append_frame(tmp_path / TOKEN_FRAMES_NAME, newer)
    assert list(iter_token_rows(tmp_path)) == older + newer
    (tmp_path / TOKEN_ROWS_NAME).unlink()
    assert has_token_rows(tmp_path) and list(iter_token_rows(tmp_path)) == newer


def test_a_missing_or_empty_file_has_no_rows(tmp_path: Path) -> None:
    path = tmp_path / TOKEN_FRAMES_NAME
    assert list(iter_frames(path)) == []
    path.write_bytes(b"")
    assert list(iter_frames(path)) == [] and not has_token_rows(tmp_path)
    path.write_bytes(b"this was never a frame")
    unreadable: list[int] = []
    assert list(iter_framed_rows(path, unreadable=unreadable)) == [] and unreadable == []
