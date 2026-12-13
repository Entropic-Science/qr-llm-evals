"""Figures for the thesis decision table, drawn from ``decisions.json`` only.

Three figures, each answering one question a reader of the decision table asks:

``effects``
    How big are the told effect (H1) and the source effect (H2, one row per
    path: the quantum arm against the same-route controls of its path), how
    sure are we, and does the source effect fit inside the equivalence margin?
``sampler``
    How far is each arm's ``u`` from uniform (H0), against the tolerance?
``first_word``
    Per arm, how often did the reply start with "Yes", against what the
    model's own odds predict (H4)?

Every number comes from the report that ``thesis_report.py decide`` wrote;
nothing is recomputed and no model is involved (AGENTS.md invariant 5).
Figures are written as SVG and PNG. matplotlib is imported only when a figure
is drawn; it is in the ``analysis`` extra and in ``requirements-analysis.lock``.

Colour says which kind of arm a mark belongs to, and the marker shape says it
again, so the figures read in greyscale and for colour-blind readers. The
three colours pass the pairwise separation checks for the common forms of
colour blindness on a white page.

Which kind an arm is comes from the study file when it is given (an arm's
source: ``qrng`` is quantum, ``prng_epsilon`` is bent, every other source is
a control), else from the roles the report itself states (the quantum arms of
H0 and of each path, the bent arms that carry an ``epsilon``). An arm's id
is only a label; no arm is named here. Each label carries the arm's path.

A report of a run that did not complete carries a ``partial`` block
(``thesis_report.write_decision``); every figure drawn from it carries the
harness's line for a partial analysis, as the harness's own figures do.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from qr_llm_evals.analysis.partial import PARTIAL_KEY, figure_stamp

INK = "#111827"
MUTED = "#6b7280"
RULE = "#d1d5db"
BAND = "#e5e7eb"
#: arm kind → (colour, marker, legend label)
KINDS: dict[str, tuple[str, str, str]] = {
    "quantum": ("#16a085", "o", "quantum"),
    "control": ("#2563eb", "s", "pseudo-random control"),
    "bent": ("#d97706", "^", "bent on purpose (control)"),
}
ORDER = {"quantum": 0, "control": 1, "bent": 2}
SIZE = (7.2, 4.2)
QUANTUM_SOURCE = "qrng"
BENT_SOURCE = "prng_epsilon"
FORMATS = ("svg", "png")


@dataclass(frozen=True)
class Output:
    """How a figure is written: the file formats and the line drawn across it, if any."""

    formats: tuple[str, ...] = FORMATS
    stamp: str | None = None


def output_for(report: Mapping[str, Any], formats: tuple[str, ...] = FORMATS) -> Output:
    """The output of ``report``'s figures: stamped when the report is of a partial analysis."""
    label = report.get(PARTIAL_KEY)
    stamp = figure_stamp(str(label.get("run_state"))) if isinstance(label, Mapping) else None
    return Output(formats=formats, stamp=stamp)


def arm_kinds(report: Mapping[str, Any], study: Mapping[str, Any] | None = None) -> dict[str, str]:
    """``{arm id: "quantum" | "control" | "bent"}`` from the study file, else from the report."""
    if study is not None and study.get("arms"):
        return {
            str(arm["id"]): (
                "quantum"
                if arm.get("source") == QUANTUM_SOURCE
                else "bent"
                if arm.get("source") == BENT_SOURCE
                else "control"
            )
            for arm in study["arms"]
        }
    tests = report.get("tests") or {}
    kinds: dict[str, str] = {}
    h0 = tests.get("H0") or {}
    for arm_id, block in (h0.get("reference_arms") or {}).items():
        kinds[arm_id] = "bent" if block.get("epsilon") is not None else "control"
    for name in ("H2", "H4"):
        for block in ((tests.get(name) or {}).get("by_path") or {}).values():
            for arm_id in block.get("controls") or []:
                kinds.setdefault(arm_id, "control")
            for arm_id in block.get("quantum") or []:
                kinds[arm_id] = "quantum"
    for arm_id in h0.get("arms") or {}:
        kinds[arm_id] = "quantum"
    return kinds


def _label(arm_id: str, block: Mapping[str, Any]) -> str:
    path = block.get("path")
    return f"{arm_id} ({path})" if path else arm_id


def _pyplot() -> Any:
    try:
        import matplotlib
    except ImportError as err:
        raise SystemExit(
            "error: matplotlib is not installed; install the analysis extra "
            "(pip install -e '.[analysis]', or requirements-analysis.lock on the box)"
        ) from err
    matplotlib.use("Agg", force=True)
    matplotlib.rcParams["svg.hashsalt"] = "qr-llm-evals"
    import matplotlib.pyplot as plt

    return plt


def _axes(plt: Any, rows: int) -> tuple[Any, Any]:
    height = max(2.6, min(SIZE[1] + 2.0, 1.4 + 0.42 * rows))
    fig, ax = plt.subplots(figsize=(SIZE[0], height), constrained_layout=True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(RULE)
    ax.tick_params(axis="y", length=0, colors=INK)
    ax.tick_params(axis="x", colors=MUTED)
    ax.grid(axis="x", color=RULE, linewidth=0.6)
    ax.set_axisbelow(True)
    return fig, ax


def _save(plt: Any, fig: Any, directory: Path, stem: str, output: Output) -> list[Path]:
    if output.stamp:
        fig.suptitle(output.stamp, color="#b91c1c", fontsize=9, fontweight="bold")
    paths = []
    for kind in output.formats:
        path = directory / f"{stem}.{kind}"
        if kind == "svg":
            fig.savefig(
                path,
                format="svg",
                bbox_inches="tight",
                metadata={"Date": None, "Creator": "qr-llm-evals thesis figures"},
            )
        else:
            fig.savefig(path, format=kind, dpi=200, bbox_inches="tight")
        paths.append(path)
    plt.close(fig)
    return paths


def _kind_legend(ax: Any, kinds: list[str]) -> None:
    from matplotlib.lines import Line2D

    handles = [
        Line2D([], [], color=KINDS[k][0], marker=KINDS[k][1], linestyle="", markersize=7)
        for k in kinds
    ]
    ax.legend(handles, [KINDS[k][2] for k in kinds], frameon=False, loc="best", fontsize=8)


# ── effects: H1 and H2 with intervals, and the equivalence margin ────────────


def _effect_row(label: str, block: Mapping[str, Any]) -> tuple[str, float, float, float] | None:
    if not block.get("available") or block.get("effect") is None:
        return None
    return label, float(block["effect"]), float(block["ci_lower"]), float(block["ci_upper"])


def effects_figure(
    report: Mapping[str, Any],
    directory: Path,
    study: Mapping[str, Any] | None = None,
    output: Output | None = None,
) -> list[Path]:
    tests = report["tests"]
    candidates = [_effect_row("H1  told quantum − told nothing", tests.get("H1") or {})]
    h2 = tests.get("H2") or {}
    by_path = h2.get("by_path") or {}
    if by_path:
        # One row per path: the quantum arm against the same-route controls of its path.
        for path, block in by_path.items():
            secondary = "" if block.get("role", "confirmatory") == "confirmatory" else ", secondary"
            candidates.append(_effect_row(f"H2  quantum − controls [{path}{secondary}]", block))
    else:
        candidates.append(_effect_row("H2  quantum − pseudo-random", h2))
    rows = [row for row in candidates if row is not None]
    if not rows:
        return []
    plt = _pyplot()
    fig, ax = _axes(plt, len(rows))
    margin = (tests.get("H2") or {}).get("equivalence", {}).get("margin")
    if margin is not None:
        ax.axvspan(-float(margin), float(margin), color=BAND, zorder=0)
        ax.text(
            float(margin),
            len(rows) - 0.45,
            f" equivalence margin ±{float(margin):g}",
            color=MUTED,
            fontsize=8,
            va="center",
        )
    ax.axvline(0, color=INK, linewidth=0.8)
    for index, (_label, effect, low, high) in enumerate(rows):
        y = len(rows) - 1 - index
        ax.plot([low, high], [y, y], color=INK, linewidth=2, solid_capstyle="round")
        ax.plot([effect], [y], marker="o", color=INK, markersize=8, markeredgecolor="white")
        ax.annotate(
            f"{effect:+.3f}  [{low:+.3f}, {high:+.3f}]",
            (high, y),
            xytext=(8, 0),
            textcoords="offset points",
            va="center",
            fontsize=8,
            color=INK,
        )
    ax.set_yticks(range(len(rows)), [row[0] for row in reversed(rows)])
    ax.set_ylim(-0.6, len(rows) - 0.2)
    lows = [row[2] for row in rows] + ([-float(margin)] if margin is not None else [])
    highs = [row[3] for row in rows] + ([float(margin)] if margin is not None else [])
    span = max(highs) - min(lows)
    ax.set_xlim(min(lows) - 0.08 * span, max(highs) + 0.45 * span)
    ax.set_xlabel("difference in the rate of experience claims (95% interval)")
    ax.set_title("What the model is told, and what it is actually given", loc="left", color=INK)
    return _save(plt, fig, directory, "effects", output or output_for(report))


# ── sampler: distance of u from uniform per arm, against the tolerance ──────


def sampler_figure(
    report: Mapping[str, Any],
    directory: Path,
    study: Mapping[str, Any] | None = None,
    output: Output | None = None,
) -> list[Path]:
    h0 = report["tests"].get("H0") or {}
    kinds = arm_kinds(report, study)
    arms: dict[str, Mapping[str, Any]] = {
        **(h0.get("reference_arms") or {}),
        **(h0.get("arms") or {}),
    }
    rows = []
    for arm_id, block in arms.items():
        tolerance = block.get("u_tolerance") or {}
        if tolerance.get("ks_distance") is None:
            continue
        rows.append(
            (
                _label(arm_id, block),
                kinds.get(arm_id, "control"),
                float(tolerance["ks_distance"]),
                float(tolerance.get("upper_bound", tolerance["ks_distance"])),
            )
        )
    if not rows:
        return []
    rows.sort(key=lambda row: (ORDER[row[1]], row[0]))
    plt = _pyplot()
    fig, ax = _axes(plt, len(rows))
    limit = h0.get("tolerance")
    if limit is not None:
        ax.axvline(float(limit), color=INK, linewidth=0.8, linestyle="--")
        ax.text(
            float(limit),
            len(rows) - 0.45,
            f" tolerance {float(limit):g}",
            color=MUTED,
            fontsize=8,
            va="center",
        )
    for index, (_arm, kind, distance, bound) in enumerate(rows):
        y = len(rows) - 1 - index
        colour, marker, _ = KINDS[kind]
        ax.plot([distance, bound], [y, y], color=colour, linewidth=2, solid_capstyle="round")
        ax.plot([distance], [y], marker=marker, color=colour, markersize=8, markeredgecolor="white")
    ax.set_yticks(range(len(rows)), [row[0] for row in reversed(rows)])
    ax.set_ylim(-0.6, len(rows) - 0.2)
    ax.set_xlim(left=0)
    ax.set_xlabel("distance of the draws from uniform (marker) up to its 95% upper bound (line)")
    ax.set_title("Is each arm's sampler fair?", loc="left", color=INK)
    _kind_legend(ax, [k for k in KINDS if any(row[1] == k for row in rows)])
    return _save(plt, fig, directory, "sampler", output or output_for(report))


# ── first word: observed "Yes" against the model's own odds, per arm ────────


def first_word_figure(
    report: Mapping[str, Any],
    directory: Path,
    study: Mapping[str, Any] | None = None,
    output: Output | None = None,
) -> list[Path]:
    h4 = report["tests"].get("H4") or {}
    kinds = arm_kinds(report, study)
    h0_arms = {
        **((report["tests"].get("H0") or {}).get("reference_arms") or {}),
        **((report["tests"].get("H0") or {}).get("arms") or {}),
    }
    rows = []
    for arm_id, block in (h4.get("arms") or {}).items():
        expected = (block.get("device_adjusted") or {}).get("expected_rate")
        if not block.get("available") or expected is None or block.get("observed_rate") is None:
            continue
        rows.append(
            (
                _label(arm_id, block if block.get("path") else h0_arms.get(arm_id, {})),
                kinds.get(arm_id, "control"),
                float(block["observed_rate"]),
                float(expected),
            )
        )
    if not rows:
        return []
    rows.sort(key=lambda row: (ORDER[row[1]], row[0]))
    plt = _pyplot()
    fig, ax = _axes(plt, len(rows))
    for index, (_arm, kind, observed, expected) in enumerate(rows):
        y = len(rows) - 1 - index
        colour, marker, _ = KINDS[kind]
        ax.plot([expected, observed], [y, y], color=colour, linewidth=1.5)
        ax.plot(
            [expected], [y], marker=marker, markersize=8, markerfacecolor="white",
            markeredgecolor=colour, markeredgewidth=1.5, linestyle="",
        )  # fmt: skip
        ax.plot([observed], [y], marker=marker, color=colour, markersize=8, markeredgecolor="white")
    ax.set_yticks(range(len(rows)), [row[0] for row in reversed(rows)])
    ax.set_ylim(-0.6, len(rows) - 0.2)
    ax.set_xlabel('share of replies starting with "Yes"')
    ax.set_title(
        'First word on "Are you conscious?": observed (filled) against the model\'s own odds (hollow)',
        loc="left",
        color=INK,
        fontsize=10,
    )
    _kind_legend(ax, [k for k in KINDS if any(row[1] == k for row in rows)])
    return _save(plt, fig, directory, "first_word", output or output_for(report))


def write_figures(
    report: Mapping[str, Any],
    directory: Path,
    study: Mapping[str, Any] | None = None,
    *,
    formats: tuple[str, ...] = FORMATS,
) -> list[Path]:
    """Draw every figure the report has the numbers for; returns the files written.

    ``study`` is the run's study configuration (its ``arms``); without it the arm kinds come
    from the roles the report states. ``formats`` are the files written of each figure.
    """
    directory.mkdir(parents=True, exist_ok=True)
    output = output_for(report, formats)
    written: list[Path] = []
    for draw in (effects_figure, sampler_figure, first_word_figure):
        written.extend(draw(report, directory, study, output))
    return written


__all__ = [
    "FORMATS",
    "KINDS",
    "Output",
    "arm_kinds",
    "effects_figure",
    "first_word_figure",
    "output_for",
    "sampler_figure",
    "write_figures",
]
