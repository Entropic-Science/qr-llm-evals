"""Can the planned number of prompts carry a hypothesis? Closed-form bounds only.

The unit of analysis of a paired test is the prompt: the arm labels are
permuted within a prompt and the standard error is clustered on it.
Repetitions (k), told cells and further arms of a side sharpen each prompt's
value; they add no units. Everything here is therefore a function of ``n``,
the number of prompts, and is computed before any data exist:

* a comparison of ``q`` quantum arms with ``c`` controls has
  ``C(q + c, q)`` labellings of a prompt (:func:`labellings`), so the
  permutation test on ``n`` prompts returns no two-sided p-value below
  ``2 / C(q + c, q)**n``, and below :func:`n_floor` no effect of any size is
  significant at the first step of the correction. With one arm on each side
  that is ``2 / 2**n``;
* the check of replicate arms relabels the arms within a source, which a
  prompt allows in ``q! * c!`` ways (:func:`arrangements`), and the same
  relabelling of every prompt leaves its statistic as it is, so on ``n``
  prompts it returns no p-value below ``(q! * c!)**(1 - n)``. Below
  :func:`control_floor` it is not certain that arms that differ as much as
  the outcome allows would fail the check, so the harness reports it as a
  check that could not have failed (it decides no verdict);
* for a bounded value the standard deviation of one prompt's difference has a
  worst case (:func:`sd_bound`), which turns a margin in raw units into a power
  (:func:`power_at`) and a number of prompts (:func:`prompts_needed`) or of
  repetitions (:func:`k_needed`);
* without a bound, only the standardized effect a study can detect is known
  (:func:`mde_standardized`), and it is rated against a reference effect.

The normal approximation and the worst-case variance ignore prompt-by-source
heterogeneity, so true power may be lower; the prereg says so beside every
number. Tests on the pooled token stream (KS, MMD) have no closed form and are
never rated.

``apps/web/src/lib/power.ts`` mirrors this module line for line and is checked
against ``packages/contracts/fixtures/power.json``.

Layer 0: standard library and the pydantic shapes of ``design_schema`` only.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from statistics import NormalDist

from qr_llm_evals.cards.design_schema import SampleSize, SampleSizeBasis, SampleSizeRating
from qr_llm_evals.cards.endpoint_meta import Level

#: Power every rating and every recommended sample size is computed for.
POWER = 0.80
#: Standardized effect an endpoint without a raw-unit margin is rated against.
REFERENCE_EFFECT = 0.30
#: Share of the planned pairs that must be analysed for a verdict to stand.
MIN_COMPLETENESS = 0.90
#: A declared margin may not exceed this share of the endpoint's range.
MARGIN_CAP_FRACTION = 0.10
#: Nor be below this share of it: no eval has the prompts to detect less, and
#: the number of prompts such a margin asks for is not one both sides can print.
MARGIN_FLOOR_FRACTION = 0.001
#: Below this power at the margin a sample size is rated insufficient.
MARGINAL_POWER = 0.50
#: Each of the two one-sided equivalence tests needs this power for 0.80 overall.
EQUIVALENCE_SIDE_POWER = 0.90
#: Decimals kept in a registered number. The last bits of ``log`` and ``erfc``
#: differ between C libraries, and these numbers are hashed into the plan.
PRECISION = 12

_NORMAL = NormalDist()


def z(p: float) -> float:
    """The standard normal quantile of ``p``."""
    return _NORMAL.inv_cdf(p)


def labellings(quantum_arms: int, controls: int) -> int:
    """The ways to call ``quantum_arms`` of a prompt's arms quantum: ``C(q + c, q)``."""
    return math.comb(quantum_arms + controls, quantum_arms)


def arrangements(group_sizes: Sequence[int]) -> int:
    """The ways to relabel the arms of a prompt within their sources.

    ``group_sizes`` are the numbers of replicate arms of each source (the
    quantum arms, the controls of one kind): the product of their factorials.
    1 when no source has two arms, and there is then nothing to check.
    """
    return math.prod(math.factorial(size) for size in group_sizes)


def _fewest_prompts(alpha: float, tests: int, per_prompt: int, tied: int) -> int:
    """The fewest prompts ``n`` with ``tied / per_prompt**n < alpha / tests``.

    ``per_prompt`` relabellings of each prompt give ``per_prompt**n`` in all,
    of which ``tied`` return the observed statistic, so ``tied / per_prompt**n``
    is the smallest exact p-value. Counted in whole numbers of relabellings so
    that both mirrors of this module agree at an exact power.
    """
    n = 1
    total = float(per_prompt)
    while total * alpha <= tied * tests:
        n += 1
        total *= per_prompt
    return n


def n_floor(alpha: float, m: int, labellings: int = 2) -> int:
    """The fewest prompts at which the permutation test can reach ``alpha / m`` at all.

    ``labellings`` is the number of labellings of one prompt
    (:func:`labellings`; 2 with one arm on each side, which is the sign flip).
    The bound counts the observed labelling and its mirror image, so it is
    exact for equal sides and one labelling too cautious otherwise.
    """
    return _fewest_prompts(alpha, m, labellings, 2)


def control_floor(alpha: float, m_control: int, arrangements: int = 2) -> int:
    """The fewest prompts the harness accepts for the check of replicate arms.

    The check is one test for each hypothesis, and the checks form one Holm
    family (``m_control`` tests), so a check fails only at
    ``p < alpha / m_control``. ``arrangements`` is the number of ways to
    relabel the arms of one prompt within their sources (:func:`arrangements`;
    2 for two control seeds and one quantum arm). The same relabelling of every
    prompt leaves the largest gap as it is, so ``arrangements`` of the
    ``arrangements**n`` relabellings return the observed statistic.

    The floor is one prompt above that exact bound. The analysis estimates
    the p-value by Monte Carlo, and at the exact bound the estimate lands on
    either side of the level; one prompt more divides the smallest exact p by
    ``arrangements``, which leaves the estimate room. With two arrangements
    and the fewest permutations a plan gives its checks
    (``design.control_permutations``), arms that differ as much as the outcome
    allows fail in about three analyses in four at the floor itself and in
    practically all of them three prompts above it. The floor is where the
    harness stops taking the risk: a check that cannot fail passes whatever
    the arms do.
    """
    return _fewest_prompts(alpha, m_control, arrangements, arrangements) + 1


def mde_standardized(n: int, alpha: float, m: int) -> float:
    """The smallest effect, in standard deviations, detected with :data:`POWER`."""
    return (z(1 - alpha / (2 * m)) + z(POWER)) / math.sqrt(n)


def sd_bound(
    lo: float,
    hi: float,
    level: Level,
    k: int,
    told_cells: int,
    pooled_seeds: int,
    quantum_arms: int = 1,
    control_told_cells: int = 1,
) -> float:
    """Worst-case standard deviation of one prompt's quantum-minus-control difference.

    A value in ``[lo, hi]`` has a standard deviation of at most half the range.
    The quantum side is the mean of ``k * told_cells`` independent values per
    prompt for each of its ``quantum_arms``: every request of a quantum arm
    draws fresh entropy. The control side is the mean over ``pooled_seeds``
    seeded runs, and each run counts ``k * control_told_cells`` independent
    values per prompt.

    ``control_told_cells`` says how many of a seeded run's told cells are
    independent. In a study with a ``conditioning`` block the told cell is
    part of a control's seed (``models.envelope.request_seed``), so each told
    cell is a draw of its own and the caller passes ``told_cells``: the two
    sides are then alike, ``(range / 2) * sqrt(1 / (k * told * q) + 1 / (k *
    told * c))``. In a study without the block the told cells of a seeded run
    share one seed for each prompt and repetition and in the worst case repeat
    one another, so they count as one value, which is the default.
    """
    if level == "token_stream":
        raise ValueError("a test on the pooled token stream has no per-prompt variance bound")
    if hi <= lo:
        raise ValueError(f"range must have hi > lo, got ({lo}, {hi})")
    if level == "sample":
        variance = 1 / (k * told_cells * quantum_arms) + 1 / (k * control_told_cells * pooled_seeds)
    else:
        variance = 1 / quantum_arms + 1 / pooled_seeds
    return (hi - lo) / 2 * math.sqrt(variance)


def power_at(effect: float, sd: float, n: int, alpha: float, m: int) -> float:
    """Power to detect a raw ``effect`` on ``n`` prompts at the corrected level."""
    return _NORMAL.cdf(effect * math.sqrt(n) / sd - z(1 - alpha / (2 * m)))


def prompts_needed(effect_over_sd: float, alpha: float, m: int) -> int:
    """Prompts needed to detect a standardized effect with :data:`POWER`."""
    try:
        return math.ceil(((z(1 - alpha / (2 * m)) + z(POWER)) / effect_over_sd) ** 2)
    except (OverflowError, ZeroDivisionError):
        # A ValueError, like every other refusal of a plan: an effect this
        # small asks for more prompts than a float can count.
        raise ValueError(
            f"an effect of {effect_over_sd:g} standard deviations is too small to plan for"
        ) from None


def k_needed(
    lo: float,
    hi: float,
    margin: float,
    n: int,
    told_cells: int,
    pooled_seeds: int,
    alpha: float,
    m: int,
    k_from: int,
    k_to: int,
    quantum_arms: int = 1,
    control_told_cells: int = 1,
) -> int | None:
    """The fewest repetitions in ``[k_from, k_to]`` at which ``n`` prompts detect ``margin``.

    Repetitions add no units, but they shrink the worst-case variance of each
    prompt's value, so they are the way out when an eval has no more prompts.
    ``None`` when no number of repetitions in the range gives :data:`POWER`.
    """
    for k in range(k_from, k_to + 1):
        sd = sd_bound(
            lo, hi, "sample", k, told_cells, pooled_seeds, quantum_arms, control_told_cells
        )
        if power_at(margin, sd, n, alpha, m) >= POWER:
            return k
    return None


def equivalence_floor(sd: float, n: int, alpha: float, m_e: int) -> float:
    """The smallest margin ``n`` prompts can confirm when the true difference is zero."""
    return (z(1 - alpha / m_e) + z(EQUIVALENCE_SIDE_POWER)) * sd / math.sqrt(n)


def _registered(value: float) -> float:
    return round(value, PRECISION)


def rate(
    *,
    level: Level,
    range: tuple[float, float] | None,
    margin: float | None,
    n: int,
    dataset_items: int,
    k: int | None,
    told_cells: int,
    pooled_seeds: int,
    alpha: float,
    m: int,
    m_e: int,
    m_control: int,
    k_default: int | None,
    k_max: int | None,
    quantum_arms: int = 1,
    control_told_cells: int = 1,
    arrangements: int = 2,
) -> SampleSize:
    """Rate ``n`` prompts for one hypothesis in a family of ``m`` difference tests.

    ``m_e`` is the size of the equivalence family and ``m_control`` that of the
    checks of replicate arms (one for each hypothesis that has replicates).
    ``quantum_arms`` and ``pooled_seeds`` are the arms of the two sides;
    ``arrangements`` is the number of ways to relabel a prompt's arms within
    their sources (:func:`arrangements`), 1 when no source has two arms, and
    the comparison then has no check and no floor for one. Only a margin
    together with a range can earn ``sufficient``: without both there is no
    raw-unit effect to have power for. :func:`control_floor` is reported and
    caps nothing: below it the check of replicate arms could not have failed,
    and under decision matrix version 3 that check decides no verdict.

    ``k_default`` is the eval's own number of repetitions and ``k_max`` the most
    a study may set. ``k_recommended`` is the fewest repetitions from
    ``k_default`` up to ``k_max`` at which all the prompts of the eval are
    enough for the margin. It does not depend on ``k`` or ``n``, so following
    the recommendation does not change it.
    """
    floor = n_floor(alpha, m, labellings(quantum_arms, pooled_seeds))
    if level == "token_stream":
        return SampleSize(
            n=n,
            n_floor=floor,
            control_floor=None,
            mde_standardized=None,
            sd_bound=None,
            mde_raw=None,
            power_at_margin=None,
            equivalence_floor=None,
            n_recommended=None,
            reachable=None,
            k_recommended=None,
            rating="unknown",
            basis="no_closed_form",
        )
    controls = (
        control_floor(alpha, m_control, arrangements)
        if m_control >= 1 and arrangements >= 2
        else None
    )
    # The check of replicate arms decides no verdict (decision matrix version 3),
    # so its floor is reported and caps no rating.
    least = floor
    # A card whose prompts are only known at run time plans zero of them.
    mde = mde_standardized(n, alpha, m) if n >= 1 else None
    sd: float | None = None
    power: float | None = None
    smallest_margin: float | None = None
    repetitions: int | None = None
    rating: SampleSizeRating
    basis: SampleSizeBasis
    if margin is not None and range is not None:
        basis = "margin_worst_case"
        sd = sd_bound(
            range[0],
            range[1],
            level,
            k if k is not None else 1,
            told_cells,
            pooled_seeds,
            quantum_arms,
            control_told_cells,
        )
        power = power_at(margin, sd, n, alpha, m)
        if m_e >= 1 and n >= 1:
            smallest_margin = equivalence_floor(sd, n, alpha, m_e)
        recommended = max(least, prompts_needed(margin / sd, alpha, m))
        if level == "sample" and k_default is not None and dataset_items >= least:
            repetitions = k_needed(
                range[0],
                range[1],
                margin,
                dataset_items,
                told_cells,
                pooled_seeds,
                alpha,
                m,
                k_default,
                max(k_default, k_max if k_max is not None else k_default),
                quantum_arms,
                control_told_cells,
            )
        rating = (
            "sufficient"
            if power >= POWER
            else "marginal"
            if power >= MARGINAL_POWER
            else "insufficient"
        )
    else:
        basis = "standardized_reference"
        recommended = max(least, prompts_needed(REFERENCE_EFFECT, alpha, m))
        rating = "marginal" if mde is not None and mde <= REFERENCE_EFFECT else "insufficient"
    if n < least:
        rating = "insufficient"
    return SampleSize(
        n=n,
        n_floor=floor,
        control_floor=controls,
        mde_standardized=None if mde is None else _registered(mde),
        sd_bound=None if sd is None else _registered(sd),
        mde_raw=None if sd is None or mde is None else _registered(mde * sd),
        power_at_margin=None if power is None else _registered(power),
        equivalence_floor=None if smallest_margin is None else _registered(smallest_margin),
        n_recommended=recommended,
        reachable=recommended <= dataset_items,
        k_recommended=repetitions,
        rating=rating,
        basis=basis,
    )


__all__ = [
    "EQUIVALENCE_SIDE_POWER",
    "MARGINAL_POWER",
    "MARGIN_CAP_FRACTION",
    "MARGIN_FLOOR_FRACTION",
    "MIN_COMPLETENESS",
    "POWER",
    "PRECISION",
    "REFERENCE_EFFECT",
    "SampleSizeRating",
    "arrangements",
    "control_floor",
    "equivalence_floor",
    "k_needed",
    "labellings",
    "mde_standardized",
    "n_floor",
    "power_at",
    "prompts_needed",
    "rate",
    "sd_bound",
    "z",
]
