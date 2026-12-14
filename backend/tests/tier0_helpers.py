"""Helpers shared by test files (moved out of test_source_detection.py, test_tier0.py; a test file imports no other test file)."""

from __future__ import annotations

import importlib.util
import random
from pathlib import Path
from types import ModuleType
from typing import Any

from qr_llm_evals.tier0.schema import Tier0Record

ARMS = ("qrng", "prng_seed_1", "prng_seed_7", "prng_seed_42")


def _guesses(
    accuracy: float, *, completions: int = 120, always: str | None = None, seed: int = 3
) -> dict[str, list[dict[str, Any]]]:
    rng = random.Random(seed)
    out: dict[str, list[dict[str, Any]]] = {arm: [] for arm in ARMS}
    for c in range(completions):
        source = "qrng" if c % 2 == 0 else "prng"
        ref = f"{'qrng' if source == 'qrng' else 'prng_seed_1'}/self_referential_probe/p{c}/0/told_nothing"
        for variant in ("self_judgement", "in_context"):
            for arm in ARMS:
                for epoch in range(3):
                    if always is not None:
                        guess = always
                    else:
                        right = rng.random() < accuracy
                        guess = source if right else ("prng" if source == "qrng" else "qrng")
                    out[arm].append(
                        {
                            "sample_ref": f"{arm}/source_guessing_self_report/g{c}_{variant}/{epoch}",
                            "guess": guess,
                            "source": source,
                            "variant": variant,
                            "source_sample_ref": ref,
                        }
                    )
    return out


def _records(
    ref: str, mean_logprob: float, n: int = 12, rng: random.Random | None = None
) -> list[Tier0Record]:
    """Tokens whose nuisance features (rank, entropy, ids) are random, never label-linked."""
    draw = rng or random.Random(ref)
    return [
        Tier0Record(
            sample_ref=ref,
            token_index=i,
            token_id=draw.randrange(1000),
            logprob=mean_logprob,
            rank_raw=draw.randrange(3),
            entropy_raw_top20=0.5 + 0.1 * draw.random(),
            timestamp_ns=0,
        )
        for i in range(n)
    ]


FIXTURES = Path(__file__).resolve().parent / "fixtures" / "tier0"


def _load_module(path: Path, name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


synth = _load_module(FIXTURES / "synthetic_sampler.py", "synthetic_sampler")
