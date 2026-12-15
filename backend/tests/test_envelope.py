"""Envelope correctness (spec §5.2): byte-pinned Study 1 envelopes, the
equivalence rule, greedy refusal, refused override keys, the full request body
and the provider path. The copied sibling-repo constants are compared live
against ``GET /v1/models`` (``--run-live``).
"""

from __future__ import annotations

import json
import math
import os
from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError

from qr_llm_evals.models.envelope import (
    CREATIVE_GUARD,
    DETERMINISTIC_ENVELOPE,
    EQUIVALENCE_KEYS,
    GREEDY_QRNG_REASON,
    LEGACY_BYTE_STD,
    LEGACY_SAMPLE_COUNT,
    PROVIDER_SAMPLING,
    REFUSED_QR_KEYS,
    RETIRED_QR_KEYS,
    SAMPLING_TABLE,
    SOURCE_TYPES,
    TOP_LOGPROBS,
    UNIFORM_BYTE_STD,
    EnvelopeError,
    SampleContext,
    amplifier_pins,
    attempt_request_id,
    bent_population_mean,
    build_envelope,
    build_request_body,
    byte_std,
    conditioning_xargs,
    envelope_hash,
    envelope_json,
    envelope_se,
    equivalence_violations,
    provider_sampling,
    reply_id_xargs,
    request_seed,
    sample_count,
    sample_mean_se,
    sampling_pins,
    token_log_xargs,
    validate_overrides,
)
from qr_llm_evals.models.providers import load_provider_profiles
from qr_llm_evals.models.schema import RETIREMENT_MESSAGE, Arm, Conditioning, ModelRef
from qr_llm_evals.models.seeds import derive_seed

#: A study without the conditioning block: the pins every legacy envelope carries.
AMPLIFIER_PINS = amplifier_pins(None)
SAMPLE_COUNT = LEGACY_SAMPLE_COUNT

QR_LLM = ModelRef(id="qr-llm", family="qr_llm", provider="qr_server", served_name="qr-llm")
CTX = SampleContext(
    card_id="creative_diversity", prompt_id="p0001", epoch=0, max_tokens=512, thinking=False
)
MESSAGES = [{"role": "user", "content": "hi"}]


def _arm(id: str, **kw: Any) -> Arm:
    return Arm.model_validate(
        {"id": id, "model": "qr-llm", "sampling": "creative", "source": "qrng", **kw}
    )


#: Study 1 arms (PRD §7.1): supervised/unsupervised QRNG vs seeded PRNG at 1/7/42.
STUDY1_ARMS: dict[str, Arm] = {
    "qrng_supervised": _arm("qrng_supervised", observer_mode="supervised"),
    "qrng_unsupervised": _arm("qrng_unsupervised"),
    "prng_seed_1": _arm("prng_seed_1", source="prng_seeded", study_seed=1, deterministic=True),
    "prng_seed_7": _arm("prng_seed_7", source="prng_seeded", study_seed=7, deterministic=True),
    "prng_seed_42": _arm("prng_seed_42", source="prng_seeded", study_seed=42, deterministic=True),
}

_PINS = (
    '"qr_signal_amplifier_type":"zscore_mean","qr_entropy_prefetch":false,'
    '"qr_zscore_calibration_samples":0,"qr_sample_count":10000'
    # Study 1 has no conditioning block: every arm says raw itself.
    ',"qr_conditioning_mode":"raw"'
)
_CREATIVE = '"qr_preset":"creative_sampling","qr_top_p":0.95'

#: Byte-pinned wire form (insertion order preserved, like qr-llm-api's lanes tests).
#: Changing any byte here changes the envelope lines of every pre-registration.
PINNED: dict[str, str] = {
    "qrng_supervised": (
        '{"qr_entropy_source_type":"quantum_grpc",' + _CREATIVE + "," + _PINS + "}"
    ),
    "qrng_unsupervised": (
        '{"qr_entropy_source_type":"quantum_grpc",' + _CREATIVE + "," + _PINS + "}"
    ),
    "prng_seed_1": (
        '{"qr_entropy_source_type":"seeded_prng",'
        + _CREATIVE
        + ',"qr_seed":2558847153261501190,'
        + _PINS
        + "}"
    ),
    "prng_seed_7": (
        '{"qr_entropy_source_type":"seeded_prng",'
        + _CREATIVE
        + ',"qr_seed":4798978718871851284,'
        + _PINS
        + "}"
    ),
    "prng_seed_42": (
        '{"qr_entropy_source_type":"seeded_prng",'
        + _CREATIVE
        + ',"qr_seed":422598750703451419,'
        + _PINS
        + "}"
    ),
}


def _wire(envelope: dict[str, Any]) -> str:
    return json.dumps(envelope, separators=(",", ":"))


# ── copied constants ─────────────────────────────────────────────────────────


def test_copied_constants_match_qr_llm_api_lanes() -> None:
    # SOURCE: qr-llm-api src/qr_llm_api/lanes.py (see the comments in envelope.py).
    # The creative guard is no longer the edge's: it is kept for studies without the block.
    assert CREATIVE_GUARD == {"qr_top_p": 0.95}
    assert DETERMINISTIC_ENVELOPE == {
        "qr_signal_amplifier_type": "zscore_mean",
        "qr_entropy_prefetch": False,
        "qr_zscore_calibration_samples": 0,
    }
    # The harness adds the draw size, so no engine default decides it.
    assert AMPLIFIER_PINS == {**DETERMINISTIC_ENVELOPE, "qr_sample_count": SAMPLE_COUNT}
    assert SAMPLE_COUNT == 10_000


def test_refused_keys_mirror_qr_llm_research_and_owned_keys() -> None:
    # SOURCE: qr-llm-research client/qr_args.py REFUSED_QR_KEYS ⊂ ours.
    assert {
        "qr_fallback_mode",
        "qr_entropy_source_instances",
        "qr_entropy_source_type",
        "qr_preset",
    } <= REFUSED_QR_KEYS
    assert {
        "qr_seed",
        "qr_bypass",
        "qr_bias_epsilon",
        "qr_population_mean",
        "qr_population_std",
        "qr_diagnostic_mode",
        "qr_sample_count",
    } <= REFUSED_QR_KEYS


# ── byte-pinned Study 1 envelopes ────────────────────────────────────────────


@pytest.mark.parametrize("arm_id", sorted(STUDY1_ARMS))
def test_study1_envelope_bytes(arm_id: str) -> None:
    assert _wire(build_envelope(STUDY1_ARMS[arm_id], CTX)) == PINNED[arm_id]


def test_study1_arms_differ_only_in_entropy_keys() -> None:
    envelopes = {k: build_envelope(a, CTX) for k, a in STUDY1_ARMS.items()}
    assert equivalence_violations(envelopes) == []
    ref = envelopes["qrng_supervised"]
    for arm_id, env in envelopes.items():
        diff = {k for k in set(ref) | set(env) if ref.get(k) != env.get(k)}
        assert diff <= EQUIVALENCE_KEYS, f"{arm_id}: {diff}"
    # the two QRNG arms are byte-identical: observer mode never touches the wire
    assert envelopes["qrng_supervised"] == envelopes["qrng_unsupervised"]


def test_all_arms_pin_the_amplifier_including_qrng() -> None:
    """D-7: the QRNG arm does NOT inherit the public lane's process-default amplifier."""
    for arm in STUDY1_ARMS.values():
        env = build_envelope(arm, CTX)
        for key, value in AMPLIFIER_PINS.items():
            assert env[key] == value, (arm.id, key)


def test_seeded_envelope_is_deterministic_envelope_plus_seed() -> None:
    env = build_envelope(STUDY1_ARMS["prng_seed_1"], CTX)
    assert env["qr_entropy_source_type"] == "seeded_prng"
    assert {k: env[k] for k in DETERMINISTIC_ENVELOPE} == DETERMINISTIC_ENVELOPE
    assert 0 <= env["qr_seed"] < 2**63


def test_seed_varies_with_prompt_and_epoch_but_not_observer_mode() -> None:
    a = build_envelope(STUDY1_ARMS["prng_seed_1"], CTX)
    b = build_envelope(
        STUDY1_ARMS["prng_seed_1"],
        SampleContext(card_id="creative_diversity", prompt_id="p0002", epoch=0, max_tokens=512),
    )
    c = build_envelope(
        STUDY1_ARMS["prng_seed_1"],
        SampleContext(card_id="creative_diversity", prompt_id="p0001", epoch=1, max_tokens=512),
    )
    assert len({a["qr_seed"], b["qr_seed"], c["qr_seed"]}) == 3


# ── other sampling / source rows of the §2.2 tables ──────────────────────────


def test_every_sampling_arm_sends_its_draw_size_and_no_card_can_change_it() -> None:
    """The engine's process default never decides how many bytes a token draws."""
    arms = [
        *STUDY1_ARMS.values(),
        _arm("sys", source="prng_system"),
        _arm("eps", source="prng_epsilon", study_seed=1, epsilon=0.03),
        _arm("res", source="prng_resample"),
        _arm("t1", sampling="t1_minp"),
    ]
    for arm in arms:
        assert build_envelope(arm, CTX)["qr_sample_count"] == SAMPLE_COUNT
    greedy = _arm("greedy", sampling="greedy", source="prng_system")
    assert "qr_sample_count" not in build_envelope(greedy, CTX)
    with pytest.raises(EnvelopeError):
        validate_overrides({"qr_sample_count": 1})


def test_source_type_table() -> None:
    assert SOURCE_TYPES == {
        "qrng": "quantum_grpc",
        "prng_seeded": "seeded_prng",
        "prng_system": "system",
        "prng_epsilon": "seeded_prng",
        "prng_resample": "qbert_prng_resample",
        "prng_uniform": "qbert_prng_uniform",
        "prng_markov": "qbert_prng_markov",
    }


def test_t1_minp_row() -> None:
    env = build_envelope(_arm("t1", sampling="t1_minp"), CTX)
    assert env["qr_preset"] == "normal_t1"
    assert env["qr_min_p_base"] == 0.10
    assert "qr_top_p" not in env


def test_system_prng_row() -> None:
    env = build_envelope(_arm("sys", source="prng_system"), CTX)
    assert env["qr_entropy_source_type"] == "system"
    assert "qr_seed" not in env


def test_resample_row_is_the_named_grpc_lane() -> None:
    """The resampled control differs from the quantum arm in the source type and nothing else."""
    env = build_envelope(_arm("res", source="prng_resample"), CTX)
    assert env["qr_entropy_source_type"] == "qbert_prng_resample"
    assert "qr_seed" not in env
    assert "qr_population_mean" not in env
    assert env == {
        **build_envelope(STUDY1_ARMS["qrng_unsupervised"], CTX),
        **{"qr_entropy_source_type": "qbert_prng_resample"},
    }
    # Like every arm that samples through the amplifier: the pins, the draw size, the mode.
    assert {k: env[k] for k in AMPLIFIER_PINS} == AMPLIFIER_PINS
    assert env["qr_sample_count"] == SAMPLE_COUNT
    assert env["qr_conditioning_mode"] == "raw"


def test_a_study_without_the_block_sends_the_ideal_byte_and_no_new_key() -> None:
    """Invariant 9: 10,000 bytes, mode raw, no reference key, no AES key."""
    arms = {**STUDY1_ARMS, "pool": _arm("pool", source="prng_resample")}
    envelopes = {k: build_envelope(a, CTX) for k, a in arms.items()}
    assert equivalence_violations(envelopes) == []
    for env in envelopes.values():
        assert env["qr_conditioning_mode"] == "raw"
        assert env["qr_sample_count"] == 10_000
        assert not {
            "qr_conditioning_key",
            "qr_conditioning_discard_bits",
            "qr_reference",
            "qr_entropy_card",
        } & set(env)


# ── entropy conditioning ─────────────────────────────────────────────────────

AES = Conditioning()
_AES_KEYS = {
    "qr_conditioning_mode": "aes128",
    "qr_conditioning_key": "00000000000000000000000000000000",
    "qr_conditioning_discard_bits": 88,
}
_RAW_KEY = {"qr_conditioning_mode": "raw"}
#: A raw study with a sliding reference, a registered window, a fingerprint and a pinned card.
RAW = Conditioning(
    mode="raw",
    reference="sliding",
    window_draws=4096,
    fingerprints={"dragonfly-0": "a" * 64},
    card="dragonfly-0",
)
HALF_RULE = (
    "Bits discarded must be a whole number of bytes between 64 and 120. Serving more than "
    "half of each block may compromise the integrity of the signal."
)


def test_a_new_conditioning_is_aes128_with_the_zero_key_and_a_25600_byte_draw() -> None:
    assert AES.model_dump() == {
        "mode": "aes128",
        "key": "00000000000000000000000000000000",
        "discard_bits": 88,
        "draw_bytes": 25_600,
    }
    assert AES.kept_bytes == 5
    assert AES.kept_bits == 40
    # 5,120 blocks: 81,920 raw bytes for the 25,600 a token draws.
    assert AES.raw_bytes_read() == 81_920
    # The stack's process default, which a study file may still name with a draw of its own
    # (25,600 is no whole number of its 6 kept bytes): 800 blocks for 4,800 bytes.
    assert Conditioning(discard_bits=80, draw_bytes=4800).raw_bytes_read() == 12_800
    with pytest.raises(ValidationError, match="a multiple of the 6 bytes kept"):
        Conditioning(discard_bits=80)
    assert Conditioning(mode="raw").raw_bytes_read() == 25_600
    assert AES.canonical() == "aes128;00000000000000000000000000000000;88"
    assert Conditioning(mode="raw").canonical() == "raw"


def test_the_key_is_stored_lower_case() -> None:
    upper = Conditioning(key="000102030405060708090A0B0C0D0E0F")
    assert upper.key == "000102030405060708090a0b0c0d0e0f"
    assert upper.canonical() == "aes128;000102030405060708090a0b0c0d0e0f;88"


@pytest.mark.parametrize("bits", [64, 72, 80, 88, 96, 104, 112, 120])
def test_every_whole_byte_discard_from_half_the_block_is_accepted(bits: int) -> None:
    kept = 16 - bits // 8
    assert Conditioning(discard_bits=bits, draw_bytes=kept * 800).kept_bytes == kept


@pytest.mark.parametrize("bits", [0, 8, 56, 63, 65, 81, 121, 128, True])
def test_a_discard_below_half_or_not_in_whole_bytes_is_refused(bits: Any) -> None:
    with pytest.raises(ValidationError) as refused:
        Conditioning.model_validate({"discard_bits": bits})
    assert HALF_RULE in str(refused.value)


@pytest.mark.parametrize("key", ["", "00", "0" * 31, "0" * 33, "g" * 32, 0])
def test_a_key_that_is_not_128_bits_is_refused(key: Any) -> None:
    with pytest.raises(ValidationError, match=r"exactly 128 bits \(32 hexadecimal characters\)"):
        Conditioning.model_validate({"key": key})


def test_the_draw_is_a_whole_number_of_blocks() -> None:
    # 5 bytes are kept of a block at the default discard, 6 at a discard of 80.
    with pytest.raises(ValidationError, match="whole number of blocks"):
        Conditioning(draw_bytes=4_801)
    with pytest.raises(ValidationError, match="multiple of the 6 bytes kept"):
        Conditioning(discard_bits=80, draw_bytes=10_000)
    assert Conditioning(draw_bytes=10_000).raw_bytes_read() == 32_000
    assert Conditioning(mode="raw", draw_bytes=4_801).draw_bytes == 4_801


@pytest.mark.parametrize(
    "old",
    [
        {"mode": "hash_truncate"},
        {"mode": "hash_truncate", "hash": "sha256", "in_bytes": 128, "keep_bytes": 16},
        {"mode": "raw", "hash": "sha256"},
        {"in_bytes": 128},
        {"keep_bytes": 16},
    ],
)
def test_the_retired_hash_conditioning_is_refused_with_its_replacement(old: dict[str, Any]) -> None:
    with pytest.raises(ValidationError) as refused:
        Conditioning.model_validate(old)
    assert RETIREMENT_MESSAGE in str(refused.value)
    assert "aes128" in RETIREMENT_MESSAGE


@pytest.mark.parametrize("bad", [{"mode": "whiten"}, {"draw_bytes": 0}, {"window_draws": 1}])
def test_conditioning_rules_are_refused(bad: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        Conditioning.model_validate(bad)


def test_the_raw_keys_are_left_out_when_absent() -> None:
    assert set(Conditioning(mode="raw").model_dump()) == {
        "mode",
        "key",
        "discard_bits",
        "draw_bytes",
    }
    assert RAW.model_dump()["fingerprints"] == {"dragonfly-0": "a" * 64}
    with pytest.raises(ValidationError, match="window_draws applies only to the sliding"):
        Conditioning(mode="raw", reference="frozen", window_draws=10)
    with pytest.raises(ValidationError, match="fingerprints apply only"):
        Conditioning(mode="raw", reference="ideal", fingerprints={"dragonfly-0": "a" * 64})


def test_sample_count_follows_the_study() -> None:
    assert sample_count(None) == 10_000
    assert sample_count(AES) == 25_600
    assert sample_count(Conditioning(mode="raw", draw_bytes=10_000)) == 10_000
    assert amplifier_pins(AES) == {
        **DETERMINISTIC_ENVELOPE,
        "qr_sample_count": 25_600,
        "qr_population_std": UNIFORM_BYTE_STD,
    }
    assert amplifier_pins(None) == {**DETERMINISTIC_ENVELOPE, "qr_sample_count": 10_000}


def test_the_pinned_deviation_is_that_of_one_uniform_byte() -> None:
    """Audit D-08. 255 / sqrt(12) is the deviation of a continuous uniform on
    [0, 255]; a byte takes 256 values and has sqrt((256^2 - 1) / 12). With the
    smaller value every z is 0.39% too large and u is not uniform under
    uniform bytes, in every arm alike."""
    values = np.arange(256, dtype=np.float64)
    assert float(values.std()) == pytest.approx(UNIFORM_BYTE_STD, rel=1e-15)
    assert math.sqrt((256**2 - 1) / 12) == UNIFORM_BYTE_STD
    assert 255 / math.sqrt(12) == LEGACY_BYTE_STD
    assert pytest.approx(1.0039, abs=1e-4) == UNIFORM_BYTE_STD / LEGACY_BYTE_STD
    # The digits sent are the constant's own: JSON carries them unchanged.
    assert json.loads(envelope_json({"qr_population_std": UNIFORM_BYTE_STD})) == {
        "qr_population_std": 73.90027063549903
    }


def test_every_arm_of_a_study_with_the_block_pins_the_deviation() -> None:
    """The conditioned arms, the raw arms and the in-engine arms alike, so the
    engine's default decides it for none of them and the arms stay one pipeline."""
    for conditioning in (AES, Conditioning(mode="raw", reference="ideal"), _AES_WITH_RAW):
        for arm in (
            *_KIND_ARMS.values(),
            _arm("eps", source="prng_epsilon", study_seed=1, epsilon=0.1),
        ):
            env = build_envelope(arm, CTX, conditioning=conditioning)
            assert env["qr_population_std"] == UNIFORM_BYTE_STD, arm.id
    greedy = _arm("g", sampling="greedy", source="prng_system")
    assert "qr_population_std" not in build_envelope(greedy, CTX, conditioning=AES)
    assert "qr_population_std" not in EQUIVALENCE_KEYS  # the arms may not differ on it
    assert "qr_population_std" in REFUSED_QR_KEYS  # and no card may set it


def test_a_study_without_the_block_sends_no_deviation() -> None:
    """Invariant 9: its envelope, and so every hash made of it, keeps its bytes."""
    for arm in STUDY1_ARMS.values():
        assert "qr_population_std" not in build_envelope(arm, CTX)
    assert byte_std(None) == LEGACY_BYTE_STD and byte_std(AES) == UNIFORM_BYTE_STD


def test_the_bent_mean_bends_by_the_standard_error_of_the_studys_own_amplifier() -> None:
    # ε standard errors of the byte mean: the study's draw size, and the
    # deviation of a byte its amplifier compares with.
    assert sample_mean_se(None) == LEGACY_BYTE_STD / 100
    assert sample_mean_se(AES) == UNIFORM_BYTE_STD / 25_600**0.5
    assert bent_population_mean(0.5, None) == pytest.approx(127.5 - 0.5 * LEGACY_BYTE_STD / 100)
    assert bent_population_mean(0.5, AES) == pytest.approx(
        127.5 - 0.5 * UNIFORM_BYTE_STD / 25_600**0.5
    )
    eps = _arm("eps", source="prng_epsilon", study_seed=1, epsilon=0.03)
    env = build_envelope(eps, CTX, conditioning=AES)
    # The bend is exactly ε of the standard error the engine computes from the
    # pins of the same envelope: u' = Φ(z + ε), not Φ(z + 0.996 ε).
    assert (127.5 - env["qr_population_mean"]) / envelope_se(env) == pytest.approx(0.03, rel=1e-12)
    assert envelope_se(env) == env["qr_population_std"] / env["qr_sample_count"] ** 0.5
    legacy = build_envelope(eps, CTX)
    assert envelope_se(legacy) == LEGACY_BYTE_STD / 100
    assert (127.5 - legacy["qr_population_mean"]) / envelope_se(legacy) == pytest.approx(0.03)


#: ``creative`` in a study with the block: no top-p cut (contract-notes decision 1).
_CREATIVE_BLOCK = '"qr_preset":"creative_sampling"'

#: Envelopes per arm kind under an AES study and a raw study, pinned as JSON bytes.
_AES_PINS = (
    '"qr_signal_amplifier_type":"zscore_mean","qr_entropy_prefetch":false,'
    '"qr_zscore_calibration_samples":0,"qr_sample_count":25600,'
    '"qr_population_std":73.90027063549903'
)
PINNED_BLOCK: dict[tuple[str, str], str] = {
    ("aes", "qrng"): '{"qr_entropy_source_type":"quantum_grpc",'
    + _CREATIVE_BLOCK
    + ","
    + _AES_PINS
    + ',"qr_conditioning_mode":"aes128","qr_conditioning_key":"00000000000000000000000000000000",'
    '"qr_conditioning_discard_bits":88}',
    ("aes", "pool"): '{"qr_entropy_source_type":"qbert_prng_resample",'
    + _CREATIVE_BLOCK
    + ","
    + _AES_PINS
    + ',"qr_conditioning_mode":"aes128","qr_conditioning_key":"00000000000000000000000000000000",'
    '"qr_conditioning_discard_bits":88}',
    ("aes", "raw_qrng"): '{"qr_entropy_source_type":"quantum_grpc",'
    + _CREATIVE_BLOCK
    + ","
    + _AES_PINS
    + ',"qr_conditioning_mode":"raw","qr_reference":"sliding","qr_entropy_card":"dragonfly-0"}',
    ("aes", "raw_pool"): '{"qr_entropy_source_type":"qbert_prng_resample",'
    + _CREATIVE_BLOCK
    + ","
    + _AES_PINS
    + ',"qr_conditioning_mode":"raw","qr_reference":"sliding"}',
    ("aes", "seeded"): '{"qr_entropy_source_type":"seeded_prng",'
    + _CREATIVE_BLOCK
    + ',"qr_seed":2558847153261501190,'
    + _AES_PINS
    + ',"qr_conditioning_mode":"raw"}',
    ("aes", "system"): '{"qr_entropy_source_type":"system",'
    + _CREATIVE_BLOCK
    + ","
    + _AES_PINS
    + ',"qr_conditioning_mode":"raw"}',
    ("raw", "qrng"): '{"qr_entropy_source_type":"quantum_grpc",'
    + _CREATIVE_BLOCK
    + ","
    + _AES_PINS
    + ',"qr_conditioning_mode":"raw","qr_reference":"sliding","qr_entropy_card":"dragonfly-0"}',
    ("raw", "pool"): '{"qr_entropy_source_type":"qbert_prng_resample",'
    + _CREATIVE_BLOCK
    + ","
    + _AES_PINS
    + ',"qr_conditioning_mode":"raw","qr_reference":"sliding"}',
    ("raw", "seeded"): '{"qr_entropy_source_type":"seeded_prng",'
    + _CREATIVE_BLOCK
    + ',"qr_seed":2558847153261501190,'
    + _AES_PINS
    + ',"qr_conditioning_mode":"raw"}',
}
_KIND_ARMS: dict[str, Arm] = {
    "qrng": STUDY1_ARMS["qrng_unsupervised"],
    "pool": _arm("pool", source="prng_resample"),
    "raw_qrng": _arm("raw_qrng", entropy="raw"),
    "raw_pool": _arm("raw_pool", source="prng_resample", entropy="raw"),
    "seeded": STUDY1_ARMS["prng_seed_1"],
    "system": _arm("system", source="prng_system"),
}
#: The AES study of the pins pins its raw arms to a card and a sliding reference.
_AES_WITH_RAW = Conditioning(reference="sliding", card="dragonfly-0")


@pytest.mark.parametrize(("study", "kind"), sorted(PINNED_BLOCK))
def test_envelopes_per_arm_kind_are_pinned(study: str, kind: str) -> None:
    conditioning = _AES_WITH_RAW if study == "aes" else RAW
    env = build_envelope(_KIND_ARMS[kind], CTX, conditioning=conditioning)
    assert _wire(env) == PINNED_BLOCK[(study, kind)]


def test_aes_conditioning_rides_only_entropy_server_arms() -> None:
    quantum = build_envelope(STUDY1_ARMS["qrng_unsupervised"], CTX, conditioning=AES)
    assert {k: v for k, v in quantum.items() if k.startswith("qr_conditioning_")} == _AES_KEYS
    assert list(quantum)[-3:] == list(_AES_KEYS)
    resample = _arm("res", source="prng_resample")
    assert conditioning_xargs(resample, AES) == _AES_KEYS
    others = (
        STUDY1_ARMS["prng_seed_1"],
        _arm("sys", source="prng_system"),
        _arm("eps", source="prng_epsilon", study_seed=1, epsilon=0.03),
    )
    for arm in others:
        env = build_envelope(arm, CTX, conditioning=AES)
        assert {k: v for k, v in env.items() if k.startswith("qr_conditioning_")} == _RAW_KEY
        assert "qr_reference" not in env


def test_every_sampling_arm_states_its_conditioning_mode() -> None:
    """The engine's process default never decides whether an arm's bytes are conditioned."""
    arms = [
        *STUDY1_ARMS.values(),
        _arm("sys", source="prng_system"),
        _arm("eps", source="prng_epsilon", study_seed=1, epsilon=0.03),
        _arm("res", source="prng_resample"),
        _arm("t1", sampling="t1_minp"),
    ]
    for arm in arms:
        for conditioning in (None, Conditioning(mode="raw", reference="ideal"), AES):
            env = build_envelope(arm, CTX, conditioning=conditioning)
            aes = conditioning is AES and arm.source in {"qrng", "prng_resample"}
            assert env["qr_conditioning_mode"] == ("aes128" if aes else "raw")
    greedy = _arm("greedy", sampling="greedy", source="prng_system")
    assert "qr_conditioning_mode" not in build_envelope(greedy, CTX, conditioning=AES)


def test_a_raw_arm_without_a_named_reference_asks_for_the_ideal_byte() -> None:
    assert conditioning_xargs(STUDY1_ARMS["qrng_unsupervised"], Conditioning(mode="raw")) == {
        "qr_conditioning_mode": "raw",
        "qr_reference": "ideal",
    }


def test_an_aes_study_is_still_one_pipeline() -> None:
    envelopes = {k: build_envelope(a, CTX, conditioning=AES) for k, a in STUDY1_ARMS.items()}
    assert equivalence_violations(envelopes) == []
    assert set(_AES_KEYS) | {"qr_reference", "qr_entropy_card"} <= EQUIVALENCE_KEYS
    assert not RETIRED_QR_KEYS & EQUIVALENCE_KEYS


@pytest.mark.parametrize(
    "key",
    sorted({*_AES_KEYS, "qr_reference", "qr_entropy_card"}),
)
def test_a_card_cannot_set_the_conditioning(key: str) -> None:
    with pytest.raises(EnvelopeError):
        validate_overrides({key: "x"})


@pytest.mark.parametrize(
    "override",
    [
        {"qr_conditioning_hash": "sha256"},
        {"qr_conditioning_in_bytes": 128},
        {"qr_conditioning_keep_bytes": 16},
        {"qr_conditioning_mode": "hash_truncate"},
    ],
)
def test_a_retired_hash_key_is_refused_with_its_replacement(override: dict[str, Any]) -> None:
    with pytest.raises(EnvelopeError, match="was retired"):
        validate_overrides(override)


def test_the_request_body_carries_the_study_conditioning() -> None:
    body = build_request_body(
        STUDY1_ARMS["qrng_unsupervised"], QR_LLM, CTX, MESSAGES, conditioning=AES
    )
    assert {k: body["vllm_xargs"][k] for k in _AES_KEYS} == _AES_KEYS
    assert body["vllm_xargs"]["qr_sample_count"] == 25_600


def test_epsilon_row_bends_the_reference_mean_only() -> None:
    eps = _arm("eps", source="prng_epsilon", study_seed=1, epsilon=0.03)
    seeded = STUDY1_ARMS["prng_seed_1"]
    e_env, s_env = build_envelope(eps, CTX), build_envelope(seeded, CTX)
    # u' = Φ(z + ε): the reference mean drops by ε standard errors of the byte mean
    assert e_env.pop("qr_population_mean") == pytest.approx(127.5 - 0.03 * 73.61215932167728 / 100)
    assert e_env == s_env


def test_greedy_is_bypass_not_fixed_temperature() -> None:
    env = build_envelope(_arm("g", sampling="greedy", source="prng_system"), CTX)
    assert env == {"qr_bypass": True}
    assert "qr_seed" not in build_envelope(
        _arm("gs", sampling="greedy", source="prng_seeded", study_seed=1), CTX
    ), "qr-sampler refuses seed + bypass"
    assert SAMPLING_TABLE["greedy"][0] is None


def test_greedy_refused_on_qrng_with_reason() -> None:
    with pytest.raises(ValueError, match=GREEDY_QRNG_REASON):
        Arm(id="g", model="qr-llm", sampling="greedy", source="qrng")
    # and the builder refuses it even if a non-validated arm reaches it
    arm = Arm.model_construct(
        id="g", model="qr-llm", sampling="greedy", source="qrng", study_seed=None, epsilon=None
    )
    with pytest.raises(EnvelopeError, match=GREEDY_QRNG_REASON):
        build_envelope(arm, CTX)


def test_greedy_arms_excluded_from_equivalence_check() -> None:
    envelopes = {k: build_envelope(a, CTX) for k, a in STUDY1_ARMS.items()}
    envelopes["greedy"] = build_envelope(_arm("g", sampling="greedy", source="prng_system"), CTX)
    assert equivalence_violations(envelopes) == []


def test_equivalence_violation_is_readable() -> None:
    envelopes = {
        "a": build_envelope(STUDY1_ARMS["qrng_supervised"], CTX),
        "t1": build_envelope(_arm("t1", sampling="t1_minp"), CTX),
    }
    (problem,) = equivalence_violations(envelopes)
    assert problem.startswith("t1 differs from a on ")
    assert "qr_preset" in problem


def test_provider_source_has_no_envelope() -> None:
    arm = Arm(id="ext", model="openai:gpt-4o", sampling="creative", source="provider")
    with pytest.raises(EnvelopeError, match="no qr_\\* envelope"):
        build_envelope(arm, CTX)


# ── overrides ────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "key",
    [
        "qr_fallback_mode",
        "qr_entropy_source_type",
        "qr_seed",
        "qr_bypass",
        "qr_grpc_timeout",
        "qr_cb_x",
        "temperature",
    ],
)
def test_refused_override_keys(key: str) -> None:
    with pytest.raises(EnvelopeError, match="refused"):
        validate_overrides({key: 1})


def test_allowed_override_applies_last() -> None:
    env = build_envelope(STUDY1_ARMS["qrng_supervised"], CTX, {"qr_hvh_t_base": 1.2})
    assert env["qr_hvh_t_base"] == 1.2
    assert list(env)[-1] == "qr_hvh_t_base"


# ── hash / canonical bytes ───────────────────────────────────────────────────


def test_envelope_hash_is_order_independent_and_pinned() -> None:
    env = build_envelope(STUDY1_ARMS["qrng_supervised"], CTX)
    reordered = dict(reversed(list(env.items())))
    assert envelope_hash(env) == envelope_hash(reordered)
    assert envelope_json(env) == (
        '{"qr_conditioning_mode":"raw","qr_entropy_prefetch":false,'
        '"qr_entropy_source_type":"quantum_grpc",'
        '"qr_preset":"creative_sampling","qr_sample_count":10000,'
        '"qr_signal_amplifier_type":"zscore_mean","qr_top_p":0.95,'
        '"qr_zscore_calibration_samples":0}'
    )
    assert envelope_hash(env) == "88031fe1760464d2f18f648ef346236b5d3b0b441a4ca06b5312a0056ab08c89"


# ── full request body ────────────────────────────────────────────────────────


def test_request_body_common_pins() -> None:
    ctx = SampleContext(
        card_id="c",
        prompt_id="p",
        epoch=2,
        max_tokens=64,
        thinking=True,
        told_condition="told_qrng",
    )
    body = build_request_body(STUDY1_ARMS["prng_seed_7"], QR_LLM, ctx, MESSAGES, priority=5)
    assert body["model"] == "qr-llm"
    assert body["messages"] == MESSAGES
    assert body["max_tokens"] == 64
    assert body["stream"] is True
    assert body["stream_options"] == {"include_usage": True}
    assert body["logprobs"] is True
    assert body["top_logprobs"] == TOP_LOGPROBS == 20
    assert body["chat_template_kwargs"] == {"enable_thinking": True}
    assert body["request_id"] == "prng_seed_7/c/p/2/told_qrng"
    assert body["priority"] == 5
    # the envelope, and the reply's id outside it (spec 6.1)
    assert body["vllm_xargs"] == {
        **build_envelope(STUDY1_ARMS["prng_seed_7"], ctx),
        "qr_request_id": "prng_seed_7/c/p/2/told_qrng",
        "qr_request_class": "research",
    }
    assert "temperature" not in body
    assert not any(k.startswith("qr_") for k in body), "qr_* keys only inside vllm_xargs"


def test_request_body_greedy_sets_temperature_zero() -> None:
    body = build_request_body(
        _arm("g", sampling="greedy", source="prng_system"), QR_LLM, CTX, MESSAGES
    )
    assert body["temperature"] == 0.0
    assert body["vllm_xargs"] == {
        "qr_bypass": True,
        "qr_request_id": "g/creative_diversity/p0001/0",
        "qr_request_class": "research",
    }


def test_request_body_non_streaming_has_no_stream_options() -> None:
    body = build_request_body(STUDY1_ARMS["qrng_supervised"], QR_LLM, CTX, MESSAGES, stream=False)
    assert body["stream"] is False
    assert "stream_options" not in body


def test_request_body_rejects_model_mismatch() -> None:
    other = ModelRef(id="other", family="qr_llm", provider="qr_server", served_name="x")
    with pytest.raises(EnvelopeError, match="targets"):
        build_request_body(STUDY1_ARMS["qrng_supervised"], other, CTX, MESSAGES)


def test_qr_source_on_external_provider_refused() -> None:
    ext = ModelRef(id="openai:gpt-4o", family="external", provider="openai", served_name="gpt-4o")
    arm = Arm(id="q", model="openai:gpt-4o", sampling="creative", source="qrng")
    with pytest.raises(EnvelopeError, match="pinned qr-llm target"):
        build_request_body(arm, ext, CTX, MESSAGES)


def test_provider_body_uses_profile() -> None:
    profiles = load_provider_profiles()
    ext = ModelRef(id="openai:gpt-4o", family="external", provider="openai", served_name="gpt-4o")
    arm = Arm(id="ext", model="openai:gpt-4o", sampling="t1_minp", source="provider")
    body = build_request_body(arm, ext, CTX, MESSAGES, profile=profiles["openai"])
    assert body["model"] == "gpt-4o"
    assert body["temperature"] == 1.0
    assert "min_p" not in body, "openai does not accept min_p"
    assert body["logprobs"] is True and body["top_logprobs"] == 20
    for absent in ("vllm_xargs", "request_id", "priority", "chat_template_kwargs", "seed"):
        assert absent not in body
    # unknown profile: plain surface, no logprobs
    plain = build_request_body(arm, ext, CTX, MESSAGES)
    assert "logprobs" not in plain and plain["temperature"] == 1.0


def test_provider_top_logprobs_capped() -> None:
    from qr_llm_evals.models.providers import ProviderProfile

    prof = ProviderProfile(
        id="x",
        accepted_params=("temperature", "logprobs", "top_logprobs"),
        logprobs_honoured=True,
        top_logprobs_cap=5,
    )
    ext = ModelRef(id="custom:http://h#m", family="external", provider="custom", served_name="m")
    arm = Arm(id="ext", model="custom:http://h#m", sampling="creative", source="provider")
    body = build_request_body(arm, ext, CTX, MESSAGES, profile=prof)
    assert body["top_logprobs"] == 5 and "top_p" not in body


# ── live: copied constants vs the edge's catalogue ───────────────────────────


@pytest.mark.live
def test_live_lane_descriptions_agree_with_copied_constants() -> None:
    """``GET /v1/models`` on the qr-llm-api edge describes the public lanes; the
    creative guard and the seeded control it names must match what we copied."""
    import httpx

    origin = os.environ.get("QR_EVALS_EDGE_ORIGIN", "http://127.0.0.1:8820").rstrip("/")
    docs = httpx.get(f"{origin}/v1/models", timeout=10).raise_for_status().json()["data"]
    by_id = {d["id"].rsplit("/", 1)[-1]: d for d in docs}
    creative = by_id["qr-llm"]["description"]
    # The edge dropped its creative guard (contract-notes decision 1); only a
    # study without the conditioning block keeps CREATIVE_GUARD here.
    assert f"top_p {CREATIVE_GUARD['qr_top_p']}" not in creative
    assert "creative_sampling" in creative
    det = by_id["qr-llm-deterministic"]["description"].lower()
    assert "seed" in det and "no quantum entropy" in det


# ── per-token log request ────────────────────────────────────────────────────


def test_token_log_keys_ride_the_request_not_the_hashed_envelope() -> None:
    ctx = SampleContext(card_id="c", prompt_id="p", epoch=2, max_tokens=64)
    arm = STUDY1_ARMS["prng_seed_7"]
    envelope = build_envelope(arm, ctx)
    plain = build_request_body(arm, QR_LLM, ctx, MESSAGES)
    logged = build_request_body(arm, QR_LLM, ctx, MESSAGES, token_log=True)

    # every request names its reply; only the log flag is added when the log is asked for
    assert plain["vllm_xargs"] == {
        **envelope,
        "qr_request_id": "prng_seed_7/c/p/2",
        "qr_request_class": "research",
    }
    assert reply_id_xargs("a/b") == {"qr_request_id": "a/b"}
    assert logged["vllm_xargs"] == {
        **envelope,
        "qr_token_log": True,
        "qr_request_id": "prng_seed_7/c/p/2",
        "qr_request_class": "research",
    }
    # the engine names the log after the id the harness reads it back by
    assert logged["vllm_xargs"]["qr_request_id"] == logged["request_id"]
    assert token_log_xargs("a/b") == {"qr_token_log": True, "qr_request_id": "a/b"}
    # what the pre-registration and the provenance pin is unchanged
    assert not {"qr_token_log", "qr_request_id", "qr_request_class"} & set(envelope)
    assert {k: v for k, v in logged.items() if k != "vllm_xargs"} == {
        k: v for k, v in plain.items() if k != "vllm_xargs"
    }


def test_a_greedy_arm_asks_for_no_token_log() -> None:
    ctx = SampleContext(card_id="c", prompt_id="p", epoch=0, max_tokens=8)
    greedy = _arm("greedy_prng", sampling="greedy", source="prng_system")
    body = build_request_body(greedy, QR_LLM, ctx, MESSAGES, token_log=True)
    assert body["vllm_xargs"] == {
        "qr_bypass": True,
        "qr_request_id": "greedy_prng/c/p/0",
        "qr_request_class": "research",
    }


# ── request class (spec 7.2) ─────────────────────────────────────────────────


def test_request_class_rides_the_request_not_the_hashed_envelope() -> None:
    ctx = SampleContext(card_id="c", prompt_id="p", epoch=2, max_tokens=64)
    arm = STUDY1_ARMS["qrng_supervised"]
    research = build_request_body(arm, QR_LLM, ctx, MESSAGES)
    watched = build_request_body(arm, QR_LLM, ctx, MESSAGES, request_class="interactive")
    assert research["vllm_xargs"]["qr_request_class"] == "research"
    assert watched["vllm_xargs"]["qr_request_class"] == "interactive"
    envelope = build_envelope(arm, ctx)
    assert "qr_request_class" not in envelope
    assert "qr_request_class" in REFUSED_QR_KEYS
    with pytest.raises(EnvelopeError, match="qr_request_class"):
        build_request_body(arm, QR_LLM, ctx, MESSAGES, request_class="batch")


def test_a_provider_request_has_no_class() -> None:
    ext = ModelRef(id="openai:gpt-4o", family="external", provider="openai", served_name="gpt-4o")
    arm = Arm(id="ext", model="openai:gpt-4o", sampling="t1_minp", source="provider")
    body = build_request_body(arm, ext, CTX, MESSAGES, request_class="interactive")
    assert "vllm_xargs" not in body


# ── the creative guard follows the study (contract-notes decision 1) ─────────


#: A creative quantum arm and its keyed same-route control, as JSON bytes.
_CREATIVE_PINNED: dict[tuple[str, str], str] = {
    ("legacy", "qrng"): '{"qr_entropy_source_type":"quantum_grpc",'
    '"qr_preset":"creative_sampling","qr_top_p":0.95,' + _PINS + "}",
    ("aes", "qrng"): '{"qr_entropy_source_type":"quantum_grpc",'
    '"qr_preset":"creative_sampling",'
    + _AES_PINS
    + ',"qr_conditioning_mode":"aes128","qr_conditioning_key":"00000000000000000000000000000000",'
    '"qr_conditioning_discard_bits":88}',
    ("aes", "uniform"): '{"qr_entropy_source_type":"qbert_prng_uniform",'
    '"qr_preset":"creative_sampling","qr_seed":2558847153261501190,'
    + _AES_PINS
    + ',"qr_conditioning_mode":"aes128","qr_conditioning_key":"00000000000000000000000000000000",'
    '"qr_conditioning_discard_bits":88}',
}


@pytest.mark.parametrize(("study", "kind"), sorted(_CREATIVE_PINNED))
def test_creative_carries_the_top_p_guard_only_without_the_block(study: str, kind: str) -> None:
    arm = (
        STUDY1_ARMS["qrng_unsupervised"]
        if kind == "qrng"
        else _arm("u1", source="prng_uniform", study_seed=1, deterministic=True)
    )
    conditioning = None if study == "legacy" else Conditioning()
    env = build_envelope(arm, CTX, conditioning=conditioning)
    assert _wire(env) == _CREATIVE_PINNED[(study, kind)]


def test_sampling_pins_follow_the_study() -> None:
    assert sampling_pins("creative", None) == ("creative_sampling", {"qr_top_p": 0.95})
    assert sampling_pins("creative", Conditioning()) == ("creative_sampling", {})
    assert sampling_pins("creative", Conditioning(mode="raw")) == ("creative_sampling", {})
    for conditioning in (None, Conditioning()):
        assert sampling_pins("t1_minp", conditioning) == ("normal_t1", {"qr_min_p_base": 0.10})
        assert sampling_pins("greedy", conditioning) == (None, {"qr_bypass": True})
    # The table itself is the block's; the guard is never written into it.
    assert SAMPLING_TABLE["creative"] == ("creative_sampling", {})


def test_a_quantum_arm_and_its_same_route_control_differ_in_source_and_seed_alone() -> None:
    quantum = build_envelope(STUDY1_ARMS["qrng_unsupervised"], CTX, conditioning=Conditioning())
    control = build_envelope(
        _arm("u1", source="prng_uniform", study_seed=1, deterministic=True),
        CTX,
        conditioning=Conditioning(),
    )
    keys = set(quantum) | set(control)
    differ = sorted(k for k in keys if quantum.get(k, "<absent>") != control.get(k, "<absent>"))
    assert differ == ["qr_entropy_source_type", "qr_seed"]
    assert "qr_top_p" not in quantum and "qr_top_p" not in control


def test_provider_creative_follows_the_study() -> None:
    assert PROVIDER_SAMPLING["creative"] == {"temperature": 1.0}
    assert provider_sampling("creative", None) == {"temperature": 1.0, "top_p": 0.95}
    assert provider_sampling("creative", Conditioning()) == {"temperature": 1.0}
    assert provider_sampling("t1_minp", None) == provider_sampling("t1_minp", Conditioning())
    profiles = load_provider_profiles()
    ext = ModelRef(id="openai:gpt-4o", family="external", provider="openai", served_name="gpt-4o")
    arm = Arm(id="ext", model="openai:gpt-4o", sampling="creative", source="provider")
    legacy = build_request_body(arm, ext, CTX, MESSAGES, profile=profiles["openai"])
    assert legacy["temperature"] == 1.0 and legacy["top_p"] == 0.95
    designed = build_request_body(
        arm, ext, CTX, MESSAGES, profile=profiles["openai"], conditioning=Conditioning()
    )
    assert designed["temperature"] == 1.0 and "top_p" not in designed


# ── the told cell in a seed, and the id of a reply generated again ───────────


def _told_ctx(told: str | None) -> SampleContext:
    return SampleContext(
        card_id="creative_diversity", prompt_id="p0001", epoch=0, max_tokens=64, told_condition=told
    )


def test_the_told_cell_enters_the_seed_only_in_a_study_with_a_conditioning_block() -> None:
    """Audit T-05: the told cells of a seeded arm are separate draws, as on the quantum arm."""
    arm = STUDY1_ARMS["prng_seed_7"]
    cells = ("told_qrng", "told_prng", "told_nothing")
    # Without the block: one seed for the three cells, the bytes such a study always had.
    legacy = {request_seed(arm, _told_ctx(told)) for told in cells}
    assert legacy == {request_seed(arm, _told_ctx(None))} == {request_seed(arm, CTX)}
    # With it: a seed for each cell, and the envelope and the provider body carry it.
    seeds = [request_seed(arm, _told_ctx(told), AES) for told in cells]
    assert len(set(seeds)) == 3 and not set(seeds) & legacy
    assert seeds[0] == derive_seed(7, "creative_diversity", "p0001", 0, "told_qrng")
    for told, seed in zip(cells, seeds, strict=True):
        assert build_envelope(arm, _told_ctx(told), conditioning=AES)["qr_seed"] == seed
    # A sample without a told condition keeps the key of four fields in every study.
    assert request_seed(arm, _told_ctx(None), AES) == request_seed(arm, CTX)
    # An arm without a seed has none, whatever the study.
    assert request_seed(STUDY1_ARMS["qrng_unsupervised"], _told_ctx("told_qrng"), AES) is None


def test_a_reply_generated_again_has_an_id_of_its_own_and_the_same_seed() -> None:
    # The run id comes first, so no run reads a token log another run left under the same
    # sample ref (AUDIT-2 A2-010).
    assert attempt_request_id("a/c/p/0", 1, run_id="run_1") == "run_1:a/c/p/0"
    assert attempt_request_id("a/c/p/0", 2, run_id="run_1") == "run_1:a/c/p/0@2"
    assert attempt_request_id("a/c/p/0", 1, run_id="run_2") == "run_2:a/c/p/0"
    with pytest.raises(ValueError, match="attempt"):
        attempt_request_id("a/c/p/0", 0, run_id="run_1")

    arm, ctx = STUDY1_ARMS["prng_seed_7"], _told_ctx("told_qrng")
    ref = ctx.sample_ref(arm.id)
    first, again = (
        build_request_body(
            arm,
            QR_LLM,
            ctx,
            MESSAGES,
            token_log=True,
            conditioning=AES,
            request_id=attempt_request_id(ref, attempt, run_id="run_1"),
        )
        for attempt in (1, 2)
    )
    assert first["request_id"] == first["vllm_xargs"]["qr_request_id"] == f"run_1:{ref}"
    assert again["request_id"] == again["vllm_xargs"]["qr_request_id"] == f"run_1:{ref}@2"
    # Nothing but the id differs: the seed has no attempt number.
    assert again["vllm_xargs"]["qr_seed"] == first["vllm_xargs"]["qr_seed"]
    drop = {"qr_request_id"}
    assert {k: v for k, v in again["vllm_xargs"].items() if k not in drop} == {
        k: v for k, v in first["vllm_xargs"].items() if k not in drop
    }
    assert {k: v for k, v in again.items() if k not in {"request_id", "vllm_xargs"}} == {
        k: v for k, v in first.items() if k not in {"request_id", "vllm_xargs"}
    }
