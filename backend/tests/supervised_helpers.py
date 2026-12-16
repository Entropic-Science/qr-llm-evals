"""Helpers shared by test files (moved out of test_supervised.py; a test file imports no other test file)."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from qr_llm_evals.models.schema import StudyConfig

ROOT = Path(__file__).resolve().parents[2]


CARD_FIXTURES = Path(__file__).resolve().parent / "fixtures" / "registry" / "evals"


NOW = datetime(2026, 9, 14, 12, 0, tzinfo=UTC)


def _study() -> StudyConfig:
    model = {
        "id": "qr-llm",
        "family": "qr_llm",
        "provider": "qr_server",
        "served_name": "qr-llm",
    }
    return StudyConfig.model_validate(
        {
            "title": "supervised test",
            "authors": ["Entropic Science"],
            "contact": "hello@entropic.science",
            "created_at": NOW,
            "models": [model],
            "arms": [
                {
                    "id": "qrng_supervised",
                    "model": "qr-llm",
                    "sampling": "creative",
                    "source": "qrng",
                    "observer_mode": "supervised",
                }
            ],
            "cards": [{"card_id": "stub_free"}],
            "judge": {"model": "claude-sonnet-4-6"},
            "narrative_model": model,
            "supervised": {
                "display": "single",
                "settings_by_display": {
                    "single": {
                        "session_min": 1,
                        "break_min": 1,
                        "streams": 1,
                        "text_size": "md",
                        "show_thinking": True,
                    },
                    "tiled": {
                        "session_min": 1,
                        "break_min": 1,
                        "streams": 2,
                        "text_size": "sm",
                        "show_thinking": False,
                    },
                },
                "refocus_s": 30,
                "group": True,
            },
        }
    )
