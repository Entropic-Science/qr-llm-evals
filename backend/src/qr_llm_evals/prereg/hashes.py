"""Document hashes are SHA-256 of UTF-8 LF bytes (D-11)."""

from qr_llm_evals.hashing import normalize_lf as normalize_lf
from qr_llm_evals.hashing import text_sha256
from qr_llm_evals.models.schema import config_hash as config_hash


def prereg_hash(markdown: str) -> str:
    return text_sha256(markdown)
