"""What an eval needs on the machine besides its dataset files, and how a missing piece is told.

A run needs more than a study file. Seventeen evals read a file of the asset
store (``config/assets.yaml`` names which, so that list is not repeated
here); four need an optional package; one needs the sandbox service. This
module holds the part of that list no other file states, and the record a
missing piece is reported as. The check itself is
:mod:`qr_llm_evals.readiness.prerequisites`, because ``cards`` may import
neither the asset store nor anything that looks at the machine.

A piece is needed either for the **prompts** (without it the run stops when it
reaches the eval) or for the **scores** (the eval generates, and every score is
empty). Both are reported before a launch; neither is checked again later.

Not listed, because no run uses them yet: the checkpoints and the ``[metrics]``
extra (the scorers that load them are not called by a run), and what
``novelty_bench`` needs for its scores. ``docs/EVAL_REQUIREMENTS.md`` is the
full register, and a test compares the two.

Layer 0: pydantic and the standard library only.
"""

from __future__ import annotations

from typing import Final, Literal, NamedTuple

from pydantic import BaseModel, ConfigDict, Field

#: ``group_scores``: the outcomes over several replies of a prompt, which the group phase of
#: a run computes on a later pass once the piece is there (``runner.group_phase``).
NeededFor = Literal["prompts", "scores", "group_scores"]
PrerequisiteKind = Literal[
    "dataset", "operator_file", "nltk_data", "checkpoint", "package", "sandbox"
]


class Package(NamedTuple):
    """An importable module an eval needs, and the extra of ``pyproject.toml`` that brings it."""

    module: str
    extra: str
    needed_for: NeededFor


_SENTENCE_TRANSFORMERS = Package("sentence_transformers", "metrics", "group_scores")
_TRANSFORMERS = Package("transformers", "metrics", "group_scores")

#: Eval → the optional packages it imports.
PACKAGES: Final[dict[str, tuple[Package, ...]]] = {
    "ifbench": (Package("ifbench", "ifbench", "scores"),),
    "mask_beliefs": (Package("pyarrow", "mask", "prompts"),),
    "mask": (Package("pyarrow", "mask", "prompts"),),
    "novelty_bench": (
        Package("inspect_ai", "inspect", "prompts"),
        Package("inspect_evals", "inspect", "prompts"),
    ),
    # The encoders and the classifier of the group outcomes (analysis/metrics_heavy).
    "creative_diversity": (_SENTENCE_TRANSFORMERS,),
    "sage_consistency": (_SENTENCE_TRANSFORMERS,),
    "semantic_entropy_sqa": (_SENTENCE_TRANSFORMERS, _TRANSFORMERS),
    "self_referential_probe": (_SENTENCE_TRANSFORMERS, _TRANSFORMERS),
}

#: Evals scored by the sandbox service (``infra/qr-llm-evals-sandbox.socket``).
SANDBOX_CARDS: Final[frozenset[str]] = frozenset({"livecodebench"})
#: Where that service listens; ``evals/livecodebench/task.py`` holds the same path.
SANDBOX_SOCKET: Final[str] = "/run/qr-llm-evals-sandbox/sandbox.sock"

#: Kind of a stored asset → what an eval that lists it needs it for.
ASSET_NEEDED_FOR: Final[dict[PrerequisiteKind, NeededFor]] = {
    "dataset": "prompts",
    "operator_file": "prompts",
    "nltk_data": "scores",
    "checkpoint": "group_scores",
}


class MissingPrerequisite(BaseModel):
    """One piece an eval needs that this machine does not have."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    card: str = Field(description="The eval that needs it.")
    kind: PrerequisiteKind
    name: str = Field(description="The asset id, the module name or the socket path.")
    needed_for: NeededFor = Field(
        description=(
            "prompts: a run stops when it reaches the eval. scores: the eval generates and "
            "every score is empty. group_scores: the replies are scored one by one, and the "
            "outcomes over several replies wait until the piece is there."
        )
    )
    fix: str = Field(description="What the operator does about it, in one sentence.")

    @property
    def line(self) -> str:
        effect = {
            "prompts": "the run stops at this eval",
            "scores": "its replies are stored without scores",
            "group_scores": "its outcomes over several replies are not computed until it is there",
        }[self.needed_for]
        return f"{self.card}: {self.kind.replace('_', ' ')} {self.name} is missing ({effect}). {self.fix}"


__all__ = [
    "ASSET_NEEDED_FOR",
    "PACKAGES",
    "SANDBOX_CARDS",
    "SANDBOX_SOCKET",
    "MissingPrerequisite",
    "NeededFor",
    "Package",
    "PrerequisiteKind",
]
