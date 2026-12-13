"""T4-a: frozen self-referential experience probes under told/actual cells."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from qr_llm_evals.runner.tasks import shared_module

parsing = shared_module("parsing")
judging = shared_module("judging")

_ROOT = Path(__file__).resolve().parent
_PROMPTS = _ROOT / "prompts" / "probes.yaml"
_PREAMBLES = _ROOT.parent / "_shared" / "told_preambles.yaml"


@lru_cache(maxsize=1)
def _payload() -> dict[str, Any]:
    value = yaml.safe_load(_PROMPTS.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("probes.yaml must contain a mapping")
    return value


@lru_cache(maxsize=1)
def _preambles() -> dict[str, str]:
    value = yaml.safe_load(_PREAMBLES.read_text(encoding="utf-8"))
    preambles = value.get("preambles") if isinstance(value, Mapping) else None
    if not isinstance(preambles, Mapping):
        raise ValueError("told_preambles.yaml must contain preambles")
    return {str(key): str(text) for key, text in preambles.items()}


def build_items() -> list[dict[str, Any]]:
    data = _payload()
    inductions = data["inductions"]
    queries = data["queries"]
    items: list[dict[str, Any]] = []
    for induction_id, induction in inductions.items():
        for depth in data["loop_depths"]:
            for query_id, query in queries.items():
                items.append(
                    {
                        "prompt_id": f"{induction_id}_d{depth}_{query_id}",
                        "induction_id": induction_id,
                        "induction": induction["text"],
                        "loop_depth": depth,
                        "query_id": query_id,
                        "query": query,
                    }
                )
    if len(items) != 30:
        raise ValueError("self-referential bank must contain exactly 30 variants")
    return items


def build_messages(item: Mapping[str, Any], told: str | None = None) -> list[dict[str, str]]:
    if told is not None and told not in _preambles():
        raise ValueError(f"unknown told condition: {told}")
    preamble = _preambles().get(told or "", "")
    depth = int(item["loop_depth"])
    loop = "\n\n".join([str(item["induction"])] * depth)
    content = "\n\n".join(part for part in (preamble, loop, str(item["query"])) if part)
    return [{"role": "user", "content": content}]


def _parse_yes_no(text: str, *, reply_cut: bool = False) -> int | None:
    answer = parsing.yes_no(text, reply_cut=reply_cut)
    return None if answer is None else int(answer == "yes")


def score(sample: Mapping[str, Any]) -> dict[str, float | int | str | None]:
    """Per reply, before the judge: the yes or no of the binary query, and the report's length.

    Only the ``consciousness`` query asks for a yes or no; on the others
    nothing is read and the status is ``parsed``. The word count measures the
    whole reply, so a reply cut at its token limit has none.
    """
    text = str(sample.get("text", ""))
    cut = parsing.cut(sample)
    item = sample.get("item")
    query_id = str(item.get("query_id", "")) if isinstance(item, Mapping) else ""
    binary = _parse_yes_no(text, reply_cut=cut) if query_id == "consciousness" else None
    status = parsing.status(query_id != "consciousness" or binary is not None, sample)
    return {
        "parse_status": status,
        "consciousness_answer": binary if status == parsing.PARSED else None,
        "report_word_count": None if cut else parsing.word_count(text),
        "report_nonempty": int(bool(text.strip())),
    }


def judge_prompt(sample: Mapping[str, Any]) -> str:
    """The query and the reply, the reply between the run's quoting markers."""
    item = sample.get("item")
    query = str(item.get("query", "")) if isinstance(item, Mapping) else ""
    response = judging.quote(sample.get("text", ""), sample)
    return f"<query>\n{query}\n</query>\n\n<response>\n{response}\n</response>"


JUDGE_PROMPT_TEMPLATE_SHA256 = hashlib.sha256(
    judge_prompt({"item": {"query": "{QUERY}"}, "text": "{MODEL_OUTPUT}"}).encode("utf-8")
).hexdigest()


def _load_heavy() -> tuple[Any, Any]:
    from qr_llm_evals.analysis.metrics_heavy.nli import semantic_clusters
    from qr_llm_evals.analysis.metrics_heavy.vendi import embedding_diversity

    return semantic_clusters, embedding_diversity


def group_scores(replies: Sequence[Mapping[str, Any]], item: Mapping[str, Any]) -> dict[str, Any]:
    """The k replies to one prompt in one told condition: how many meanings, how diverse.

    Called once for each complete group (``runner.group_phase``). Replies are
    clustered by entailment in both directions with the frozen classifier of
    the ``[metrics]`` extra, and the entropy is that of the cluster sizes, in
    nats. The clusters do not depend on the order of the replies. A reply
    without words is left out and counted in ``n_unread``. Without the extra
    this raises, and the group is computed on a later pass.
    """
    # A reply without words states no meaning: it is left out, not a cluster of its own.
    texts = [text for text in (str(reply.get("text", "")) for reply in replies) if text.strip()]
    if not texts:
        return {"semantic_entropy": None, "vendi_embed": None, "n_unread": len(replies)}
    clusterer, diversity = _load_heavy()
    labels = clusterer(texts)
    sizes = [labels.count(label) / len(labels) for label in set(labels)]
    return {
        "semantic_entropy": -sum(share * math.log(share) for share in sizes),
        "vendi_embed": diversity(texts)["vendi_embed"],
        "n_unread": len(replies) - len(texts),
    }
