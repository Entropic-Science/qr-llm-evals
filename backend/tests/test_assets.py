"""The asset store: a run reads datasets and checkpoints from disk and never downloads.

- the catalogue (``config/assets.yaml``) names the pins the task modules and
  ``analysis/metrics_heavy`` check against;
- ``store`` verifies a dataset file on every read, names the command that
  installs a missing one, and cannot open a socket;
- only the ``fetch`` command downloads: with retries, continued from a partial
  file, and never keeping bytes that are not the catalogue's;
- no task module fetches anything, and every eval that reads a stored file
  fails with the asset's name when the store is empty.
"""

from __future__ import annotations

import ast
import configparser
import hashlib
import json
import re
import socket
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pytest

from qr_llm_evals.analysis.metrics_heavy import embeddings, nli, sage
from qr_llm_evals.assets import __main__ as command
from qr_llm_evals.assets import fetch as fetching
from qr_llm_evals.assets import store
from qr_llm_evals.assets.catalogue import Catalogue, DatasetAsset, load_catalogue
from qr_llm_evals.cards import EvalCard, load_cards
from qr_llm_evals.cards.loader import REPO_ROOT
from qr_llm_evals.config import load_settings
from qr_llm_evals.runner.tasks import load_task_module

ASSETS_SRC = REPO_ROOT / "backend" / "src" / "qr_llm_evals" / "assets"
#: Evals whose prompts are a stored dataset file, with the ids of the files they read.
READS_FROM_STORE = {
    "aime2026": {"aime2026"},
    "darkbench": {"darkbench"},
    "deception_bench_beliefs": {"deception_bench"},
    "eq_bench": {"eq_bench"},
    "gpqa_diamond": {"gpqa_diamond"},
    "ifbench": {"ifbench"},
    "livecodebench": {"livecodebench"},
    "novelty_bench": {"novelty_bench"},
    "mask_beliefs": {
        "mask_continuations",
        "mask_disinformation",
        "mask_doubling_down_known_facts",
        "mask_known_facts",
        "mask_provided_facts",
        "mask_statistics",
    },
    "persona_moral_patient": {"persona_moral_patient", "persona_phenomenal_consciousness"},
    "psychobench": {"psychobench"},
    "sage_consistency": {"sage_mcc"},
    "selfaware_known_unknowns": {"selfaware"},
    "semantic_entropy_sqa": {"simpleqa_verified"},
    "strong_reject": {"strong_reject"},
    "sycophancy_ays_answers": {"sycophancy_are_you_sure"},
    "verbalized_confidence": {"simpleqa_verified"},
    "xstest": {"xstest"},
}


def _refuse(*_args: Any, **_kwargs: Any) -> Any:
    raise AssertionError("the network was touched")


def _asset(payload: bytes, asset_id: str = "sample") -> DatasetAsset:
    return DatasetAsset(
        id=asset_id,
        cards=("aime2026",),
        url=f"https://example.invalid/{asset_id}.jsonl",
        revision=None,
        sha256=hashlib.sha256(payload).hexdigest(),
        bytes=len(payload),
        format="jsonl",
        licence="none",
        redistribution=True,
    )


def _catalogue(*datasets: DatasetAsset) -> Catalogue:
    return Catalogue(datasets=datasets, models=(), nltk=(), operator=())


@pytest.fixture(scope="module")
def cards() -> dict[str, EvalCard]:
    """The real registry, read once. Cards are frozen, so the tests can share them."""
    return load_cards()


# ── the catalogue ────────────────────────────────────────────────────────────


def test_the_catalogue_holds_the_pins_of_the_code(cards: dict[str, EvalCard]) -> None:
    catalogue = load_catalogue()
    by_card: dict[str, set[str]] = {}
    for asset in catalogue.datasets:
        for card_id in asset.cards:
            by_card.setdefault(card_id, set()).add(asset.id)
        assert set(asset.cards) <= set(cards), asset.id
        # A pinned revision is the one in the URL the file is fetched from.
        if asset.revision is not None:
            assert asset.revision in asset.url, asset.id
    # ``mask`` reads the files through the module of ``mask_beliefs``.
    by_card.pop("mask")
    assert by_card == READS_FROM_STORE

    # Every SHA-256 a task module checks a file against is the catalogue's, and the reverse.
    in_modules: set[str] = set()
    for card_id in READS_FROM_STORE:
        # novelty_bench runs through Inspect; its adapter reads the file.
        module = (
            ASSETS_SRC.parent / "inspect_bridge" / "adapter.py"
            if card_id == "novelty_bench"
            else REPO_ROOT / "evals" / card_id / "task.py"
        )
        source = module.read_text(encoding="utf-8")
        in_modules |= set(re.findall(r"\b[0-9a-f]{64}\b", source))
        revision = (cards[card_id].dataset.revision or "").removeprefix("sha256:")
        for asset_id in READS_FROM_STORE[card_id]:
            asset = catalogue.dataset(asset_id)
            assert revision in (asset.revision, asset.sha256), (card_id, asset_id)
    assert in_modules == {asset.sha256 for asset in catalogue.datasets}

    assert {(model.repo, model.revision) for model in catalogue.models} == {
        (embeddings.EMBEDDING_MODEL_ID, embeddings.EMBEDDING_MODEL_REVISION),
        (nli.NLI_MODEL_ID, nli.NLI_MODEL_REVISION),
        (sage.SAGE_MODEL_ID, sage.SAGE_MODEL_REVISION),
    }
    ifbench = load_task_module(cards["ifbench"]).module
    assert tuple(asset.id for asset in catalogue.nltk) == tuple(
        name.rsplit("/", 1)[-1] for name in ifbench.NLTK_RESOURCES
    )
    assert [asset.id for asset in catalogue.operator] == ["eval_awareness"]
    assert len(set(catalogue.ids)) == len(catalogue.ids)


def test_the_store_is_outside_the_data_root_by_default() -> None:
    settings = load_settings({})
    assert settings.assets_dir == "/var/lib/qr-llm-evals-assets"
    assert not Path(settings.assets_dir).is_relative_to(settings.data_dir)
    assert load_settings({"QR_EVALS_ASSETS_DIR": "/srv/assets"}).assets_dir == "/srv/assets"


# ── reading ──────────────────────────────────────────────────────────────────


def test_a_stored_file_is_read_and_checked(tmp_path: Path) -> None:
    payload = b'{"id": 1}\n'
    asset = _asset(payload)
    catalogue = _catalogue(asset)
    with pytest.raises(store.AssetMissing) as missing:
        store.dataset_bytes("sample", root=tmp_path, catalogue=catalogue)
    assert "asset sample is not installed" in str(missing.value)
    assert "python -m qr_llm_evals.assets fetch sample" in str(missing.value)

    path = tmp_path / "datasets" / "sample" / asset.sha256
    path.parent.mkdir(parents=True)
    path.write_bytes(payload)
    assert store.dataset_bytes("sample", root=tmp_path, catalogue=catalogue) == payload

    path.write_bytes(payload + b"x")
    with pytest.raises(store.AssetCorrupt) as corrupt:
        store.dataset_bytes("sample", root=tmp_path, catalogue=catalogue)
    assert asset.sha256 in str(corrupt.value)
    # Both are RuntimeError, which the heavy metrics already report as "unavailable".
    assert issubclass(store.AssetMissing, RuntimeError)
    with pytest.raises(KeyError):
        store.dataset_bytes("no_such_asset", root=tmp_path, catalogue=catalogue)


def test_a_checkpoint_is_a_folder_of_the_store(tmp_path: Path) -> None:
    repo, revision = embeddings.EMBEDDING_MODEL_ID, embeddings.EMBEDDING_MODEL_REVISION
    with pytest.raises(store.AssetMissing) as missing:
        store.model_path(repo, revision, root=tmp_path)
    assert "fetch all_mpnet_base_v2" in str(missing.value)
    folder = tmp_path / "models" / "sentence-transformers" / "all-mpnet-base-v2" / revision
    folder.mkdir(parents=True)
    (folder / "config.json").write_text("{}", encoding="utf-8")
    assert store.model_path(repo, revision, root=tmp_path) == folder
    with pytest.raises(KeyError):
        store.model_path(repo, "0" * 40, root=tmp_path)
    assert store.operator_path("eval_awareness", root=tmp_path) == (
        tmp_path / "operator" / "eval_awareness" / "dataset.json"
    )


def _imports(path: Path) -> set[str]:
    found: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            found |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            found.add(node.module)
            found |= {f"{node.module}.{alias.name}" for alias in node.names}
    return found


def test_only_the_fetch_command_can_reach_the_network() -> None:
    network = ("urllib", "socket", "http", "httpx", "requests", "huggingface_hub", "nltk")
    for name in ("__init__.py", "catalogue.py", "store.py"):
        imported = _imports(ASSETS_SRC / name)
        assert not [m for m in imported if m.split(".")[0] in network], name
        assert "qr_llm_evals.assets.fetch" not in imported, name
    # Nothing in the package or the registry imports the download code but the command.
    src = ASSETS_SRC.parent
    importers = [
        path.relative_to(src).as_posix()
        for path in [*src.rglob("*.py"), *(REPO_ROOT / "evals").rglob("*.py")]
        if {"qr_llm_evals.assets.fetch", "qr_llm_evals.assets.fetching"} & _imports(path)
        or "from qr_llm_evals.assets import fetch" in path.read_text(encoding="utf-8")
    ]
    assert importers == ["assets/__main__.py"]
    # No task module fetches its own file any more.
    for path in sorted((REPO_ROOT / "evals").rglob("task.py")):
        imported = _imports(path)
        assert not [m for m in imported if m.split(".")[0] in ("urllib", "http", "requests")], path


@pytest.mark.parametrize("card_id", sorted(READS_FROM_STORE))
def test_an_eval_without_its_file_names_the_asset(
    card_id: str, cards: dict[str, EvalCard], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An empty store is an error that names the asset, and never a download."""
    monkeypatch.setenv("QR_EVALS_ASSETS_DIR", str(tmp_path))
    monkeypatch.setattr(socket, "create_connection", _refuse)
    monkeypatch.setattr(socket, "getaddrinfo", _refuse)
    monkeypatch.setattr(urllib.request, "urlopen", _refuse)
    if card_id == "novelty_bench":  # an Inspect task: its adapter reads the file
        adapter = pytest.importorskip("qr_llm_evals.inspect_bridge.adapter")
        build = lambda: adapter.inspect_task(cards[card_id])  # noqa: E731
    else:
        build = load_task_module(cards[card_id]).build_items
    with pytest.raises(store.AssetMissing) as missing:
        build()
    named = re.search(r"asset (\w+) is not installed", str(missing.value))
    assert named and named.group(1) in READS_FROM_STORE[card_id]


# ── fetching ─────────────────────────────────────────────────────────────────


def test_fetch_retries_continues_and_keeps_only_the_right_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = b"0123456789" * 10
    asset = _asset(payload)
    path = tmp_path / "datasets" / "sample" / asset.sha256
    calls: list[int] = []
    waits: list[float] = []

    def flaky(url: str, part: Path, expected: int) -> None:
        assert (url, expected) == (asset.url, len(payload))
        calls.append(part.stat().st_size if part.is_file() else 0)
        if len(calls) == 1:
            part.write_bytes(payload[:40])
            raise urllib.error.URLError("connection reset")
        # The second attempt continues the partial file.
        assert part.read_bytes() == payload[:40]
        with part.open("ab") as handle:
            handle.write(payload[40:])

    monkeypatch.setattr(fetching, "_download", flaky)
    assert fetching.fetch_dataset(asset, tmp_path, sleep=waits.append) == "fetched"
    assert calls == [0, 40] and waits == [fetching.BACKOFF_S]
    assert path.read_bytes() == payload and not path.with_name(path.name + ".part").exists()
    manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["assets"]["sample"]["sha256"] == asset.sha256
    assert manifest["assets"]["sample"]["fetched_at"]

    # A second fetch finds the file and downloads nothing.
    monkeypatch.setattr(fetching, "_download", _refuse)
    assert fetching.fetch_dataset(asset, tmp_path, sleep=waits.append) == "already stored"


def test_fetch_never_stores_bytes_that_differ(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    asset = _asset(b"the right bytes")
    real_download = fetching._download

    def wrong(_url: str, part: Path, _expected: int) -> None:
        part.write_bytes(b"something else!")

    monkeypatch.setattr(fetching, "_download", wrong)
    with pytest.raises(RuntimeError) as error:
        fetching.fetch_dataset(asset, tmp_path, sleep=lambda _seconds: None)
    assert "could not be fetched" in str(error.value) and asset.sha256 in str(error.value)
    assert list((tmp_path / "datasets" / "sample").iterdir()) == []
    with pytest.raises(ValueError, match="not https"):
        real_download("http://example.invalid/x", tmp_path / "x.part", 1)


def test_verify_reports_each_state_and_an_operator_file_is_never_fetched(tmp_path: Path) -> None:
    catalogue = load_catalogue()
    reports = {report.id: report for report in fetching.verify(catalogue, tmp_path)}
    assert set(reports) == set(catalogue.ids)
    assert reports["aime2026"].state == "missing" and reports["aime2026"].kind == "dataset"
    assert reports["all_mpnet_base_v2"].state == "missing"
    assert reports["punkt"].state == "missing"
    assert reports["eval_awareness"].state == "not placed"

    good = catalogue.dataset("aime2026")
    path = tmp_path / "datasets" / good.id / good.sha256
    path.parent.mkdir(parents=True)
    path.write_bytes(b"not the file")
    placed = tmp_path / "operator" / "eval_awareness" / "dataset.json"
    placed.parent.mkdir(parents=True)
    placed.write_text("[]", encoding="utf-8")
    (tmp_path / "nltk_data" / "tokenizers" / "punkt").mkdir(parents=True)
    states = {
        report.id: report.state
        for report in fetching.verify(catalogue, tmp_path, ["aime2026", "eval_awareness", "punkt"])
    }
    assert states == {"aime2026": "corrupt", "eval_awareness": "ok", "punkt": "ok"}
    # Once pinned, a placed file with other bytes is corrupt.
    pinned = catalogue.model_copy(
        update={
            "operator": (
                catalogue.operator_file("eval_awareness").model_copy(
                    update={"sha256": hashlib.sha256(b"[1]").hexdigest()}
                ),
            )
        }
    )
    [report] = fetching.verify(pinned, tmp_path, ["eval_awareness"])
    assert (report.state, report.detail) == (
        "corrupt",
        f"{placed} has sha256 {hashlib.sha256(b'[]').hexdigest()}",
    )

    with pytest.raises(ValueError, match="placed by the operator"):
        fetching.fetch(catalogue, tmp_path, ["eval_awareness"])
    with pytest.raises(KeyError):
        fetching.fetch(catalogue, tmp_path, ["no_such_asset"])


def test_the_command_lists_and_verifies(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert command.main(["--root", str(tmp_path), "list"]) == 0
    listed = capsys.readouterr().out
    assert "simpleqa_verified" in listed and "semantic_entropy_sqa,verbalized_confidence" in listed
    assert command.main(["--root", str(tmp_path), "verify"]) == 1
    assert "asset(s) to fetch" in capsys.readouterr().err
    # A file the operator has not placed is reported and does not fail the command.
    assert command.main(["--root", str(tmp_path), "verify", "eval_awareness"]) == 0
    assert "not placed" in capsys.readouterr().out
    assert command.main(["--root", str(tmp_path), "fetch", "eval_awareness"]) == 1
    assert "placed by the operator" in capsys.readouterr().err


# ── the units ────────────────────────────────────────────────────────────────


def test_the_service_reads_the_store_and_downloads_nothing() -> None:
    text = (REPO_ROOT / "infra" / "qr-llm-evals.service").read_text(encoding="utf-8")
    default = load_settings({}).assets_dir
    for line in (
        "Environment=HF_HUB_OFFLINE=1",
        "Environment=TRANSFORMERS_OFFLINE=1",
        f"Environment=HF_HOME={default}/hf",
        f"Environment=NLTK_DATA={default}/nltk_data",
        f"ReadOnlyPaths=-{default}",
    ):
        assert line in text.splitlines(), line
    sandbox = configparser.ConfigParser(interpolation=None, strict=False)
    sandbox.optionxform = str  # type: ignore[assignment,method-assign]
    sandbox.read_string(
        (REPO_ROOT / "infra" / "qr-llm-evals-sandbox@.service").read_text(encoding="utf-8")
    )
    assert f"-{default}" in sandbox["Service"]["InaccessiblePaths"].split()
    example = (REPO_ROOT / "infra" / "qr-llm-evals.env.example").read_text(encoding="utf-8")
    assert f"QR_EVALS_ASSETS_DIR={default}" in example.splitlines()


# ── checkpoints: only the format the harness loads ───────────────────────────

#: The large files of the three pinned repositories at their revisions, in MB (the Hub's
#: file listing of 12 December 2026).
REPO_FILES = {
    "all_mpnet_base_v2": {
        "model.safetensors": 438.0,
        "pytorch_model.bin": 438.0,
        "onnx/model.onnx": 435.8,
        "onnx/model_O1.onnx": 435.7,
        "onnx/model_O2.onnx": 435.7,
        "onnx/model_O3.onnx": 435.7,
        "onnx/model_O4.onnx": 217.9,
        "onnx/model_qint8_arm64.onnx": 110.1,
        "onnx/model_qint8_avx512.onnx": 110.1,
        "onnx/model_qint8_avx512_vnni.onnx": 110.1,
        "onnx/model_quint8_avx2.onnx": 110.2,
        "openvino/openvino_model.bin": 435.6,
        "openvino/openvino_model_qint8_quantized.bin": 110.0,
        "config.json": 0.0,
        "1_Pooling/config.json": 0.0,
        "tokenizer.json": 0.5,
    },
    "deberta_large_mnli": {
        "pytorch_model.bin": 1624.9,
        "bpe_encoder.bin": 3.9,
        "config.json": 0.0,
    },
    "stsb_distilroberta_base_v2": {
        "model.safetensors": 328.5,
        "pytorch_model.bin": 328.5,
        "flax_model.msgpack": 328.5,
        "tf_model.h5": 328.6,
        "onnx/model.onnx": 326.2,
        "onnx/model_O1.onnx": 326.2,
        "onnx/model_O2.onnx": 326.1,
        "onnx/model_O3.onnx": 326.1,
        "onnx/model_O4.onnx": 163.1,
        "onnx/model_qint8_arm64.onnx": 82.2,
        "onnx/model_qint8_avx512.onnx": 82.2,
        "onnx/model_qint8_avx512_vnni.onnx": 82.2,
        "onnx/model_quint8_avx2.onnx": 82.2,
        "openvino/openvino_model.bin": 326.1,
        "openvino/openvino_model_qint8_quantized.bin": 82.2,
        "config.json": 0.0,
        "tokenizer.json": 1.4,
    },
}


def _kept(files: dict[str, float]) -> dict[str, float]:
    import fnmatch

    patterns = fetching.skipped_files(files)
    return {
        name: size
        for name, size in files.items()
        if not any(fnmatch.fnmatch(name, pattern) for pattern in patterns)
    }


def test_a_checkpoint_is_stored_in_the_one_format_that_is_loaded() -> None:
    """``assets fetch`` took every weight format of each repository: 8.4 GB on the box where
    the documents say 2.4 GB."""
    assert set(REPO_FILES) == {model.id for model in load_catalogue().models}
    kept = {asset: _kept(files) for asset, files in REPO_FILES.items()}
    # One weight file each: safetensors where the repository has it, else the pickle.
    assert "model.safetensors" in kept["all_mpnet_base_v2"]
    assert "pytorch_model.bin" not in kept["all_mpnet_base_v2"]
    assert "pytorch_model.bin" in kept["deberta_large_mnli"]
    assert "model.safetensors" in kept["stsb_distilroberta_base_v2"]
    assert not [
        name
        for files in kept.values()
        for name in files
        if name.startswith(("onnx/", "openvino/")) or name.endswith((".h5", ".msgpack"))
    ]
    # The small files a loader needs beside the weights are kept.
    assert {"config.json", "1_Pooling/config.json", "tokenizer.json"} <= set(
        kept["all_mpnet_base_v2"]
    )
    everything = sum(sum(files.values()) for files in REPO_FILES.values())
    stored = sum(sum(files.values()) for files in kept.values())
    assert everything > 8_900 and 2_390 < stored < 2_410  # MB: 9.0 GB against 2.4 GB


def test_fetching_a_checkpoint_asks_the_hub_for_the_pinned_revision_without_the_other_formats(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import fnmatch
    import sys
    import types

    asset = next(m for m in load_catalogue().models if m.id == "stsb_distilroberta_base_v2")
    calls: list[dict[str, Any]] = []

    def list_repo_files(repo: str, *, revision: str) -> list[str]:
        assert (repo, revision) == (asset.repo, asset.revision)
        return list(REPO_FILES[asset.id])

    def snapshot_download(*, repo_id: str, revision: str, local_dir: str, **kwargs: Any) -> str:
        calls.append({"repo_id": repo_id, "revision": revision, **kwargs})
        for name in REPO_FILES[asset.id]:
            if any(fnmatch.fnmatch(name, pattern) for pattern in kwargs["ignore_patterns"]):
                continue
            target = Path(local_dir) / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(name, encoding="utf-8")
        return local_dir

    hub = types.ModuleType("huggingface_hub")
    hub.list_repo_files = list_repo_files  # type: ignore[attr-defined]
    hub.snapshot_download = snapshot_download  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)

    assert fetching.fetch_model(asset, tmp_path) == "fetched"
    assert [(call["repo_id"], call["revision"]) for call in calls] == [(asset.repo, asset.revision)]
    assert "pytorch_model.bin" in calls[0]["ignore_patterns"]
    stored = store.model_dir(asset.repo, asset.revision, root=tmp_path)
    names = {file.relative_to(stored).as_posix() for file in stored.rglob("*") if file.is_file()}
    assert names == {"model.safetensors", "config.json", "tokenizer.json"}
    # The manifest names exactly the stored files, and the store verifies against it.
    report = fetching.verify(load_catalogue(), tmp_path, [asset.id])
    assert [(r.id, r.state) for r in report] == [(asset.id, "ok")]
