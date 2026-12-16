"""Weight download from a local tarball / file:// URL, sha256 checks, weights-dir resolution,
bundled SpliceAI-LORIS weights (the default model), CLI defaults."""

from __future__ import annotations

import hashlib
import logging
import tarfile
from pathlib import Path

import pytest

from loris import registry, weights
from loris.cli import build_parser
from loris.registry import ModelSpec

PAYLOAD = {"a": b"member a", "b": b"member b"}


@pytest.fixture()
def toy_specs(monkeypatch: pytest.MonkeyPatch) -> list[ModelSpec]:
    """Two toy models replacing the non-bundled models in the registry seen by :mod:`weights`.

    The bundled ``spliceai-loris`` stays; :data:`registry.MODELS` itself is left untouched.
    """
    specs = [ModelSpec(name=n, arch="spliceai", input_len=10, flank=2,
                       members={m: hashlib.sha256(v).hexdigest() for m, v in PAYLOAD.items()})
             for n in ("toy-loris", "toy2-loris")]
    monkeypatch.setattr(weights, "MODELS", {
        "spliceai-loris": registry.MODELS["spliceai-loris"], **{s.name: s for s in specs}})
    return specs


@pytest.fixture()
def no_fetch(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Record ``_fetch`` calls and copy local files only (fails instead of using the network)."""
    calls: list[str] = []
    real = weights._fetch

    def fake(source: str, dest: Path) -> None:
        calls.append(source)
        if source.startswith("http"):
            raise AssertionError(f"network fetch of {source}")
        real(source, dest)

    monkeypatch.setattr(weights, "_fetch", fake)
    return calls


def make_tarball(tmp_path: Path, specs: list[ModelSpec], root: str = "model_weights/") -> Path:
    """``<root>{README.md, LICENSES/, <model>/..., spliceai-loris/, other-loris/}`` (Zenodo).

    ``spliceai-loris/`` is bundled and ``other-loris/`` is not registered: neither is unpacked.
    """
    src = tmp_path / "src"
    names = ["README.md", "LICENSES", "spliceai-loris", "other-loris"]
    for spec in specs:
        (src / spec.name).mkdir(parents=True, exist_ok=True)
        for m, v in PAYLOAD.items():
            (src / spec.member_file(m)).write_bytes(v)
        names.append(spec.name)
    for extra in ("spliceai-loris", "other-loris"):
        (src / extra).mkdir(parents=True, exist_ok=True)
        (src / extra / f"{extra}.a.pt").write_bytes(b"other")
    (src / "LICENSES").mkdir(exist_ok=True)
    (src / "LICENSES/X.LICENSE.txt").write_text("licence\n")
    (src / "README.md").write_text("weights\n")
    tar_path = tmp_path / registry.TARBALL
    with tarfile.open(tar_path, "w:gz") as tar:
        for name in names:
            tar.add(src / name, arcname=root + name)
    return tar_path


@pytest.mark.parametrize("root", ["model_weights/", ""])
@pytest.mark.parametrize("as_url", [False, True])
def test_download_from_local_tarball(tmp_path: Path, toy_specs: list[ModelSpec], no_fetch,
                                     caplog: pytest.LogCaptureFixture, as_url: bool,
                                     root: str) -> None:
    tar_path = make_tarball(tmp_path, toy_specs, root)
    dest = tmp_path / "home"
    source = tar_path.as_uri() if as_url else str(tar_path)
    with caplog.at_level(logging.WARNING, logger="loris.weights"):
        assert weights.download(source=source, weights_dir=dest) == dest
    # the toy tarball is not the Zenodo one: a --source mismatch only warns
    assert "tarball sha256 mismatch" in caplog.text
    for spec in toy_specs:
        assert (dest / spec.member_file("b")).read_bytes() == PAYLOAD["b"]
    assert (dest / "README.md").is_file() and (dest / "LICENSES/X.LICENSE.txt").is_file()
    assert not (dest / "spliceai-loris").exists() and not (dest / "other-loris").exists()
    assert not list(dest.glob(".*.part"))
    # present and verified: nothing fetched the second time
    assert weights.download(weights_dir=dest) == dest
    assert len(no_fetch) == 1


def test_download_matching_sha256(tmp_path: Path, toy_specs: list[ModelSpec], no_fetch,
                                  monkeypatch: pytest.MonkeyPatch,
                                  caplog: pytest.LogCaptureFixture) -> None:
    tar_path = make_tarball(tmp_path, toy_specs)
    monkeypatch.setattr(weights, "TARBALL_SHA256", weights.sha256_file(tar_path))
    dest = tmp_path / "home"
    with caplog.at_level(logging.WARNING, logger="loris.weights"):
        weights.download(source=str(tar_path), weights_dir=dest)
    assert "mismatch" not in caplog.text
    assert len(no_fetch) == 1
    for spec in toy_specs:
        weights.verify_model(spec, dest)


@pytest.mark.usefixtures("no_fetch")
def test_download_checks(tmp_path: Path, toy_specs: list[ModelSpec],
                         monkeypatch: pytest.MonkeyPatch) -> None:
    bad_layout = make_tarball(tmp_path / "bad", toy_specs, root="other/")
    with pytest.raises(ValueError, match="no toy-loris/"):
        weights.download(source=str(bad_layout), weights_dir=tmp_path / "y")
    assert not list((tmp_path / "y").glob(".*.part"))
    # the Zenodo default: a tarball sha256 mismatch is an error (fetch faked, no network)
    good = make_tarball(tmp_path, toy_specs)
    monkeypatch.setattr(weights, "_fetch",
                        lambda _source, dest: weights.shutil.copyfile(good, dest))
    with pytest.raises(ValueError, match="tarball sha256 mismatch"):
        weights.download(weights_dir=tmp_path / "z")
    assert not (tmp_path / "z/toy-loris").exists() and not list((tmp_path / "z").glob(".*.part"))


def test_verify_member_mismatch(tmp_path: Path, toy_specs: list[ModelSpec]) -> None:
    toy_spec = toy_specs[0]
    (tmp_path / "toy-loris").mkdir(parents=True)
    (tmp_path / toy_spec.member_file("a")).write_bytes(b"tampered")
    with pytest.raises(ValueError, match="sha256 mismatch"):
        weights.verify_member(toy_spec, "a", tmp_path)
    with pytest.raises(FileNotFoundError, match="run `loris download` or pass --weights-dir"):
        weights.verify_member(toy_spec, "b", tmp_path)


def test_resolve_weights_dir(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("LORIS_HOME", str(tmp_path / "lh"))
    assert weights.resolve_weights_dir() == tmp_path / "lh"
    assert weights.resolve_weights_dir(str(tmp_path / "w")) == tmp_path / "w"
    monkeypatch.delenv("LORIS_HOME")
    assert weights.resolve_weights_dir() == Path.home() / ".cache/loris"


def test_bundled_fallback(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    home, explicit = tmp_path / "lh", tmp_path / "w"
    monkeypatch.setenv("LORIS_HOME", str(home))
    # no spliceai-loris/ in the weights dir, default or explicit: the bundled copy
    assert weights.resolve_weights_dir(name="spliceai-loris") == weights.BUNDLED_DIR
    assert weights.resolve_weights_dir(explicit, "spliceai-loris") == weights.BUNDLED_DIR
    # not bundled: always the weights dir
    assert weights.resolve_weights_dir(name="pangolin-loris") == home
    assert weights.resolve_weights_dir(explicit, "pangolin-loris") == explicit
    for root in (home, explicit):
        (root / "spliceai-loris").mkdir(parents=True)
    assert weights.resolve_weights_dir(name="spliceai-loris") == home
    assert weights.resolve_weights_dir(explicit, "spliceai-loris") == explicit


def test_bundled_weights() -> None:
    spec = registry.MODELS[registry.DEFAULT_MODEL]
    assert len(weights.verify_model(spec, weights.BUNDLED_DIR)) == 5


def test_cli_defaults() -> None:
    parser = build_parser()
    assert parser.parse_args(["predict", "--sequence", "ACGT", "-o", "x.tsv"]).model == \
        "spliceai-loris"
    args = parser.parse_args(["download"])
    assert args.source is None and args.weights_dir is None
    with pytest.raises(SystemExit):
        parser.parse_args(["download", "pangolin-loris"])


def test_registry() -> None:
    assert {n: len(s.members) for n, s in registry.MODELS.items()} == \
        {"spliceai-loris": 5, "pangolin-loris": 12, "splicebert-loris": 5}
    assert [(s.input_len, s.flank, s.window) for s in registry.MODELS.values()] == \
        [(15000, 5000, 5000), (15000, 5000, 5000), (900, 300, 300)]
    assert registry.DEFAULT_MODEL == "spliceai-loris"
    assert registry.DOI == "10.5281/zenodo.25136445"
    assert registry.TARBALL_URL == \
        "https://zenodo.org/records/25136445/files/model_weights.tar.gz"
    assert len(registry.TARBALL_SHA256) == 64
