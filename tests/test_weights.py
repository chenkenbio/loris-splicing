"""Weight download from a local tarball / file:// URL, sha256 checks, weights-dir resolution."""

from __future__ import annotations

import hashlib
import tarfile
from pathlib import Path

import pytest

from loris import registry, weights
from loris.registry import ModelSpec

PAYLOAD = {"a": b"member a", "b": b"member b"}


@pytest.fixture()
def toy_spec(monkeypatch: pytest.MonkeyPatch) -> ModelSpec:
    spec = ModelSpec(name="toy-loris", arch="spliceai", input_len=10, flank=2,
                     members={m: hashlib.sha256(v).hexdigest() for m, v in PAYLOAD.items()})
    monkeypatch.setitem(registry.MODELS, spec.name, spec)
    return spec


def make_tarball(tmp_path: Path, spec: ModelSpec, root: str = "model_weights/") -> Path:
    """``<root>{README.md, <model>/<model>.<member>.pt, other-loris/...}`` (Zenodo layout)."""
    src = tmp_path / "src"
    (src / spec.name).mkdir(parents=True, exist_ok=True)
    for m, v in PAYLOAD.items():
        (src / spec.member_file(m)).write_bytes(v)
    (src / "other-loris").mkdir(exist_ok=True)
    (src / "other-loris/other-loris.a.pt").write_bytes(b"other")
    (src / "README.md").write_text("weights\n")
    tar_path = tmp_path / spec.tarball
    with tarfile.open(tar_path, "w:gz") as tar:
        for name in ("README.md", spec.name, "other-loris"):
            tar.add(src / name, arcname=root + name)
    return tar_path


@pytest.mark.parametrize("root", ["model_weights/", ""])
@pytest.mark.parametrize("as_url", [False, True])
def test_download_from_local_tarball(tmp_path: Path, toy_spec: ModelSpec, as_url: bool,
                                     root: str) -> None:
    tar_path = make_tarball(tmp_path, toy_spec, root)
    dest = tmp_path / "home"
    source = tar_path.as_uri() if as_url else str(tar_path)
    assert weights.download(toy_spec.name, source=source, weights_dir=dest) == dest
    assert (dest / "toy-loris/toy-loris.b.pt").read_bytes() == PAYLOAD["b"]
    assert (dest / "README.md").is_file() and not (dest / "other-loris").exists()
    assert not list(dest.glob(".*.part"))
    # present and verified: no source needed the second time
    assert weights.download(toy_spec.name, weights_dir=dest) == dest


def test_download_checks(tmp_path: Path, toy_spec: ModelSpec, monkeypatch) -> None:
    with pytest.raises(RuntimeError, match="--source"):
        weights.download(toy_spec.name, weights_dir=tmp_path / "x")
    bad_layout = make_tarball(tmp_path, toy_spec, root="other/")
    with pytest.raises(ValueError, match="no toy-loris/"):
        weights.download(toy_spec.name, source=str(bad_layout), weights_dir=tmp_path / "y")
    good = make_tarball(tmp_path, toy_spec)
    monkeypatch.setitem(registry.MODELS, toy_spec.name,
                        ModelSpec(**{**toy_spec.__dict__, "tarball_sha256": "0" * 64}))
    with pytest.raises(ValueError, match="tarball sha256"):
        weights.download(toy_spec.name, source=str(good), weights_dir=tmp_path / "z")


def test_verify_member_mismatch(tmp_path: Path, toy_spec: ModelSpec) -> None:
    (tmp_path / "toy-loris").mkdir(parents=True)
    (tmp_path / toy_spec.member_file("a")).write_bytes(b"tampered")
    with pytest.raises(ValueError, match="sha256 mismatch"):
        weights.verify_member(toy_spec, "a", tmp_path)
    with pytest.raises(FileNotFoundError, match="loris download"):
        weights.verify_member(toy_spec, "b", tmp_path)


def test_resolve_weights_dir(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("LORIS_HOME", str(tmp_path / "lh"))
    assert weights.resolve_weights_dir() == tmp_path / "lh"
    assert weights.resolve_weights_dir(str(tmp_path / "w")) == tmp_path / "w"
    monkeypatch.delenv("LORIS_HOME")
    assert weights.resolve_weights_dir() == Path.home() / ".cache/loris"


def test_registry() -> None:
    assert {n: len(s.members) for n, s in registry.MODELS.items()} == \
        {"spliceai-loris": 5, "pangolin-loris": 12, "splicebert-loris": 5}
    assert [(s.input_len, s.flank, s.window) for s in registry.MODELS.values()] == \
        [(15000, 5000, 5000), (15000, 5000, 5000), (900, 300, 300)]
    assert registry.MODELS["spliceai-loris"].tarball == "model_weights.spliceai-loris.tar.gz"
    assert {n: s.tarball_sha256 for n, s in registry.MODELS.items()} == registry.TARBALL_SHA256
