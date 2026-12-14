"""Weight download and verification.

Weights live in a weights directory laid out as ``<model>/<model>.<member>.pt``; each network is
rebuilt from the ``config`` stored in its ``.pt`` file (the ``<model>/config.json`` beside it is not
read).
The directory is, in order of precedence, the ``--weights-dir`` / ``weights_dir`` argument,
``$LORIS_HOME``, or ``~/.cache/loris``. An unpacked copy of the manuscript's ``model_weights/``
folder works as is.

``download(model)`` fetches ``model_weights.<model>.tar.gz`` from Zenodo (or from ``source``: a
URL, ``file://`` URL or local path, e.g. before the DOI exists), checks the tarball sha256 when
the registry knows it, unpacks its ``model_weights/`` folder (README, SHA256SUMS, ``<model>/``)
into the weights directory and checks the sha256 of every member's ``.pt`` file.

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

import hashlib
import logging
import os
import shutil
import tarfile
import urllib.parse
import urllib.request
from pathlib import Path

from .registry import ModelSpec, get_spec

LOGGER = logging.getLogger(__name__)
USER_AGENT = "loris-splicing"


def loris_home() -> Path:
    """Default weights directory: ``$LORIS_HOME`` or ``~/.cache/loris``."""
    return Path(os.path.expandvars(os.path.expanduser(
        os.environ.get("LORIS_HOME", "~/.cache/loris"))))


def resolve_weights_dir(weights_dir: str | os.PathLike | None = None) -> Path:
    """The weights directory to use (argument, else :func:`loris_home`)."""
    if weights_dir is None:
        return loris_home()
    return Path(os.path.expandvars(os.path.expanduser(str(weights_dir))))


def sha256_file(path: str | os.PathLike, chunk: int = 1 << 20) -> str:
    """Hex sha256 of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def verify_member(spec: ModelSpec, member: str, weights_dir: Path) -> Path:
    """Path of one member's ``.pt`` file after checking its sha256 (raises if absent / wrong)."""
    path = weights_dir / spec.member_file(member)
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found; run `loris download {spec.name}` "
                                f"or pass --weights-dir")
    got = sha256_file(path)
    if got != spec.members[member]:
        raise ValueError(f"sha256 mismatch for {path}: {got} != {spec.members[member]}")
    return path


def verify_model(spec: ModelSpec, weights_dir: Path) -> list[Path]:
    """Check every member of a model; returns their paths."""
    return [verify_member(spec, m, weights_dir) for m in spec.members]


def _fetch(source: str, dest: Path) -> None:
    """Copy a local path / ``file://`` URL, or download an http(s) URL, to ``dest``."""
    parsed = urllib.parse.urlparse(source)
    if parsed.scheme in ("", "file"):
        local = urllib.parse.unquote(parsed.path) if parsed.scheme == "file" else source
        shutil.copyfile(os.path.expanduser(local), dest)
        return
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"unsupported source {source!r}")
    req = urllib.request.Request(source, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req) as resp, open(dest, "wb") as fh:  # noqa: S310
        shutil.copyfileobj(resp, fh, length=1 << 20)


def _extract(tarball: Path, spec: ModelSpec, weights_dir: Path) -> None:
    """Unpack the ``<model>/`` folder and the top-level files of a tarball into ``weights_dir``.

    The tarball root may be ``model_weights/`` (the Zenodo layout: ``model_weights/README.md``,
    ``SHA256SUMS``, ``<model>/...``) or the weights directory itself; other models' folders are
    skipped and paths are checked by tarfile's ``data`` filter.
    """
    prefix = f"{spec.name}/"
    with tarfile.open(tarball, "r:*") as tar:
        members = []
        for m in tar.getmembers():
            name = m.name.removeprefix("./").removeprefix("model_weights/")
            if name.startswith(prefix) or (m.isfile() and "/" not in name):
                m.name = name
                members.append(m)
        if not any(m.name.startswith(prefix) for m in members):
            raise ValueError(f"{tarball} holds no {prefix} or model_weights/{prefix} folder")
        tar.extractall(weights_dir, members=members, filter="data")


def download(name: str, source: str | None = None,
             weights_dir: str | os.PathLike | None = None) -> Path:
    """Download (if needed) and verify one model's weights.

    Parameters
    ----------
    name : str
        Model name.
    source : str, optional
        Tarball URL, ``file://`` URL or local path (default: the Zenodo URL of the registry).
    weights_dir : str, optional
        Destination (default :func:`loris_home`).

    Returns
    -------
    pathlib.Path
        The weights directory.
    """
    spec = get_spec(name)
    root = resolve_weights_dir(weights_dir)
    try:
        verify_model(spec, root)
        LOGGER.info("%s: all %d members present and verified in %s", name, len(spec.members), root)
        return root
    except (FileNotFoundError, ValueError):
        pass
    source = source or spec.url
    if source is None:
        raise RuntimeError(f"no download URL for {name} yet (Zenodo DOI not minted); pass "
                           f"--source <URL or path of {spec.tarball}>")
    root.mkdir(parents=True, exist_ok=True)
    part = root / f".{spec.tarball}.part"
    LOGGER.info("fetching %s -> %s", source, part)
    _fetch(source, part)
    got = sha256_file(part)
    if spec.tarball_sha256 is None:
        LOGGER.warning("%s: tarball sha256 not in the registry (got %s); checking members only",
                       name, got)
    elif got != spec.tarball_sha256:
        part.unlink()
        raise ValueError(f"tarball sha256 mismatch: {got} != {spec.tarball_sha256}")
    _extract(part, spec, root)
    part.unlink()
    verify_model(spec, root)
    LOGGER.info("%s: %d members unpacked and verified in %s", name, len(spec.members), root)
    return root
