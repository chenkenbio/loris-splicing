"""Weight download and verification.

Weights live in a weights directory laid out as ``<model>/<model>.<member>.pt``; each network is
rebuilt from the ``config`` stored in its ``.pt`` file (the ``<model>/config.json`` beside it is not
read).
The directory is, in order of precedence, the ``--weights-dir`` / ``weights_dir`` argument,
``$LORIS_HOME``, or ``~/.cache/loris``. SpliceAI-LORIS (the default model) is bundled with the
package (:data:`BUNDLED_DIR`, ``loris/model_weights/``) and read from there when the weights
directory, explicit or default, has no ``spliceai-loris/``. An unpacked copy of the Zenodo
``model_weights/`` folder works as is.

``download()`` fetches the Zenodo tarball ``model_weights.tar.gz`` (every model, 469 MB) once
unless the models not bundled with the package (Pangolin-LORIS, SpliceBERT-LORIS) are already
present, or reads it from ``source`` (a URL, ``file://`` URL or local path); checks its sha256 (a
mismatch is an error for the Zenodo download, a warning for ``source``); unpacks those models'
``<model>/`` folders, the top-level files (README, SHA256SUMS) and ``LICENSES/`` into the weights
directory; and checks the sha256 of every member's ``.pt`` file.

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
from collections.abc import Sequence
from pathlib import Path

from .registry import MODELS, TARBALL, TARBALL_SHA256, TARBALL_URL, ModelSpec

LOGGER = logging.getLogger(__name__)
USER_AGENT = "loris-splicing"
#: SpliceAI-LORIS weights shipped with the package (same layout as a weights directory)
BUNDLED_DIR = Path(__file__).with_name("model_weights")


def loris_home() -> Path:
    """Default weights directory: ``$LORIS_HOME`` or ``~/.cache/loris``."""
    return Path(os.path.expandvars(os.path.expanduser(
        os.environ.get("LORIS_HOME", "~/.cache/loris"))))


def resolve_weights_dir(weights_dir: str | os.PathLike | None = None,
                        name: str | None = None) -> Path:
    """The weights directory to use.

    Parameters
    ----------
    weights_dir : str, optional
        Explicit directory (default :func:`loris_home`).
    name : str, optional
        Model to be loaded: when the directory has no ``<name>/`` and the package bundles it
        (:data:`BUNDLED_DIR`), the bundled directory is returned.

    Returns
    -------
    pathlib.Path
    """
    root = (loris_home() if weights_dir is None
            else Path(os.path.expandvars(os.path.expanduser(str(weights_dir)))))
    if name is not None and not (root / name).is_dir() and (BUNDLED_DIR / name).is_dir():
        return BUNDLED_DIR
    return root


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
        raise FileNotFoundError(f"{path} not found; run `loris download` or pass --weights-dir")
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


def _is_verified(spec: ModelSpec, weights_dir: Path) -> bool:
    """Whether every member of a model is present in ``weights_dir`` with the right sha256."""
    try:
        verify_model(spec, weights_dir)
    except (FileNotFoundError, ValueError):
        return False
    return True


def _extract(tarball: Path, names: Sequence[str], weights_dir: Path) -> None:
    """Unpack the ``<model>/`` folders, top-level files and ``LICENSES/`` into ``weights_dir``.

    The tarball root may be ``model_weights/`` (the Zenodo layout: ``model_weights/README.md``,
    ``SHA256SUMS``, ``LICENSES/``, ``<model>/...``) or the weights directory itself; other models'
    folders are skipped and paths are checked by tarfile's ``data`` filter.
    """
    prefixes = [f"{n}/" for n in names]
    with tarfile.open(tarball, "r:*") as tar:
        members = []
        for m in tar.getmembers():
            name = m.name.removeprefix("./").removeprefix("model_weights/")
            if (name.startswith((*prefixes, "LICENSES/"))
                    or (m.isfile() and "/" not in name)):
                m.name = name
                members.append(m)
        absent = [p for p in prefixes if not any(m.name.startswith(p) for m in members)]
        if absent:
            raise ValueError(f"{tarball} holds no {', '.join(absent)} folder "
                             f"(at the root or under model_weights/)")
        tar.extractall(weights_dir, members=members, filter="data")


def download(source: str | None = None, weights_dir: str | os.PathLike | None = None) -> Path:
    """Download (if needed) and verify the models not bundled with the package.

    The targets are the models of :data:`loris.registry.MODELS` without a folder in
    :data:`BUNDLED_DIR` (Pangolin-LORIS, SpliceBERT-LORIS). Nothing is fetched when they are all
    verified in the weights directory; otherwise the combined tarball is fetched once.

    Parameters
    ----------
    source : str, optional
        URL, ``file://`` URL or local path of ``model_weights.tar.gz`` (default: the Zenodo
        record, :data:`loris.registry.TARBALL_URL`). Its sha256 is checked against
        :data:`loris.registry.TARBALL_SHA256`; a mismatch only warns for a ``source`` (every
        member's sha256 is checked after unpacking either way).
    weights_dir : str, optional
        Destination (default :func:`loris_home`).

    Returns
    -------
    pathlib.Path
        The weights directory.
    """
    root = resolve_weights_dir(weights_dir)
    bundled = [n for n in MODELS if (BUNDLED_DIR / n).is_dir()]
    targets = [spec for n, spec in MODELS.items() if n not in bundled]
    LOGGER.info("%s: bundled with the package (%s), not downloaded", ", ".join(bundled),
                BUNDLED_DIR)
    if all(_is_verified(spec, root) for spec in targets):
        LOGGER.info("%s: present and verified in %s", ", ".join(s.name for s in targets), root)
        return root
    root.mkdir(parents=True, exist_ok=True)
    part = root / f".{TARBALL}.part"
    url = source or TARBALL_URL
    LOGGER.info("fetching %s -> %s (for %s)", url, part, ", ".join(s.name for s in targets))
    try:
        _fetch(url, part)
        got = sha256_file(part)
        if got != TARBALL_SHA256:
            msg = f"tarball sha256 mismatch: {got} != {TARBALL_SHA256}"
            if source is None:
                raise ValueError(msg)
            LOGGER.warning("%s (source %s); relying on the member sha256 checks", msg, source)
        _extract(part, [s.name for s in targets], root)
    finally:
        part.unlink(missing_ok=True)
    for spec in targets:
        verify_model(spec, root)
        LOGGER.info("%s: %d members unpacked and verified in %s",
                    spec.name, len(spec.members), root)
    return root
