"""Equivalence with the released weights (skipped when the weights are not found).

Weights: ``$LORIS_WEIGHTS_DIR`` or the default weights directory (``$LORIS_HOME`` /
``~/.cache/loris``; SpliceAI-LORIS falls back to the bundled copy). Extra local references
(skipped when absent): a frozen SpliceAI-LORIS release (``$LORIS_FROZEN_RELEASE``, a folder with
``model.py``; skipped when unset) and the manuscript's prediction tables + genomes.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest

torch = pytest.importorskip("torch")

from loris.models import default_device, load_model  # noqa: E402
from loris.registry import MODELS  # noqa: E402
from loris.weights import resolve_weights_dir  # noqa: E402

FROZEN = Path(os.environ["LORIS_FROZEN_RELEASE"]) if os.environ.get("LORIS_FROZEN_RELEASE") else None
HOME = Path.home()
MFASS = HOME / "Documents/loris-manuscript/data/predictions/mfass.tsv.gz"
G37 = HOME / "db/gencode/GRCh37/GRCh37.primary_assembly.genome.fa"


def need_weights(name: str) -> Path:
    """Weights directory of a model (skips the test when its weights are absent)."""
    spec = MODELS[name]
    root = resolve_weights_dir(os.environ.get("LORIS_WEIGHTS_DIR"), name)
    if not all((root / spec.member_file(m)).is_file() for m in spec.members):
        pytest.skip(f"{name} weights not in {root}")
    return root


def test_spliceai_matches_frozen_release() -> None:
    weights = need_weights("spliceai-loris")
    if FROZEN is None or not FROZEN.is_dir():
        pytest.skip(f"frozen release not found (LORIS_FROZEN_RELEASE={FROZEN})")
    sys.path.insert(0, str(FROZEN))
    from model import load as frozen_load

    seq = "".join(np.random.default_rng(0).choice(list("ACGT"), 15000))
    ens = frozen_load("spliceai.lncrna.ens", device="cpu")
    want = ens.predict_probs(seq, device="cpu")[:, 1:]
    model = load_model("spliceai-loris", weights_dir=weights, device="cpu")
    from loris.genome import encode
    got = model.predict(encode(seq)[None])[0]
    assert np.abs(got - want).max() <= 1e-6


@pytest.mark.parametrize("name", sorted(MODELS))
def test_models_load_and_predict(name: str) -> None:
    weights = need_weights(name)
    if MODELS[name].arch == "splicebert":
        pytest.importorskip("transformers")
    model = load_model(name, weights_dir=weights, device=default_device())
    codes = np.random.default_rng(1).integers(0, 5, size=(2, model.input_len))
    p = model.predict(codes)
    assert p.shape == (2, model.window, 2) and (p >= 0).all() and (p.sum(-1) <= 1 + 1e-6).all()


@pytest.mark.parametrize("name", ["spliceai-loris", "splicebert-loris"])
def test_exon_mode_matches_release_table(name: str) -> None:
    """MFASS rows (GRCh37): exon-mode per-site dP vs the release columns (fp16 noise <= 2e-3).

    The release's MFASS columns used the geometry of this package for both models (SpliceBERT:
    900-nt site-centred windows; its Vex-seq / MaPSy / FAS columns used a 1,024-nt
    variant-centred window instead).
    """
    weights = need_weights(name)
    if not (MFASS.is_file() and G37.is_file()):
        pytest.skip("manuscript MFASS table / GRCh37 FASTA absent")
    from loris.genome import Genome
    from loris.variants import score_exon_pairs

    arm = name.split("-")[0]
    cols = ["chrom", "pos", "ref", "alt", "strand", "acceptor_pos", "donor_pos",
            f"{arm}.loris.dP_donor", f"{arm}.loris.dP_acceptor"]
    rows = pl.read_csv(MFASS, separator="\t", columns=cols).sample(40, seed=0).to_dicts()
    model = load_model(name, weights_dir=weights, device=default_device())
    got = score_exon_pairs(model, Genome(str(G37)), rows)
    for site in ("donor", "acceptor"):
        a = np.array([g[f"delta_{site}"] for g in got])
        b = np.array([r[f"{arm}.loris.dP_{site}"] for r in rows])
        assert np.abs(a - b).max() <= 2e-3, site
