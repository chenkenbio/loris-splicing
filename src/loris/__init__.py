"""loris: LORIS splice-site models (lncRNA fine-tuned SpliceAI, Pangolin and SpliceBERT).

Three tasks, as a Python API and the ``loris`` command:

* the block-shuffle test of reading-frame bias (:mod:`loris.shuffle_test`, R_PD/PP in
  :mod:`loris.bias`);
* per-base P(donor), P(acceptor) over a sequence or region (:mod:`loris.predict`);
* VCF scoring, exact-site exon mode or SpliceAI-style delta mode (:mod:`loris.variants`).

Usage::

    import loris
    model = loris.load_model("spliceai-loris", device="cuda")      # 5-member ensemble
    probs = loris.predict_sequence(model, "ACGT" * 3000)             # (12000, 2) donor, acceptor
    loris.shuffle_exon("ACGT" * 10, k=4, replicate=0)                # one block shuffle of an exon
    loris.rpdpp(loris.shuffle_deltas(scores))                        # R_PD/PP of one model
    loris.s3nt_corr("ATGGCC...")                                     # normalized 3-nt periodicity

The model modules need torch (and transformers for SpliceBERT-LORIS); the shuffle, bias and
periodicity functions need only numpy and polars.

Author: Ken Chen (chenkenbio@gmail.com)
"""

from .bias import PD_K, PP_K, rpdpp, rpdpp_paired, shuffle_deltas, shuffle_magnitudes
from .periodicity import s3nt_corr, s3nt_expected, s3nt_raw
from .registry import MODELS
from .shuffle import (
    N_SHUFFLES,
    anchor_split_span,
    block_shuffle,
    decode,
    derive_seed,
    encode,
    inframe_stops,
    plain_region,
    shuffle_exon,
    stopfree_chunk_order,
)

__version__ = "1.0.0"

__all__ = [
    "MODELS", "N_SHUFFLES", "PD_K", "PP_K", "anchor_split_span", "block_shuffle", "decode",
    "derive_seed", "encode", "inframe_stops", "load_model", "plain_region", "predict_sequence",
    "rpdpp", "rpdpp_paired", "s3nt_corr", "s3nt_expected", "s3nt_raw", "shuffle_deltas",
    "shuffle_exon", "shuffle_magnitudes", "stopfree_chunk_order",
]


def __getattr__(name: str):
    """Import the torch-based entry points lazily (``loris.load_model``, ``loris.predict_sequence``)."""
    if name == "load_model":
        from .models import load_model
        return load_model
    if name == "predict_sequence":
        from .predict import predict_sequence
        return predict_sequence
    raise AttributeError(f"module 'loris' has no attribute {name!r}")
