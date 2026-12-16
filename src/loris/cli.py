"""``loris`` command line: download, predict, score-vcf, shuffle-test.

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

import argparse
import logging
import os
import shlex
import socket
import sys
import time
from pathlib import Path

from . import __version__
from .registry import DEFAULT_MODEL, MODELS

LOGGER = logging.getLogger("loris")


def _path(p: str) -> str:
    return os.path.expandvars(os.path.expanduser(p))


def _setup_logging(log_file: str | None) -> None:
    """Log to stderr and, if given, to ``log_file`` (beside the outputs)."""
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    if log_file:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file, mode="w"))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=handlers, force=True)
    LOGGER.info("loris %s: %s", __version__, shlex.join(sys.argv))
    LOGGER.info("cwd=%s host=%s", os.getcwd(), socket.gethostname())


def _log_path(out: str) -> str:
    """``<out without .gz / extension>.log``."""
    base = out.removesuffix(".gz")
    for ext in (".tsv", ".npz", ".vcf"):
        base = base.removesuffix(ext)
    return base + ".log"


def _add_model_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("-m", "--model", default=DEFAULT_MODEL, choices=sorted(MODELS),
                   help=f"LORIS model (default {DEFAULT_MODEL}, bundled)")
    p.add_argument("--members", nargs="+", metavar="NAME",
                   help="ensemble members to use (default all; e.g. m1)")
    p.add_argument("--weights-dir", help="folder with <model>/<model>.<member>.pt "
                   "(default $LORIS_HOME or ~/.cache/loris; spliceai-loris falls back to the copy "
                   "bundled with the package when the folder has none)")
    p.add_argument("--device", help="torch device (default cuda if available, else cpu)")
    p.add_argument("--batch-size", type=int, help="windows per forward pass "
                   "(default 32 SpliceAI / Pangolin, 64 SpliceBERT)")
    p.add_argument("--fp16", action="store_true",
                   help="fp16 autocast on CUDA (the manuscript's precision; default strict fp32)")


def _load(args: argparse.Namespace):
    from .models import default_device, load_model

    model = load_model(args.model, weights_dir=args.weights_dir, members=args.members,
                       device=args.device or default_device(), fp16=args.fp16,
                       batch_size=args.batch_size)
    LOGGER.info("%r", model)
    return model


def cmd_download(args: argparse.Namespace) -> None:
    from .weights import download

    _setup_logging(None)
    download(source=args.source, weights_dir=args.weights_dir)


def cmd_predict(args: argparse.Namespace) -> None:
    from .genome import Genome
    from .predict import (bed_records, predict_records, read_fasta, region_records,
                          sequence_records, write_predictions)

    out = _path(args.output)
    _setup_logging(_log_path(out))
    t0 = time.time()
    if args.sequence:
        records = sequence_records([(f"seq{i}", s) for i, s in enumerate(args.sequence)])
    elif args.fasta:
        records = sequence_records(list(read_fasta(_path(args.fasta))))
    else:
        if not args.genome:
            raise SystemExit("--region / --bed need --genome")
        genome = Genome(_path(args.genome))
        records = (region_records(args.region, genome) if args.region
                   else bed_records(_path(args.bed), genome))
    model = _load(args)
    probs = predict_records(model, records)
    write_predictions(records, probs, out)
    LOGGER.info("wrote %s (%d records, %d positions) in %.1f s", out, len(records),
                sum(len(p) for p in probs), time.time() - t0)


def cmd_score_vcf(args: argparse.Namespace) -> None:
    from .genome import Genome
    from .variants import read_gtf, score_vcf

    out = _path(args.output)
    _setup_logging(_log_path(out))
    t0 = time.time()
    genome = Genome(_path(args.genome))
    annotation = read_gtf(_path(args.gtf))
    model = _load(args)
    score_vcf(model, genome, annotation, _path(args.input), out, mode=args.mode,
              distance=args.distance, chunk_size=args.chunk_size)
    LOGGER.info("wrote %s in %.1f s", out, time.time() - t0)


def cmd_shuffle_test(args: argparse.Namespace) -> None:
    import gzip

    from .genome import Genome
    from .shuffle_test import load_perm_table, read_exon_bed, rpdpp_table, run_shuffle_test

    prefix = _path(args.output)
    _setup_logging(prefix + ".log")
    t0 = time.time()
    if args.perm_table and args.stop_free:
        raise SystemExit("--perm-table and --stop-free are exclusive")
    exons = read_exon_bed(_path(args.exons))
    perms = load_perm_table(_path(args.perm_table)) if args.perm_table else None
    LOGGER.info("%d exons; block orders: %s", exons.height,
                "replayed from " + args.perm_table if perms else
                "stop-free" if args.stop_free else "unconstrained (seeded)")
    genome = Genome(_path(args.genome))
    model = _load(args)
    scores = run_shuffle_test(model, genome, exons, n_shuffles=args.n_shuffles, seed=args.seed,
                              margin=args.margin, perms=perms, stop_free=args.stop_free)
    Path(prefix).parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(prefix + ".scores.tsv.gz", "wb") as fh:
        scores.write_csv(fh, separator="\t")
    table = rpdpp_table(scores)
    table.write_csv(prefix + ".rpdpp.tsv", separator="\t")
    both = table.row(0, named=True)
    LOGGER.info("R_PD/PP = %.4f [%.4f, %.4f] (%d exons)", both["R"], both["R_lo"], both["R_hi"],
                both["n_exon"])
    LOGGER.info("wrote %s.{scores.tsv.gz,rpdpp.tsv} in %.1f s", prefix, time.time() - t0)


def build_parser() -> argparse.ArgumentParser:
    """The ``loris`` argument parser."""
    parser = argparse.ArgumentParser(
        prog="loris", description="LORIS splice-site models: weights download, splice-site "
        "prediction, VCF scoring and the block-shuffle reading-frame test.")
    parser.add_argument("--version", action="version", version=f"loris {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("download", help="download and verify model weights",
                       description="Fetch model_weights.tar.gz (469 MB) from Zenodo (or "
                       "--source), check its sha256, unpack pangolin-loris and splicebert-loris "
                       "into the weights directory and check every member's sha256. Skips the "
                       "fetch when both are already present and verified. spliceai-loris is "
                       "bundled with the package and needs no download.")
    p.add_argument("--source", help="URL, file:// URL or local path of model_weights.tar.gz "
                   "(default: Zenodo)")
    p.add_argument("--weights-dir", help="destination (default $LORIS_HOME or ~/.cache/loris)")
    p.set_defaults(func=cmd_download)

    p = sub.add_parser("predict", help="per-base P(donor), P(acceptor)",
                       description="Per-base donor / acceptor probabilities over sequences or "
                       "genomic regions (tiled by the model's output window, N beyond the ends).")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--sequence", nargs="+", metavar="SEQ", help="sequence(s), sense strand")
    src.add_argument("--fasta", help="FASTA of sequences (sense strand)")
    src.add_argument("--region", nargs="+", metavar="REGION",
                     help="chrom:start-end[:strand], 1-based inclusive (needs --genome)")
    src.add_argument("--bed", help="BED regions (strand = column 6; needs --genome)")
    p.add_argument("-g", "--genome", help="reference FASTA (for --region / --bed)")
    p.add_argument("-o", "--output", required=True,
                   help="output .tsv, .tsv.gz (name, chrom, pos, strand, donor, acceptor) or .npz")
    _add_model_args(p)
    p.set_defaults(func=cmd_predict)

    p = sub.add_parser("score-vcf", help="score the variants of a VCF",
                       description="Annotate a VCF with INFO LORIS. --mode delta: SpliceAI-style "
                       "DS/DP within +/- D of POS per overlapping gene (ALT|GENE|DS_AG|DS_AL|"
                       "DS_DG|DS_DL|DP_AG|DP_AL|DP_DG|DP_DL). --mode exon: exact-site ALT - REF "
                       "probability at the annotated splice sites of every exon within D nt "
                       "(ALT|GENE|EXON|DELTA|DELTA_ACCEPTOR|DELTA_DONOR).")
    p.add_argument("-i", "--input", required=True, help="input VCF (.vcf or .vcf.gz)")
    p.add_argument("-o", "--output", required=True, help="output VCF (.gz = gzip)")
    p.add_argument("-g", "--genome", required=True, help="reference FASTA of the VCF")
    p.add_argument("-a", "--gtf", required=True, help="gene annotation GTF (exon lines)")
    p.add_argument("--mode", choices=["delta", "exon"], default="delta",
                   help="scoring mode (default delta)")
    p.add_argument("-D", "--distance", type=int, default=50,
                   help="delta: half-width around POS; exon: max distance to the exon (default 50)")
    p.add_argument("--chunk-size", type=int, default=1000, help="records per batch")
    _add_model_args(p)
    p.set_defaults(func=cmd_score_vcf)

    p = sub.add_parser("shuffle-test", help="block-shuffle reading-frame test",
                       description="Block-shuffle every exon (k = 1-9, 3-nt margins, leftover held "
                       "in place), read P at its annotated sites and summarize as R_PD/PP. "
                       "Writes <output>.scores.tsv.gz, <output>.rpdpp.tsv and <output>.log.")
    p.add_argument("-e", "--exons", required=True,
                   help="exon BED6 (row order = exon_index; optional column 7 = cds_grid0)")
    p.add_argument("-g", "--genome", required=True, help="reference FASTA of the exons")
    p.add_argument("-o", "--output", required=True, help="output prefix")
    p.add_argument("--perm-table", help="replay saved block orders (e.g. the manuscript's "
                   "stop-free data/shuffle/perms.tsv.gz)")
    p.add_argument("--stop-free", action="store_true",
                   help="sample stop-free orders on the CDS grid of BED column 7 (slow)")
    p.add_argument("--n-shuffles", type=int, default=10, help="replicates per k (default 10)")
    p.add_argument("--seed", type=int, default=0, help="run seed (default 0)")
    p.add_argument("--margin", type=int, default=3, help="fixed nt at each exon end (default 3)")
    _add_model_args(p)
    p.set_defaults(func=cmd_shuffle_test)
    return parser


def main(argv: list[str] | None = None) -> None:
    """Entry point of the ``loris`` command."""
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
