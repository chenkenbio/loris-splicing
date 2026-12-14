"""Shared fixtures: a random genome FASTA and a toy model whose output is a known function.

The toy member maps each output position ``j`` to probabilities that depend only on the
transcript-oriented 2-mer at input ``j + flank`` (the base and the next one), so every site
read can be recomputed directly from the sequence (:func:`toy_value`).
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from loris.genome import RC, Genome, decode
from loris.models import LorisModel
from loris.registry import ModelSpec

CHROM = "chrT"
GENOME = np.random.default_rng(0).integers(1, 5, 20_000).astype(np.int64)    # A/C/G/T codes


class ToyMember(torch.nn.Module):
    """P(donor) = 0.5 v, P(acceptor) = 0.4 v, v = f(2-mer) * scale (as log-probability logits)."""

    def __init__(self, flank: int, scale: float = 1.0):
        super().__init__()
        self.flank, self.scale = flank, scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        codes = x.argmax(1) + 1 - (x.sum(1) == 0).long()               # N/A/C/G/T = 0..4
        v = (5 * codes + torch.roll(codes, -1, dims=1) + 1).float() / 30 * self.scale
        v = v[:, self.flank:x.shape[2] - self.flank]
        return torch.log(torch.stack([1 - 0.9 * v, 0.5 * v, 0.4 * v], dim=-1))


def toy_value(seq: np.ndarray, s: int, strand: str, scale: float = 1.0) -> np.ndarray:
    """(donor, acceptor) of the toy member at forward coordinate ``s`` of a full sequence."""
    def at(i: int) -> int:
        return int(seq[i]) if 0 <= i < len(seq) else 0
    c0, c1 = (at(s), at(s + 1)) if strand == "+" else (RC[at(s)], RC[at(s - 1)])
    v = (5 * c0 + c1 + 1) / 30 * scale
    return np.array([0.5 * v, 0.4 * v])


def toy_model(arch: str = "spliceai", input_len: int = 61, flank: int = 15) -> LorisModel:
    """Two toy members (scales 1 and 0.5), averaged."""
    spec = ModelSpec(name=f"toy-{arch}", arch=arch, members={}, input_len=input_len, flank=flank)
    return LorisModel(spec, [ToyMember(flank, 1.0), ToyMember(flank, 0.5)], ["a", "b"],
                      batch_size=7)


@pytest.fixture(scope="session")
def genome_fasta(tmp_path_factory: pytest.TempPathFactory) -> str:
    """FASTA of the random test chromosome (60-nt lines)."""
    path = tmp_path_factory.mktemp("genome") / "test.fa"
    seq = decode(GENOME)
    with open(path, "w") as fh:
        fh.write(f">{CHROM}\n")
        fh.writelines(seq[i:i + 60] + "\n" for i in range(0, len(seq), 60))
    return str(path)


@pytest.fixture(scope="session")
def genome(genome_fasta: str) -> Genome:
    return Genome(genome_fasta)
