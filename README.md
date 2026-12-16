# loris-splicing

Preprint: Chen K, He C, Zhou J, Chen M. *LORIS: learning from non-coding RNA reduces reading frame
bias and improves splice-variant prediction.* bioRxiv (2026),
<https://doi.org/10.64898/2026.12.14.773968>. Weights: Zenodo,
[10.5281/zenodo.25136445](https://doi.org/10.5281/zenodo.25136445).

LORIS (LncRNA-Optimized, Reading frame-Insensitive Splicing prediction) models: splice-site
models fine-tuned on lncRNA splice sites, which reduces their reliance on the 3-nt reading-frame
periodicity of coding exons. This package provides the three released models and three tools:

1. `loris shuffle-test`: the block-shuffle test of reading-frame bias (R_PD/PP);
2. `loris predict`: per-base P(donor), P(acceptor) over sequences or genomic regions;
3. `loris score-vcf`: variant scoring of a VCF, exact-site exon mode or SpliceAI-style delta mode.

## Install

```bash
pip install "loris-splicing[splicebert] @ git+https://github.com/chenkenbio/loris-splicing.git@v1.0.0"
pip install -e ".[splicebert,test]"               # from a clone of this repository
```

Requires Python ≥ 3.10, numpy, polars, torch and pyfaidx; SpliceBERT-LORIS also needs
`transformers` (the `[splicebert]` extra). A GPU is used when available (`--device`).

## Models

| model | members | input / output window (nt) | base model |
|---|---|---|---|
| `spliceai-loris` | 5 (`m1` ... `m5`) | 15,000 / central 5,000 (5,000 context each side) | SpliceAI-10k |
| `pangolin-loris` | 12 (`r{1,2,3}t{0,2,4,6}`) | 15,000 / central 5,000 | Pangolin (same network, 3-class head) |
| `splicebert-loris` | 5 (`seed2020` ... `seed2024`) | 900 / central 300 | SpliceBERT |

Every model outputs per position a softmax over `{0: none, 1: donor, 2: acceptor}` (donor = last
exonic base, acceptor = first exonic base, transcript sense; not Illumina's channel order). The
ensemble prediction is the mean of the member probabilities. Inference runs in strict fp32 by
default; `--fp16` uses fp16 autocast on CUDA (the precision of the manuscript's scores, which
moves P by up to about 2e-3).

## Weights

SpliceAI-LORIS is bundled with the package (`src/loris/model_weights/`, 5 × 2.9 MB), works right
after install and is the default model (`-m` is optional). Pangolin-LORIS and SpliceBERT-LORIS
are on Zenodo ([10.5281/zenodo.25136445](https://doi.org/10.5281/zenodo.25136445)), in one
tarball `model_weights.tar.gz` (469 MB, every model):

```bash
loris download
```

fetches the tarball once, checks its sha256, unpacks `pangolin-loris/` and `splicebert-loris/`
(with `README.md`, `SHA256SUMS` and `LICENSES/`) into `$LORIS_HOME` (default `~/.cache/loris`) and
checks every member's sha256. `--source` reads the tarball from another URL, a `file://` URL or a
local path (a tarball sha256 mismatch then only warns; the member checks still apply). Or download
and unpack it yourself:

```bash
wget https://zenodo.org/records/25136445/files/model_weights.tar.gz
tar xzf model_weights.tar.gz
loris predict -m pangolin-loris --weights-dir model_weights ...
```

`--weights-dir DIR` (every command) reads or writes another folder laid out as
`<model>/<model>.<member>.pt`. A weights folder (`$LORIS_HOME` or `--weights-dir`) without a
`spliceai-loris/` falls back to the bundled copy. Every member's sha256 is checked again at load
time.

## Splice-site prediction

```bash
loris predict --sequence ACGT... -o out.tsv                      # spliceai-loris, the default
loris predict -m spliceai-loris --fasta seqs.fa -o out.tsv.gz
loris predict -m pangolin-loris -g GRCh38.fa --region chr7:117,480,000-117,500,000:+ -o out.npz
loris predict -m splicebert-loris -g GRCh38.fa --bed regions.bed -o out.tsv
```

Regions are 1-based inclusive (`chrom:start-end[:strand]`, default `+`); BED is 0-based with
the strand in column 6. A region is tiled into consecutive output windows, each predicted from
its own input window (context read from the genome, N beyond the chromosome ends; sequences are
N-padded). On `-` the input is reverse-complemented and the output mapped back, so rows are in
forward coordinate order. Output: TSV with `name, chrom, pos, strand, donor, acceptor` (`pos`
1-based; sequence-local for `--sequence` / `--fasta`), or `.npz` with arrays `name, chrom,
start, strand` and `prob_<i>` = `(length, 2)` (donor, acceptor) per record.

## Variant scoring

```bash
loris score-vcf -m spliceai-loris -i in.vcf.gz -o out.vcf.gz -g GRCh38.fa -a gencode.gtf.gz            # delta
loris score-vcf -m spliceai-loris -i in.vcf.gz -o out.vcf.gz -g GRCh38.fa -a gencode.gtf.gz --mode exon
```

Every variant class is scored (SNV, MNV, deletion, insertion, delins; one entry per ALT of a
multi-allelic record). The alleles are trimmed of their shared prefix and suffix; on the ALT
haplotype a reference position keeps its coordinate before the change, is deleted inside the
removed bases and shifts by `len(ALT) − len(REF)` after it. Records whose REF does not match the
genome are written unchanged (with a warning in the log), as are symbolic / non-ACGT ALTs.

**`--mode delta`** (default): SpliceAI-style scores for each gene of the GTF whose span contains
POS, with the gene's strand. Positions within ±D (`-D`, default 50) of POS are compared between
REF and ALT (a deleted base has ALT P = 0; inserted bases are collapsed by maximum into the base
before them):

```
##INFO=<ID=LORIS,Number=.,Type=String,Description="... Format: ALT|GENE|DS_AG|DS_AL|DS_DG|DS_DL|DP_AG|DP_AL|DP_DG|DP_DL">
LORIS=T|GENE1|0.0012|0.4810|0.0003|0.0101|-12|2|31|-7
```

DS = maximum acceptor gain / loss and donor gain / loss, DP = its position relative to POS
(forward strand). All positions are read from one window centred on the variant. For SpliceAI /
Pangolin the loss at an annotated site equals the exon-mode change there (DS_AL = −ΔP); SpliceBERT's
output depends on where a base sits in its 900-nt window, so its delta-mode values can differ from
exon mode, which centres a window on each site.

**`--mode exon`**: the exact-site score of the manuscript for every exon of the GTF within D nt
of the variant:

```
DELTA = (P_donor^ALT − P_donor^REF) + (P_acceptor^ALT − P_acceptor^REF)
```

with each P read at the exon's annotated site (acceptor = first exon base, donor = last exon
base, transcript sense; the ALT read at the site's ALT coordinate, 0 when the site is deleted).
An exon end that is a transcript start or end in every GTF transcript is not a splice site and is
left out (`.`). Positive = stronger native sites = more inclusion predicted.

```
##INFO=<ID=LORIS,Number=.,Type=String,Description="... Format: ALT|GENE|EXON|DELTA|DELTA_ACCEPTOR|DELTA_DONOR">
LORIS=T|GENE1|2000-2100|-0.3120|-0.0042|-0.3078
```

`EXON` = exon start-end (1-based). Windows follow each model's own geometry, as in the
manuscript: SpliceAI / Pangolin read both sites from one 15,000-nt window centred on the variant
(a site outside its output window gets a window centred on the site); SpliceBERT reads each site
from a 900-nt window centred on it.

## Shuffle test

```bash
loris shuffle-test -m spliceai-loris --members m1 -e exons.bed -g GRCh37.fa -o out/spliceai-loris
loris shuffle-test -m spliceai-loris --members m1 -e shuffle_mrna.bed -g GRCh37.fa \
    --perm-table perms.tsv.gz -o out/spliceai-loris.mrna          # the manuscript's stop-free orders
```

For every exon of the BED (row order = `exon_index`), 3 nt at each end stay fixed; the span
between them, trimmed to a multiple of 3, is cut into k-nt blocks (k = 1–9; the `span mod k`
leftover held in place, at the 3′ end for replicates 0–4 and the 5′ end for 5–9) and the blocks
are permuted (10 replicates per k, order seeded by exon, k and replicate). P is read at the
annotated acceptor and donor, each from a window centred on the site. Block orders: unconstrained
(default), replayed from a table (`--perm-table`, columns `exon_id, k, replicate, seed,
span_start, span_end, chunk_order`), or sampled stop-free on the exon's CDS grid (`--stop-free`,
BED column 7 = exon-local CDS codon-start residue).

Outputs: `<out>.scores.tsv.gz` (`exon_id, exon_index, model, member, k, replicate, seed,
orig_donor_score, orig_acceptor_score, donor_score, acceptor_score`), `<out>.rpdpp.tsv` and a log.

R_PD/PP: with m(e, s, k) = mean over replicates of |ΔP| at exon e and site s,
`R_PD/PP = mean_{e,s} mean_{k∈{4,5,7,8}} m / mean_{e,s} mean_{k∈{3,6}} m`, with a 95 % CI from an
exon bootstrap (2,000 draws, seed 0). Reading-frame bias = log2 R_PD/PP.

## Python API

```python
import loris
from loris.genome import Genome
from loris.variants import score_exon_pairs, score_delta

model = loris.load_model("spliceai-loris", device="cuda")            # LorisModel, 5 members (default model)
p = loris.predict_sequence(model, "ACGT" * 3000)                       # (12000, 2) donor, acceptor
g = Genome("GRCh38.fa")
v = {"chrom": "chr10", "pos": 89010753, "ref": "G", "alt": "A", "strand": "+"}    # FAS exon 6
score_exon_pairs(model, g, [{**v, "acceptor_pos": 89010753, "donor_pos": 89010815}])
score_delta(model, g, [v], distance=50)

# shuffle test and reading-frame bias
loris.shuffle_exon(seq, k=4, replicate=0, exon_index=0)                # one block shuffle
r = loris.rpdpp(loris.shuffle_deltas(scores))                          # R_PD/PP of one model
d = loris.rpdpp_paired(loris.shuffle_deltas(base), loris.shuffle_deltas(ft))   # ΔR, paired bootstrap
loris.s3nt_corr("ATGGCC...")                                           # normalized 3-nt periodicity
```

`LorisModel.predict(codes)` maps `(B, input_len)` int codes (N/A/C/G/T = 0..4, transcript
orientation) to `(B, window, 2)` probabilities; output index j = input index j + flank.

## Tests

```bash
pytest                                                        # unit tests (toy model, no weights)
LORIS_WEIGHTS_DIR=/path/to/model_weights pytest tests/test_equivalence.py
```

The equivalence tests run only when the weights are found (`$LORIS_WEIGHTS_DIR`, else the
default weights folder; SpliceAI-LORIS falls back to the bundled copy, so its tests always run).

## Acknowledgements

The PyTorch SpliceAI-10k network in `src/loris/models.py` is based on
[SpliceAI](https://github.com/Illumina/SpliceAI) (Jaganathan et al., *Cell* 176, 535–548, 2019)
and [Pangolin](https://github.com/tkzeng/Pangolin) (Zeng and Li, *Genome Biology* 23, 103, 2022).

## Citation

Chen K, He C, Zhou J, Chen M. LORIS: learning from non-coding RNA reduces reading frame bias and
improves splice-variant prediction. *bioRxiv* (2026). <https://doi.org/10.64898/2026.12.14.773968>

Weights: Zenodo, <https://doi.org/10.5281/zenodo.25136445>.

## License

Code: academic research use only; see [`LICENSE`](LICENSE). The weights derive from SpliceAI,
Pangolin and SpliceBERT, whose terms also apply: see [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
The bundled SpliceAI-LORIS weights (`src/loris/model_weights/`) are CC BY-NC 4.0, like the
SpliceAI weights they were fine-tuned from (non-commercial use; licence texts in
`src/loris/model_weights/LICENSES/`).
