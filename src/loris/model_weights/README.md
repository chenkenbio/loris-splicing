# Bundled LORIS weights: SpliceAI-LORIS

The 5 SpliceAI-LORIS members (`spliceai-loris/spliceai-loris.m1.pt` ... `m5.pt`, 2.9 MB each) and
their `config.json`, copied byte for byte from the Zenodo deposit
([10.5281/zenodo.25136445](https://doi.org/10.5281/zenodo.25136445), `model_weights.tar.gz`).
`SHA256SUMS` lists their sha256 (`sha256sum -c SHA256SUMS`); `loris` checks every member against
the registry at load time. SpliceAI-LORIS is the default model; `loris` reads it from this folder
whenever the weights directory (`$LORIS_HOME`, default `~/.cache/loris`, or `--weights-dir`) has
no `spliceai-loris/`. The folder also works as a `--weights-dir`.

Pangolin-LORIS and SpliceBERT-LORIS are not bundled: `loris download` (or download
`model_weights.tar.gz` manually) fetches them from the same Zenodo record.

## Licence

SpliceAI-LORIS is a modified version of the SpliceAI models `spliceai1.h5` ... `spliceai5.h5`
(Copyright (c) 2013-2018 Illumina, Inc.; Jaganathan et al., *Cell* 2019), converted to PyTorch and
fine-tuned on GENCODE lncRNA splice sites by Ken Chen. Like SpliceAI's weights, it is released
under **CC BY-NC 4.0**: non-commercial use only; commercial use needs a licence from Illumina, Inc.
Licence texts: `LICENSES/CC-BY-NC-4.0.txt` and `LICENSES/SpliceAI.LICENSE.txt` (from
https://github.com/Illumina/SpliceAI, commit `03f4243`).

## Citation

Chen K, He C, Zhou J, Chen M. LORIS: learning from non-coding RNA reduces reading frame bias and
improves splice-variant prediction. *bioRxiv* (2026). https://doi.org/10.64898/2026.12.14.773968
