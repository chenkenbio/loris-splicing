# Third-party notices

## Code

The code in this repository (`src/loris/`, `tests/`) was written by the author (Ken Chen) and is
distributed under the terms in [`LICENSE`](LICENSE). The SpliceAI-10k network in
`src/loris/models.py` is a PyTorch implementation based on SpliceAI
(<https://github.com/Illumina/SpliceAI>; Jaganathan et al., 2019) and Pangolin
(<https://github.com/tkzeng/Pangolin>, `pangolin/model.py`; Zeng and Li, 2022). The SpliceBERT
network is built at run time from the HuggingFace `transformers` BERT classes with the
configuration stored in each checkpoint.

## Model weights

The SpliceAI-LORIS weights are bundled in this repository (`src/loris/model_weights/`, with the
licence texts in its `LICENSES/`); the Pangolin-LORIS and SpliceBERT-LORIS weights are not, and
`loris download` fetches them from Zenodo (<https://doi.org/10.5281/zenodo.25136445>,
`model_weights.tar.gz`). Each LORIS model was fine-tuned on GENCODE lncRNA splice sites, starting
from a published model, so the terms of that model also apply to the LORIS weights derived from it:

| LORIS weights | derived from | terms of the base model |
|---|---|---|
| SpliceAI-LORIS (`spliceai-loris`, 5 members) | SpliceAI (Jaganathan et al., 2019; Illumina), members initialised from `spliceai1.h5` ... `spliceai5.h5` | CC BY-NC 4.0 (model weights): non-commercial use; commercial use needs a licence from Illumina |
| Pangolin-LORIS (`pangolin-loris`, 12 members) | Pangolin (Zeng and Li, 2022), trunk initialised from the published `final.<r>.<t>.3.v2` networks | GPL-3.0 (Pangolin repository, which distributes the weights) |
| SpliceBERT-LORIS (`splicebert-loris`, 5 members) | SpliceBERT (Chen et al., 2024), `SpliceBERT.1024nt` and its published SpliceAI-GTEx fine-tunes | BSD 3-Clause |

These are the terms stated in each base model's repository; check them before redistributing
or using the weights, in particular for commercial use.
