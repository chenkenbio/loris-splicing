"""Registry of the released LORIS models: members, weight files, window geometry, download.

Every model outputs, per position, a softmax over three channels ``{0: none, 1: donor,
2: acceptor}`` (donor = last exonic base, acceptor = first exonic base, transcript sense).
This is not Illumina SpliceAI's order ``{none, acceptor, donor}``. An ensemble is the mean of
its members' softmax probabilities.

Window geometry: a model reads ``input_len`` nt and predicts the central
``input_len - 2 * flank`` positions (the "output window"); the ``flank`` nt on each side are
context only.

=================  ======================  ========  =====  ============
model              members                 input     flank  output
=================  ======================  ========  =====  ============
spliceai-loris     m1 .. m5                15,000    5,000  5,000
pangolin-loris     r{1,2,3}t{0,2,4,6} (12)  15,000    5,000  5,000
splicebert-loris   seed2020 .. seed2024    900       300    300
=================  ======================  ========  =====  ============

Weight files are ``<model>/<model>.<member>.pt`` inside the weights directory (the layout of the
``model_weights/`` folder in the Zenodo tarball ``model_weights.<model>.tar.gz`` and in the
manuscript).

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

from dataclasses import dataclass

#: softmax channel order shared by every LORIS model
CHANNELS: dict[int, str] = {0: "none", 1: "donor", 2: "acceptor"}
DONOR, ACCEPTOR = 1, 2

#: Zenodo record of the weights (placeholders until the DOI is minted)
DOI: str | None = None              # e.g. "10.5281/zenodo.XXXXXXX"
ZENODO_RECORD: str | None = None    # e.g. "https://zenodo.org/records/XXXXXXX"

#: sha256 of each Zenodo tarball ``model_weights.<model>.tar.gz`` (``None``: not checked; fill in
#: after the final pack). The member file sha256 are in :data:`MODELS`.
TARBALL_SHA256: dict[str, str | None] = {
    "spliceai-loris": "4c658047f91891eaa59ce114d59c8f130dfb47759694e9384097171f5daea425",
    "pangolin-loris": "0523733ecdbed8b3e1054b4696b41736214df709b98c829a12cf809effe583f9",
    "splicebert-loris": "43cab6cb384bc395956711dfc137984bf26b97e4ef280771e70da4dd8e68a668",
}


@dataclass(frozen=True)
class ModelSpec:
    """One released LORIS model.

    Attributes
    ----------
    name : str
        Model name (``spliceai-loris``, ``pangolin-loris``, ``splicebert-loris``).
    arch : str
        ``spliceai`` (SpliceAI-10k residual dilated CNN) or ``splicebert`` (BERT).
    members : dict
        Member name -> sha256 of ``<name>/<name>.<member>.pt``.
    input_len : int
        Input length (nt).
    flank : int
        Context nt on each side of the output window.
    tarball_sha256 : str or None
        sha256 of the Zenodo tarball (from :data:`TARBALL_SHA256`).
    """

    name: str
    arch: str
    members: dict[str, str]
    input_len: int
    flank: int
    tarball_sha256: str | None = None

    @property
    def window(self) -> int:
        """Output window length (positions predicted per input)."""
        return self.input_len - 2 * self.flank

    @property
    def tarball(self) -> str:
        """Zenodo file name of the weights."""
        return f"model_weights.{self.name}.tar.gz"

    @property
    def url(self) -> str | None:
        """Download URL of the tarball (``None`` until the Zenodo record exists)."""
        if ZENODO_RECORD is None:
            return None
        return f"{ZENODO_RECORD}/files/{self.tarball}?download=1"

    def member_file(self, member: str) -> str:
        """Weight file of one member, relative to the weights directory."""
        return f"{self.name}/{self.name}.{member}.pt"


MODELS: dict[str, ModelSpec] = {
    "spliceai-loris": ModelSpec(
        name="spliceai-loris",
        arch="spliceai",
        members={
            "m1": "580b84e05af5f8f28010d2f9eb798137d501997325a4757eeeeb9346ea4409d1",
            "m2": "31b628997a0c0c37b1a39e9a94a699104bc30ac21a52ec72e6ed964c6cd25806",
            "m3": "96401c44d2efedeaeab81bec30db773d59beead88fd6529e995392f89ff7d863",
            "m4": "50fb24e299d34f0fb65d3b7fd04bc9204ad047b5e2b96c62c232b16aab3ec0c1",
            "m5": "7b116eb04f42329792d9c3d801a18e99ffaabd900014a50b25747ac76a52b78d",
        },
        input_len=15000,
        flank=5000,
        tarball_sha256=TARBALL_SHA256["spliceai-loris"],
    ),
    "pangolin-loris": ModelSpec(
        name="pangolin-loris",
        arch="spliceai",
        members={
            "r1t0": "32d7caf77f57514161c90a966246d310a729742c70f87693c59e3887579b7e14",
            "r1t2": "3baff6a19d4e19c068e6823f206a1490e0ce575feec83bf733191c65037826db",
            "r1t4": "54216fcfd238a4d297818d77c34634f8a686b8d6195bbdf76e37daf2f4a20fc9",
            "r1t6": "09e381fdd5b4b45388f698c72083ff31ebd1213ee339d7e40552cea8e875cdd6",
            "r2t0": "8753f6528f3c336de2cf6595d5a4c21fc8dc9daf5ecb50d41b5ecea0e79996b6",
            "r2t2": "9becb56b4a5802cb113b77d1208e75c03f093864c454ba23ec015ab23ef1f91f",
            "r2t4": "de69e95faa2beb3312719fc31a8f6a8d339e7b64b3d26622bd62ba06265293e2",
            "r2t6": "26c6be86964bc3efc6764db69f659fb6ba6f1b601c354a102f3e63ec247189f5",
            "r3t0": "c72f934ff291a5955074dbf40183fd49ce54f1649373bdab74fed68ef3e02a21",
            "r3t2": "942abf59055e51bf0d63dfcbba02dd9050935eea74d8973628ab22ec408fca7f",
            "r3t4": "52fa45be8f97db659323664275e63f74710a9c61106cd3be3391cda8952290cc",
            "r3t6": "7e4f8ecd432f3294d8d1bf251822bdbd79f43dea5f0f5607a11a70d8ada64c1a",
        },
        input_len=15000,
        flank=5000,
        tarball_sha256=TARBALL_SHA256["pangolin-loris"],
    ),
    "splicebert-loris": ModelSpec(
        name="splicebert-loris",
        arch="splicebert",
        members={
            "seed2020": "5f052a066b2c30d6e109bac188c93bd45736a86b9b96205e2b7b294eff03cc65",
            "seed2021": "51d3b0c4310e3b19d971bb6f10d8731a4fb59c490383a88b3b011b52d82e6b02",
            "seed2022": "20dfa070155630581f4180533703ee5da6387efe5e0e4ea9ca38e1cb93911f95",
            "seed2023": "9d5ce1cdfca0bd19943fcf735ffcc41bc4cf3a97957d8e4275207ca9bf70d1b8",
            "seed2024": "514e07d41eb6c3bd014df2d94ed96620d2ed31a5e71f5d58e0e5f4e7188e73b9",
        },
        input_len=900,
        flank=300,
        tarball_sha256=TARBALL_SHA256["splicebert-loris"],
    ),
}


def get_spec(name: str) -> ModelSpec:
    """Return the :class:`ModelSpec` of a model name (raises ``KeyError`` with the choices)."""
    if name not in MODELS:
        raise KeyError(f"unknown model {name!r}; choose from {sorted(MODELS)}")
    return MODELS[name]
