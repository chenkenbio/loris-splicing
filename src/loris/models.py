"""LORIS networks and the ensemble predictor.

* :class:`SpliceAI`: the SpliceAI-10k residual dilated CNN of the LORIS checkpoints
  (SpliceAI-LORIS: BatchNorm eps 1e-3, the Keras value of the Illumina weights it started from;
  Pangolin-LORIS: the same network with eps 1e-5). The eps is read from each checkpoint.
  Based on SpliceAI (https://github.com/Illumina/SpliceAI) and Pangolin
  (https://github.com/tkzeng/Pangolin, ``pangolin/model.py``).
* :class:`SpliceBERT`: a HuggingFace BERT token classifier rebuilt from the ``hf_config`` stored
  in the checkpoint (``BertConfig(**hf_config)``), so neither the base SpliceBERT folder nor
  flash-attn is needed, and it runs on CPU.
* :class:`LorisModel`: the members of one released model + its window geometry;
  :meth:`LorisModel.predict` maps int-code windows to P(donor), P(acceptor).

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from .registry import ACCEPTOR, DEFAULT_MODEL, DONOR, ModelSpec, get_spec
from .weights import resolve_weights_dir, verify_member

LOGGER = logging.getLogger(__name__)


# --------------------------------------------------------------------------- SpliceAI-10k

class _ResBlock(nn.Module):
    """Pre-activation residual unit: (BN, ReLU, dilated conv) x 2 + identity."""

    def __init__(self, hidden: int, kernel: int, dilation_rate: int, bn_eps: float):
        super().__init__()
        pad = dilation_rate * (kernel - 1) // 2
        self.block1 = nn.Sequential(nn.BatchNorm1d(hidden, eps=bn_eps), nn.ReLU(),
                                    nn.Conv1d(hidden, hidden, kernel, dilation=dilation_rate,
                                              padding=pad))
        self.block2 = nn.Sequential(nn.BatchNorm1d(hidden, eps=bn_eps), nn.ReLU(),
                                    nn.Conv1d(hidden, hidden, kernel, dilation=dilation_rate,
                                              padding=pad))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block2(self.block1(x)) + x


class _Encoder(nn.Module):
    """Residual trunk with a dense 1x1 skip after every 4th unit."""

    def __init__(self, hidden: int, kernel_size: Sequence[int], dilation_rate: Sequence[int],
                 bn_eps: float):
        super().__init__()
        self.skip = nn.Conv1d(hidden, hidden, 1)
        self.resblocks = nn.ModuleList(_ResBlock(hidden, k, d, bn_eps)
                                       for k, d in zip(kernel_size, dilation_rate))
        n = len(kernel_size)
        self.taps = [i for i in range(n) if (i + 1) % 4 == 0 or i + 1 == n]
        self.convs = nn.ModuleList(nn.Conv1d(hidden, hidden, 1) for _ in self.taps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.skip(x)
        j = 0
        for i, block in enumerate(self.resblocks):
            x = block(x)
            if i in self.taps:
                h = h + self.convs[j](x)
                j += 1
        return h


class SpliceAI(nn.Module):
    """SpliceAI-10k: one-hot ``(B, 4, L)`` -> logits ``(B, L - 2 * flanking_size, 3)``.

    Parameters
    ----------
    config : dict
        The checkpoint's ``config`` (keys of the training code's ``SpliceAIConfig``). Only the
        variant of the LORIS checkpoints is supported: ``mode = "vanilla"``, ``norm = "batch"``,
        ``add_bn = False``.
    """

    def __init__(self, config: dict[str, Any]):
        super().__init__()
        if (config.get("mode", "vanilla"), config.get("norm", "batch"),
                config.get("add_bn", False)) != ("vanilla", "batch", False):
            raise ValueError(f"unsupported SpliceAI variant: {config}")
        hidden = int(config["hidden_size"])
        self.flanking_size = int(config["flanking_size"])
        self.embedding = nn.Conv1d(int(config.get("in_channels", 4)), hidden, 1)
        self.encoder = _Encoder(hidden, config["kernel_size"], config["atrous_rate"],
                                float(config["bn_eps"]))
        self.classifier = nn.Conv1d(hidden, int(config["num_classes"]), 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.encoder(self.embedding(x))
        if self.flanking_size > 0:
            h = h[:, :, self.flanking_size:-self.flanking_size]
        return self.classifier(h).permute(0, 2, 1)


# --------------------------------------------------------------------------- SpliceBERT

#: SpliceBERT vocabulary: [PAD]0 [UNK]1 [CLS]2 [SEP]3 [MASK]4 N5 A6 C7 G8 T9
_CLS, _SEP, _N, _A = 2, 3, 5, 6


class SpliceBERT(nn.Module):
    """SpliceBERT token classifier: one-hot ``(B, 4, L)`` -> logits ``(B, L - 2 * flank, 3)``.

    The one-hot columns are decoded to SpliceBERT ids (A/C/G/T = 6..9, all-zero = N = 5),
    wrapped as ``[CLS] ids [SEP]``; the two special positions are stripped after the forward.

    Parameters
    ----------
    hf_config : dict
        ``BertConfig.to_dict()`` stored in the checkpoint.
    flank : int
        Context positions cropped on each side of the output.
    """

    def __init__(self, hf_config: dict[str, Any], flank: int):
        super().__init__()
        try:
            from transformers import BertConfig, BertForTokenClassification
        except ImportError as err:  # pragma: no cover - depends on the environment
            raise ImportError("splicebert-loris needs transformers: "
                              "pip install 'loris-splicing[splicebert]'") from err
        cfg = BertConfig(**{**hf_config, "output_hidden_states": False})
        self.bert = BertForTokenClassification(cfg)
        self.flanking_size = int(flank)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, _, length = x.shape
        ids = (x.argmax(dim=1) + _A).masked_fill(x.sum(dim=1) == 0, _N)
        ids = torch.cat([torch.full((b, 1), _CLS, dtype=ids.dtype, device=ids.device), ids,
                         torch.full((b, 1), _SEP, dtype=ids.dtype, device=ids.device)], dim=1)
        logits = self.bert(input_ids=ids, attention_mask=torch.ones_like(ids)).logits[:, 1:-1]
        return logits[:, self.flanking_size:length - self.flanking_size]


# --------------------------------------------------------------------------- loading

def load_checkpoint(path: str, flank: int | None = None) -> nn.Module:
    """Rebuild one LORIS network from its checkpoint, in eval mode on the CPU.

    Parameters
    ----------
    path : str
        One member's ``.pt`` file (a dict with ``config`` and ``state_dict``).
    flank : int, optional
        SpliceBERT only: context cropped per side (default: the checkpoint's ``flanking_size``).

    Returns
    -------
    torch.nn.Module
        :class:`SpliceAI` or :class:`SpliceBERT` (chosen by the config).
    """
    payload = torch.load(path, map_location="cpu", weights_only=True)
    config = payload["config"]
    if "hf_config" in config:
        net: nn.Module = SpliceBERT(config["hf_config"],
                                    config.get("flanking_size", 0) if flank is None else flank)
    else:
        net = SpliceAI(config)
    net.load_state_dict(payload["state_dict"])
    return net.eval()


class LorisModel:
    """The members of one model, averaged at inference, with the model's window geometry.

    Parameters
    ----------
    spec : ModelSpec
        Geometry (``input_len``, ``flank``) and name.
    members : sequence of torch.nn.Module
        Networks mapping one-hot ``(B, 4, input_len)`` to logits ``(B, window, 3)``.
    member_names : sequence of str
        Their names (``m1`` ...).
    device : str, default "cpu"
        Torch device.
    fp16 : bool, default False
        fp16 autocast on CUDA (the manuscript's scoring precision). Default strict fp32 (TF32
        disabled for convolutions and matmuls).
    batch_size : int, optional
        Windows per forward pass (default 32 for SpliceAI / Pangolin, 64 for SpliceBERT).
    """

    def __init__(self, spec: ModelSpec, members: Sequence[nn.Module], member_names: Sequence[str],
                 device: str = "cpu", fp16: bool = False, batch_size: int | None = None):
        if not members:
            raise ValueError(f"{spec.name}: no members")
        self.spec = spec
        self.member_names = list(member_names)
        self.device = torch.device(device)
        self.members = [m.to(self.device).eval() for m in members]
        self.fp16 = fp16 and self.device.type == "cuda"
        self.batch_size = batch_size or (64 if spec.arch == "splicebert" else 32)
        if not self.fp16:
            torch.backends.cudnn.allow_tf32 = False
            torch.backends.cuda.matmul.allow_tf32 = False
        self._onehot = torch.from_numpy(
            np.concatenate([np.zeros((1, 4), np.float32), np.eye(4, dtype=np.float32)])
        ).to(self.device)

    @property
    def name(self) -> str:
        return self.spec.name

    @property
    def input_len(self) -> int:
        return self.spec.input_len

    @property
    def flank(self) -> int:
        return self.spec.flank

    @property
    def window(self) -> int:
        return self.spec.window

    def __repr__(self) -> str:
        return (f"LorisModel({self.name}, members={self.member_names}, device={self.device}, "
                f"fp16={self.fp16})")

    @torch.no_grad()
    def predict(self, codes: np.ndarray) -> np.ndarray:
        """P(donor), P(acceptor) over the output window of each input window.

        Parameters
        ----------
        codes : numpy.ndarray
            ``(B, input_len)`` int codes (N/A/C/G/T = 0..4), transcript orientation.

        Returns
        -------
        numpy.ndarray
            ``(B, window, 2)`` float32, columns donor, acceptor (mean of the member softmax
            probabilities); output index ``j`` = input index ``j + flank``.
        """
        codes = np.asarray(codes)
        if codes.ndim != 2 or codes.shape[1] != self.input_len:
            raise ValueError(f"expected (B, {self.input_len}) codes, got {codes.shape}")
        out = np.empty((codes.shape[0], self.window, 2), dtype=np.float32)
        for lo in range(0, codes.shape[0], self.batch_size):
            ids = torch.from_numpy(codes[lo:lo + self.batch_size]).to(self.device)
            x = self._onehot[ids].transpose(1, 2).contiguous()          # (b, 4, L)
            acc = torch.zeros(ids.shape[0], self.window, 2, device=self.device)
            for m in self.members:
                with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=self.fp16):
                    logits = m(x)
                acc += torch.softmax(logits.float(), dim=-1)[..., [DONOR, ACCEPTOR]]
            out[lo:lo + ids.shape[0]] = (acc / len(self.members)).cpu().numpy()
        return out


def load_model(name: str = DEFAULT_MODEL, weights_dir: str | None = None,
               members: Sequence[str] | None = None, device: str = "cpu", fp16: bool = False,
               batch_size: int | None = None) -> LorisModel:
    """Load a released LORIS model (every member, or a subset), checking each file's sha256.

    Parameters
    ----------
    name : str, default "spliceai-loris"
        ``spliceai-loris`` (bundled with the package), ``pangolin-loris`` or
        ``splicebert-loris``.
    weights_dir : str, optional
        Folder holding ``<name>/<name>.<member>.pt`` (default ``$LORIS_HOME``, else
        ``~/.cache/loris``; ``loris download`` fills it). A bundled model (SpliceAI-LORIS) the
        folder lacks is read from the copy bundled with the package, for any folder.
    members : sequence of str, optional
        Member subset (default all; e.g. ``["m1"]`` for the shuffle-test weight of the figures).
    device : str, default "cpu"
        Torch device.
    fp16 : bool, default False
        fp16 autocast on CUDA.
    batch_size : int, optional
        Windows per forward pass.

    Returns
    -------
    LorisModel
    """
    spec = get_spec(name)
    root = resolve_weights_dir(weights_dir, name)
    names = list(spec.members) if members is None else list(members)
    unknown = [m for m in names if m not in spec.members]
    if unknown:
        raise KeyError(f"{name}: unknown members {unknown}; choose from {list(spec.members)}")
    nets = [load_checkpoint(str(verify_member(spec, m, root)), flank=spec.flank) for m in names]
    LOGGER.info("loaded %s members %s from %s", name, names, root)
    return LorisModel(spec, nets, names, device=device, fp16=fp16, batch_size=batch_size)


def default_device() -> str:
    """``cuda`` when available, else ``cpu``."""
    return "cuda" if torch.cuda.is_available() else "cpu"
