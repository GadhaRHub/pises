"""The network of the feature region detector (Echo_detector_ML_2.ipynb, cells 8 and 12).

A 1D U-Net with a bidirectional GRU at the bottom. Input (batch, 2, n):
trace / RMS and t / 1000. Output (batch, 2, n) logits: echo region and forward
crossing. The weights are the ``state_dict`` saved by ``train_band_net``
(e.g. ``echo_band_best.pt``).

PyTorch is imported only when a model is loaded, so PiSES runs without it;
the Detector tab then says how to install it.
"""
from __future__ import annotations

import numpy as np

from . import core

# Network settings (must match the trained weights)
N_FIRST = 16
N_DOWN = 4
GRU_HIDDEN = 64
KERNEL = 7
W_MAX = 128
C_OUT = 2
DROPOUT = 0.1


def torch_available() -> bool:
    try:
        import torch  # noqa: F401
    except Exception:
        return False
    return True


def _build_classes():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class ConvBlock(nn.Module):
        def __init__(self, c_in, c_out, kernel=KERNEL):
            super().__init__()
            pad = kernel // 2
            self.conv1 = nn.Conv1d(c_in, c_out, kernel, padding=pad)
            self.norm1 = nn.GroupNorm(4, c_out)
            self.conv2 = nn.Conv1d(c_out, c_out, kernel, padding=pad)
            self.norm2 = nn.GroupNorm(4, c_out)

        def forward(self, x):
            x = F.gelu(self.norm1(self.conv1(x)))
            return F.gelu(self.norm2(self.conv2(x)))

    class EchoNetD(nn.Module):
        """EchoNet with dropout at the bottom (EchoNetD of the notebook). The
        weights of EchoNet and EchoNetD are interchangeable."""

        def __init__(self, c_in=2, c_out=C_OUT, n_first=N_FIRST, n_down=N_DOWN, gru_hidden=GRU_HIDDEN,
                     dropout=DROPOUT):
            super().__init__()
            self.n_down = n_down
            widths = [min(n_first * 2 ** k, W_MAX) for k in range(n_down + 1)]
            self.widths = widths
            self.enc = nn.ModuleList()
            c_prev = c_in
            for w in widths:
                self.enc.append(ConvBlock(c_prev, w))
                c_prev = w
            self.gru = nn.GRU(widths[-1], gru_hidden, batch_first=True, bidirectional=True)
            self.gru_proj = nn.Conv1d(2 * gru_hidden, widths[-1], 1)
            self.up = nn.ModuleList()
            self.dec = nn.ModuleList()
            for k in range(n_down, 0, -1):
                self.up.append(nn.ConvTranspose1d(widths[k], widths[k - 1], 2, stride=2))
                self.dec.append(ConvBlock(2 * widths[k - 1], widths[k - 1]))
            self.head = nn.Conv1d(widths[0], c_out, 1)
            self.drop = nn.Dropout(dropout)

        def forward(self, x):
            n = x.shape[-1]
            pad = (-n) % (2 ** self.n_down)
            x = F.pad(x, (0, pad), mode="replicate")
            skips = []
            for k in range(self.n_down):
                x = self.enc[k](x)
                skips.append(x)
                x = F.max_pool1d(x, 2)
            x = self.enc[self.n_down](x)
            x = self.drop(x)
            g, _ = self.gru(x.transpose(1, 2))
            g = self.drop(g)
            x = x + self.gru_proj(g.transpose(1, 2))
            for j in range(self.n_down):
                x = self.up[j](x)
                x = torch.cat([x, skips[self.n_down - 1 - j]], dim=1)
                x = self.dec[j](x)
            return self.head(x)[..., :n]

    return EchoNetD


_CLASSES = None


def EchoNetD(**kwargs):
    """A new (untrained) network."""
    global _CLASSES
    if _CLASSES is None:
        _CLASSES = _build_classes()
    return _CLASSES(**kwargs)


def pick_device() -> str:
    import torch

    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return "xpu"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


class Detector:
    """A loaded network, ready to run on traces."""

    def __init__(self, net, path: str, device: str):
        self.net = net
        self.path = path
        self.device = device

    @property
    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.net.parameters())

    def probabilities(self, t, x) -> np.ndarray:
        """(2, n) probabilities for one prepared trace (as run_detector)."""
        import torch

        inp = core.network_input(t, x)
        with torch.no_grad():
            out = self.net(torch.from_numpy(inp)[None].to(self.device))
            return torch.sigmoid(out).cpu().numpy()[0]


def load_detector(path: str, device: str = "auto") -> Detector:
    """Load the weights saved by the notebook (a state_dict, or a checkpoint
    dict holding one under 'state_dict' / 'model_state_dict' / 'model')."""
    import torch

    if device == "auto":
        device = pick_device()
    try:
        state = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:                      # older PyTorch
        state = torch.load(path, map_location="cpu")
    if isinstance(state, dict):
        for key in ("state_dict", "model_state_dict", "model"):
            if key in state and isinstance(state[key], dict):
                state = state[key]
                break
    if not isinstance(state, dict):
        raise ValueError("the file does not hold network weights (a state_dict)")
    state = {k.removeprefix("module.").removeprefix("_orig_mod."): v for k, v in state.items()}
    net = EchoNetD()
    missing, unexpected = net.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise ValueError("these weights do not fit the detector network (EchoNetD).\n"
                         f"missing: {', '.join(missing[:6]) or '-'}\nunexpected: {', '.join(unexpected[:6]) or '-'}")
    net.to(device)
    net.eval()
    return Detector(net, path, device)
