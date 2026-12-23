"""Lenses behind one interface.

A lens answers: "if the model stopped at layer L, what would it be about to say?" It maps
the activation h at layer L into the final layer's space; the model's own final norm and
unembedding then turn that into token scores.

  logit lens            use h unchanged
  J-lens, J++, R-lens   multiply h by a fixed matrix J_L, the average effect of layer L on the
                        final layer. They differ in how J_L was fitted, not how it is applied.
"""

import hashlib
from abc import ABC, abstractmethod

import torch
import yaml

from jlsql.config import load_pinned
from jlsql.models import LoadedModel


class LensMismatch(ValueError):
    """The lens was fitted for a different model, or the file is not the pinned one."""


class Lens(ABC):
    name: str

    @abstractmethod
    def transport(self, h: torch.Tensor, layer: int) -> torch.Tensor:
        """Map activations [..., d_model] at `layer` into the final layer's space."""


class LogitLens(Lens):
    name = "logit"

    def transport(self, h, layer):
        return h


class MatrixLens(Lens):
    """J-lens, J++ or R-lens: one [d_model, d_model] matrix for every layer but the last."""

    def __init__(self, name: str, matrices: dict[int, torch.Tensor]):
        self.name = name
        self.matrices = matrices  # stays fp16 on the CPU; one layer at a time goes to the GPU

    def transport(self, h, layer):
        return h @ self.matrices[layer].to(h.device, h.dtype).T


def check_lens(model_id: str, n_layers: int, d_model: int, config: dict, checkpoint: dict) -> None:
    """Raise LensMismatch unless this lens was fitted on exactly this model."""
    fitted_on = config.get("hf_model_name")
    if fitted_on != model_id:
        raise LensMismatch(f"lens was fitted on {fitted_on!r}, but the model is {model_id!r}")
    if checkpoint["d_model"] != d_model:
        raise LensMismatch(f"lens width {checkpoint['d_model']} != model width {d_model}")
    if sorted(checkpoint["J"]) != list(range(n_layers - 1)):
        raise LensMismatch(f"lens layers {sorted(checkpoint['J'])} don't fit a {n_layers}-layer model")
    target = config.get("fit", {}).get("target_layer")
    if target not in (None, n_layers - 1):
        raise LensMismatch(f"lens maps to layer {target}, not the final layer {n_layers - 1}")


def load_lens(m: LoadedModel, name: str, *, pinned: dict | None = None) -> Lens:
    """Load "logit", or a pinned lens file, after checking its hash and its model ID."""
    from huggingface_hub import hf_hub_download

    if name == "logit":
        return LogitLens()
    pinned = pinned or load_pinned()
    entry, repo = pinned["lenses"][m.key][name], pinned["lens_repo"]
    path = hf_hub_download(repo["id"], entry["file"], revision=repo["revision"])
    with open(path, "rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if digest != entry["sha256"]:
        raise LensMismatch(f"{entry['file']} has sha256 {digest}, not the pinned {entry['sha256']}")
    # The .pt file does not name its model; the config.yaml next to it does.
    config_file = entry["file"].rsplit("/", 1)[0] + "/config.yaml"
    config_path = hf_hub_download(repo["id"], config_file, revision=repo["revision"])
    with open(config_path, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    check_lens(m.model_id, m.n_layers, m.unembed.shape[1], config, checkpoint)
    return MatrixLens(name, checkpoint["J"])
