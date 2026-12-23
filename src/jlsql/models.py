"""Load a pinned model, and find the parts the readout needs."""

from dataclasses import dataclass

import torch
from torch import nn

from jlsql.config import load_pinned


@dataclass
class LoadedModel:
    key: str          # name in configs/pinned.yaml
    model_id: str     # the exact Hugging Face ID, checked against the lens
    revision: str
    hf: nn.Module
    tokenizer: object
    blocks: nn.ModuleList   # residual blocks; block i's output is "layer i"
    final_norm: nn.Module
    unembed: torch.Tensor   # [vocab, d_model]

    @property
    def n_layers(self) -> int:
        return len(self.blocks)

    @property
    def device(self) -> torch.device:
        return self.unembed.device


def wrap(key: str, model_id: str, revision: str, hf: nn.Module, tokenizer) -> LoadedModel:
    config = hf.config.get_text_config()
    if getattr(config, "final_logit_softcapping", None):
        raise NotImplementedError("models that soft-cap their logits are not supported")
    if hasattr(hf, "transformer"):                      # gpt2
        body, blocks, norm = hf.transformer, "h", "ln_f"
    else:                                               # Qwen, with or without the vision wrapper
        body, blocks, norm = getattr(hf.model, "language_model", hf.model), "layers", "norm"
    hf.eval().requires_grad_(False)
    return LoadedModel(
        key, model_id, revision, hf, tokenizer,
        getattr(body, blocks), getattr(body, norm), hf.get_output_embeddings().weight,
    )


def load_tokenizer(key: str):
    from transformers import AutoTokenizer

    pin = load_pinned()["models"][key]
    return AutoTokenizer.from_pretrained(pin["id"], revision=pin["revision"])


def load_model(key: str, *, device: str = "cpu") -> LoadedModel:
    """fp16 on the GPU (a T4 has no bf16), fp32 on the CPU."""
    from transformers import AutoModelForCausalLM

    pin = load_pinned()["models"][key]
    dtype = torch.float16 if device.startswith("cuda") else torch.float32
    hf = AutoModelForCausalLM.from_pretrained(
        pin["id"], revision=pin["revision"], dtype=dtype, device_map={"": device}
    )
    return wrap(key, pin["id"], pin["revision"], hf, load_tokenizer(key))
