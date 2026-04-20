"""Model + tokenizer loaders for HF bf16, AWQ, and GGUF paths."""
from __future__ import annotations

from typing import Any

from .config import HF_TOKEN, MODELS, ModelSpec, device


def _hf_bf16(spec: ModelSpec, attn_implementation: str | None = None) -> tuple[Any, Any]:
    """Load model + tokenizer following official HF usage (minus multimodal bits we don't use).

    Gemma 4's official snippet uses AutoProcessor, which wraps a text tokenizer + image/video/audio
    processors. For this project we only send text, so we use AutoTokenizer directly — its
    `apply_chat_template` is identical to the processor's for text-only messages, and we avoid a
    torchvision/torchaudio dependency.
    `dtype="auto"` respects the model card's recommended dtype.
    `attn_implementation="eager"` is required when you want to read `output_attentions` (E6).
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(spec.repo, token=HF_TOKEN)
    kwargs = {
        "token": HF_TOKEN,
        "dtype": "auto",
        "device_map": "auto",
        "low_cpu_mem_usage": True,
    }
    if attn_implementation:
        kwargs["attn_implementation"] = attn_implementation
    model = AutoModelForCausalLM.from_pretrained(spec.repo, **kwargs)
    model.eval()
    return model, tok


def _gguf(spec: ModelSpec) -> tuple[Any, Any]:
    from huggingface_hub import hf_hub_download
    from llama_cpp import Llama

    if not spec.gguf_file:
        raise ValueError(f"{spec.key} missing gguf_file")
    path = hf_hub_download(repo_id=spec.repo, filename=spec.gguf_file, token=HF_TOKEN)
    llm = Llama(model_path=path, n_gpu_layers=-1, n_ctx=4096, logits_all=False, verbose=False)
    return llm, llm  # llama-cpp-python exposes tokenize/detokenize on the Llama object itself


def load(key: str, attn_implementation: str | None = None) -> tuple[Any, Any]:
    spec = MODELS[key]
    if spec.kind == "hf_bf16":
        return _hf_bf16(spec, attn_implementation=attn_implementation)
    if spec.kind == "gguf":
        return _gguf(spec)
    raise ValueError(f"unknown kind {spec.kind!r}")


def load_tokenizer_only(key: str) -> Any:
    """E1 and E2 need the tokenizer alone — no GPU cost."""
    spec = MODELS[key]
    if spec.kind == "gguf":
        raise ValueError("GGUF tokenizer-only not supported — load HF-equivalent tokenizer instead.")
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(spec.repo, token=HF_TOKEN)
