"""Shared utility helpers for text normalization, IO, and GPU memory cleanup."""

import gc
import json
import re
import unicodedata
from pathlib import Path
from typing import Any
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .config import ExperimentConfig


SUMMARY_PREFIX_RE = re.compile(
    r"^\s*(?:(?:bản\s+)?tóm tắt|(?:bản\s+)?dịch(?:\s+tiếng\s+việt)?|tiếng\s+việt|"
    r"description|output|summary|german|translation|corrected(?:\s+sentence)?)\s*[:：]\s*",
    flags=re.I,
)


def normalize_text(text: str) -> str:
    """Normalize Vietnamese text to Unicode NFC and collapse whitespace."""
    return " ".join(unicodedata.normalize("NFC", text).split())


def clean_summary(text: str) -> str:
    """Strip common 'Tóm tắt:' prefixes and normalize spacing."""
    return normalize_text(SUMMARY_PREFIX_RE.sub("", text))


def atomic_write_json(path: Path, payload: Any) -> None:
    """Write JSON atomically so interrupted runs never corrupt cache files."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def release_memory(device: torch.device) -> None:
    """Free Python and CUDA memory between model stages."""
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def load_tokenizer(cfg: ExperimentConfig, model_id: str, revision: str | None):
    """Load tokenizer with left-padding for batched autoregressive generation."""
    location = cfg.resolve_model_location(model_id)
    kwargs = {"padding_side": "left"}
    if location == model_id and revision:
        kwargs["revision"] = revision
    tok = AutoTokenizer.from_pretrained(location, **kwargs)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return tok


def load_causal_lm(cfg: ExperimentConfig, model_id: str, revision: str | None):
    """Load Causal LM checkpoint onto the configured device and dtype."""
    location = cfg.resolve_model_location(model_id)
    kwargs = {
        "torch_dtype": cfg.dtype,
        "device_map": {"": str(cfg.device)},
        "use_safetensors": True,
    }
    if location == model_id and revision:
        kwargs["revision"] = revision
    return AutoModelForCausalLM.from_pretrained(location, **kwargs)


def format_chat_prompt(tokenizer, messages) -> str:
    """Apply chat template with generation prompt enabled."""
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )


@torch.inference_mode()
def generate_texts(
    model,
    tokenizer,
    prompts,
    device: torch.device,
    max_new_tokens: int,
    sample: bool = False,
    count: int = 1,
    temperature: float = 0.8,
    top_p: float = 0.9,
    num_beams: int = 1,
):
    """Batched generation returning cleaned Vietnamese summaries."""
    inputs = tokenizer(
        prompts, padding=True, add_special_tokens=False, return_tensors="pt"
    ).to(device)
    kwargs = dict(
        do_sample=sample,
        max_new_tokens=max_new_tokens,
        num_return_sequences=count,
        pad_token_id=tokenizer.pad_token_id,
        use_cache=True,
    )
    if sample:
        kwargs.update(temperature=temperature, top_p=top_p, top_k=0)
    elif num_beams > 1:
        kwargs.update(num_beams=num_beams, early_stopping=True)

    output = model.generate(**inputs, **kwargs)
    generated = output[:, inputs["input_ids"].shape[-1] :]
    decoded = tokenizer.batch_decode(generated, skip_special_tokens=True)
    return [clean_summary(text) for text in decoded]
