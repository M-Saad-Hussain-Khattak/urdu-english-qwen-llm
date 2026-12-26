"""Load any model we evaluate from one string spec:
  "Qwen/Qwen2.5-0.5B"                         a hub id or a merged checkpoint folder
  "Qwen/Qwen2.5-0.5B::runs/cpt_ur75/final"    base + LoRA adapter (not merged)
"""
import torch


def load_model(spec: str, dtype=None, device=None):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if dtype is None:
        dtype = torch.float16 if device == "cuda" else torch.float32
    if "::" in spec:
        base, adapter = spec.split("::", 1)
        from peft import PeftModel
        model = AutoModelForCausalLM.from_pretrained(base, dtype=dtype, attn_implementation="sdpa")
        model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
        tok_src = adapter
    else:
        model = AutoModelForCausalLM.from_pretrained(spec, dtype=dtype, attn_implementation="sdpa")
        tok_src = spec
    tok = AutoTokenizer.from_pretrained(tok_src)
    if tok.pad_token is None:
        tok.pad_token = "<|endoftext|>"
    model.to(device).eval()
    return model, tok


def parse_models(items):
    """['name=spec', ...] -> dict name -> spec"""
    out = {}
    for it in items:
        name, spec = it.split("=", 1)
        out[name] = spec
    return out
