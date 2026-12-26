"""Merge a LoRA adapter into its base model and save a standalone fp16 checkpoint.

  python -m src.merge_lora --base Qwen/Qwen2.5-0.5B --adapter runs/cpt_ur75/final --out runs/cpt_ur75/merged
"""
import argparse
import os

import torch

from .common import init_im_end_from_eot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="model the adapter was trained on (hub id or folder)")
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dtype", default="float16", choices=["float16", "bfloat16", "float32"])
    args = ap.parse_args()

    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    # the tokenizer saved with the adapter carries the SFT end-of-turn settings
    tok_src = args.adapter if os.path.exists(os.path.join(args.adapter, "tokenizer_config.json")) else args.base
    tok = AutoTokenizer.from_pretrained(tok_src)
    model = AutoModelForCausalLM.from_pretrained(args.base, dtype=torch.float32)
    if tok.eos_token == "<|im_end|>":          # SFT adapter: same <|im_end|> init as in train_sft
        init_im_end_from_eot(model, tok)
    model = PeftModel.from_pretrained(model, args.adapter)
    model = model.merge_and_unload()
    model = model.to(getattr(torch, args.dtype))
    if tok.eos_token == "<|im_end|>":
        model.generation_config.eos_token_id = [tok.convert_tokens_to_ids("<|im_end|>"),
                                                tok.convert_tokens_to_ids("<|endoftext|>")]
        model.generation_config.pad_token_id = tok.convert_tokens_to_ids("<|endoftext|>")
    os.makedirs(args.out, exist_ok=True)
    model.save_pretrained(args.out, safe_serialization=True)
    tok.save_pretrained(args.out)
    print("merged model saved to", args.out)


if __name__ == "__main__":
    main()
