"""Shared constants and helpers used by every stage of the pipeline."""
import json
import os
import random

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
RESULTS = os.path.join(ROOT, "results")

BASE_MODEL = "Qwen/Qwen2.5-0.5B"
INSTRUCT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"

# One system prompt for every chat model we compare (base, official instruct, ours),
# so differences in language behaviour come from the weights, not the prompt.
SYSTEM_PROMPT = (
    "You are a helpful bilingual assistant. "
    "Reply in the same language as the user: Urdu for Urdu messages, English for English messages."
)


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


# ---------------------------------------------------------------- language ID
def _is_arabic_script(c: str) -> bool:
    o = ord(c)
    return (0x0600 <= o <= 0x06FF or 0x0750 <= o <= 0x077F or 0x08A0 <= o <= 0x08FF
            or 0xFB50 <= o <= 0xFDFF or 0xFE70 <= o <= 0xFEFF)


def script_counts(text: str):
    """(arabic-script letters, latin letters, all letters)."""
    ar = la = n = 0
    for c in text:
        if c.isalpha():
            n += 1
            if _is_arabic_script(c):
                ar += 1
            elif c.isascii():
                la += 1
    return ar, la, n


def urdu_ratio(text: str) -> float:
    ar, _, n = script_counts(text)
    return ar / n if n else 0.0


def detect_lang(text: str, thr: float = 0.5) -> str:
    """'ur' if most letters are Arabic-script, 'en' if most are Latin, else 'mixed'/'none'.

    Good enough for Urdu vs English (the only two languages in this project);
    it cannot tell Urdu from Persian/Arabic/Pashto, which prepare_sft_data handles separately.
    """
    ar, la, n = script_counts(text)
    if n == 0:
        return "none"
    if ar / n >= thr:
        return "ur"
    if la / n >= thr:
        return "en"
    return "mixed"


# Letters used by Pashto / Sindhi / Arabic-only text but not by standard Urdu.
NON_URDU_LETTERS = set("ټډړږښځڅڼۍې" "ڄڃڇڏڍڊڙڦڻ" "ة")


def looks_non_urdu_arabic_script(text: str, max_frac: float = 0.002) -> bool:
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return False
    bad = sum(c in NON_URDU_LETTERS for c in letters)
    return bad / len(letters) > max_frac


# ---------------------------------------------------------------- io
def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def write_json(path, obj):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def build_messages(user_text: str, system: str = SYSTEM_PROMPT):
    return [{"role": "system", "content": system}, {"role": "user", "content": user_text}]


def init_im_end_from_eot(model, tok):
    """Qwen2.5 *base* ships <|im_end|> with an untrained (tied) embedding row: it is identical to the rows of
    unused tokens. LoRA cannot change embeddings, so an SFT model built on it never learns to emit <|im_end|>
    and rambles until max_new_tokens. We copy the trained <|endoftext|> row into <|im_end|> (end of document ~
    end of turn), which gives LoRA a usable stop direction. Must be applied identically before training and
    before merging the adapter. Idempotent."""
    import torch
    emb = model.get_input_embeddings().weight
    eot, im_end = tok.convert_tokens_to_ids("<|endoftext|>"), tok.convert_tokens_to_ids("<|im_end|>")
    with torch.no_grad():
        emb[im_end].copy_(emb[eot])
        out = model.get_output_embeddings()
        if out is not None and out.weight.data_ptr() != emb.data_ptr():
            out.weight[im_end].copy_(out.weight[eot])
