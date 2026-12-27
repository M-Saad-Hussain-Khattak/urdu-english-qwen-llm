"""Stage 2: continual pre-training (next-token prediction) of Qwen2.5-0.5B on an Urdu/English mix.

The mix is controlled at the token level for a fixed budget:
  n_blocks = total_tokens // seq_len, of which round(urdu_frac * n_blocks) are Urdu blocks.
Urdu and English blocks are always taken as *prefixes* of data/cpt/{ur,en}_train.bin, so runs with
different ratios see nested subsets of the same data - the only variable is the ratio (RQ1).
Blocks are packed documents separated by <|endoftext|>; blocks are shuffled with a fixed seed.

Training is LoRA on all linear layers by default (--full_ft for full fine-tuning).
Eval loss is tracked separately on held-out Urdu and English text (eval_ur_loss / eval_en_loss).
Checkpoints go to <out_dir>/checkpoint-*; a rerun of the same command resumes automatically
(useful on Colab, where sessions disconnect).

Example (Colab T4):
  python -m src.train_cpt --urdu_frac 0.75 --total_tokens 10_000_000 --out_dir /content/drive/MyDrive/UrduLLM/runs/cpt_ur75
"""
import argparse
import glob
import json
import math
import os
import time

import numpy as np
import torch
from torch.utils.data import Dataset

from .common import BASE_MODEL, DATA, read_jsonl, seed_everything, write_json


class BlockDataset(Dataset):
    def __init__(self, blocks):
        self.blocks = blocks  # list of (memmap, start)

    def __len__(self):
        return len(self.blocks)

    def __getitem__(self, i):
        arr, start, L = self.blocks[i]
        ids = torch.from_numpy(np.asarray(arr[start:start + L], dtype=np.int64))
        return {"input_ids": ids, "labels": ids.clone(), "attention_mask": torch.ones_like(ids)}


def mixed_blocks(data_dir, urdu_frac, total_tokens, seq_len, seed, offset_tokens=0):
    """offset_tokens > 0 skips the blocks an earlier run with the same urdu_frac already used
    (continued pre-training on unseen data)."""
    ur = np.memmap(os.path.join(data_dir, "ur_train.bin"), dtype=np.uint32, mode="r")
    en = np.memmap(os.path.join(data_dir, "en_train.bin"), dtype=np.uint32, mode="r")
    n_prev = offset_tokens // seq_len
    o_ur = int(round(urdu_frac * n_prev))
    o_en = n_prev - o_ur
    n_total = total_tokens // seq_len
    n_ur = int(round(urdu_frac * n_total))
    n_en = n_total - n_ur
    if (o_ur + n_ur) * seq_len > len(ur) or (o_en + n_en) * seq_len > len(en):
        raise ValueError(f"not enough tokens: need ur={n_ur * seq_len:,} (have {len(ur):,}), "
                         f"en={n_en * seq_len:,} (have {len(en):,}). Re-run prepare_cpt_data with more tokens.")
    blocks = ([(ur, (o_ur + i) * seq_len, seq_len) for i in range(n_ur)] +
              [(en, (o_en + i) * seq_len, seq_len) for i in range(n_en)])
    order = np.random.RandomState(seed).permutation(len(blocks))
    return [blocks[i] for i in order], n_ur, n_en


def eval_blocks(tok, path, seq_len, n_blocks):
    eot = tok.convert_tokens_to_ids("<|endoftext|>")
    ids = []
    for r in read_jsonl(path):
        ids.extend(tok(r["text"], add_special_tokens=False)["input_ids"] + [eot])
        if len(ids) >= seq_len * n_blocks:
            break
    arr = np.asarray(ids[: (len(ids) // seq_len) * seq_len], dtype=np.uint32)
    return BlockDataset([(arr, i * seq_len, seq_len) for i in range(min(n_blocks, len(arr) // seq_len))])


def last_checkpoint(out_dir):
    cks = sorted(glob.glob(os.path.join(out_dir, "checkpoint-*")), key=lambda p: int(p.rsplit("-", 1)[1]))
    return cks[-1] if cks else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_model", default=BASE_MODEL)
    ap.add_argument("--data_dir", default=os.path.join(DATA, "cpt"))
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--urdu_frac", type=float, default=0.75)
    ap.add_argument("--total_tokens", type=int, default=10_000_000)
    ap.add_argument("--offset_tokens", type=int, default=0,
                    help="skip the data a previous run (same urdu_frac) already used, e.g. 10_000_000")
    ap.add_argument("--seq_len", type=int, default=1024)
    ap.add_argument("--micro_bs", type=int, default=2)    # 4 x 1024 OOMs on a 16 GB T4 (151k-vocab logits)
    ap.add_argument("--grad_accum", type=int, default=16)  # effective batch 32 x 1024 tokens
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--warmup_ratio", type=float, default=0.03)
    ap.add_argument("--lora_r", type=int, default=64)
    ap.add_argument("--lora_alpha", type=int, default=128)
    ap.add_argument("--lora_dropout", type=float, default=0.05)
    ap.add_argument("--full_ft", action="store_true", help="full fine-tuning instead of LoRA")
    ap.add_argument("--eval_blocks", type=int, default=64, help="1024-token blocks per eval language")
    ap.add_argument("--eval_steps", type=int, default=50)
    ap.add_argument("--save_steps", type=int, default=50)
    ap.add_argument("--max_steps", type=int, default=-1, help="debug override")
    ap.add_argument("--grad_ckpt", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    from peft import LoraConfig, get_peft_model
    from transformers import (AutoModelForCausalLM, AutoTokenizer, Trainer, TrainerCallback,
                              TrainingArguments, default_data_collator)

    seed_everything(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    cuda = torch.cuda.is_available()
    bf16 = cuda and torch.cuda.is_bf16_supported() and "T4" not in torch.cuda.get_device_name(0)
    fp16 = cuda and not bf16

    tok = AutoTokenizer.from_pretrained(args.base_model)
    train_ds_blocks, n_ur, n_en = mixed_blocks(args.data_dir, args.urdu_frac, args.total_tokens, args.seq_len,
                                              args.seed, args.offset_tokens)
    train_ds = BlockDataset(train_ds_blocks)
    eval_ds = {"ur": eval_blocks(tok, os.path.join(args.data_dir, "ur_val.jsonl"), args.seq_len, args.eval_blocks),
               "en": eval_blocks(tok, os.path.join(args.data_dir, "en_val.jsonl"), args.seq_len, args.eval_blocks)}
    print(f"train blocks: {len(train_ds):,} (urdu {n_ur:,} / english {n_en:,}), "
          f"eval blocks ur={len(eval_ds['ur'])} en={len(eval_ds['en'])}", flush=True)

    model = AutoModelForCausalLM.from_pretrained(args.base_model, dtype=torch.float32, attn_implementation="sdpa")
    if args.full_ft:
        trainable = sum(p.numel() for p in model.parameters())
    else:
        cfg = LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout, bias="none",
                         task_type="CAUSAL_LM",
                         target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
        model = get_peft_model(model, cfg)
        model.print_trainable_parameters()
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if args.grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if not args.full_ft:
            model.enable_input_require_grads()

    tokens_per_step = args.micro_bs * args.grad_accum * args.seq_len
    steps = math.ceil(len(train_ds) / (args.micro_bs * args.grad_accum))
    print(f"tokens/step {tokens_per_step:,}, optimizer steps {steps}", flush=True)

    class Throughput(TrainerCallback):
        def __init__(self):
            self.t0 = None
            self.s0 = 0

        def on_step_begin(self, a, state, control, **kw):
            if self.t0 is None:
                self.t0, self.s0 = time.time(), state.global_step

        def on_log(self, a, state, control, logs=None, **kw):
            if logs is None or self.t0 is None:
                return
            ds = state.global_step - self.s0
            if ds > 0:
                tps = ds * tokens_per_step / (time.time() - self.t0)
                logs["tokens_per_sec"] = round(tps, 1)
                logs["tokens_seen"] = state.global_step * tokens_per_step
                for k in ("eval_ur_loss", "eval_en_loss"):
                    if k in logs:
                        logs[k.replace("loss", "ppl")] = round(math.exp(logs[k]), 3)
            # keep a log file that survives disconnects
            with open(os.path.join(args.out_dir, "log_history.jsonl"), "a", encoding="utf-8") as f:
                f.write(json.dumps(dict(logs, step=state.global_step)) + "\n")

    targs = TrainingArguments(
        output_dir=args.out_dir,
        per_device_train_batch_size=args.micro_bs,
        per_device_eval_batch_size=args.micro_bs,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=args.warmup_ratio,  # float in [0,1) = ratio (transformers>=5)
        weight_decay=0.0,
        max_grad_norm=1.0,
        max_steps=args.max_steps if args.max_steps > 0 else steps,
        fp16=fp16,
        bf16=bf16,
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=2,
        report_to="none",
        dataloader_num_workers=2 if cuda else 0,
        seed=args.seed,
        remove_unused_columns=False,
    )
    trainer = Trainer(model=model, args=targs, train_dataset=train_ds, eval_dataset=eval_ds,
                      data_collator=default_data_collator, callbacks=[Throughput()])

    ck = last_checkpoint(args.out_dir)
    if ck:
        print("resuming from", ck, flush=True)
    else:
        # step-0 evaluation = the untouched base model on the same held-out sets
        m0 = trainer.evaluate()
        print("step 0:", m0, flush=True)
        with open(os.path.join(args.out_dir, "log_history.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps(dict(m0, step=0)) + "\n")
    t0 = time.time()
    trainer.train(resume_from_checkpoint=ck)
    final = trainer.evaluate()
    print("final:", final, flush=True)

    adapter_dir = os.path.join(args.out_dir, "final")
    trainer.save_model(adapter_dir)
    tok.save_pretrained(adapter_dir)
    write_json(os.path.join(args.out_dir, "log_history.json"), trainer.state.log_history)
    write_json(os.path.join(args.out_dir, "run_config.json"), dict(
        vars(args), n_urdu_blocks=n_ur, n_english_blocks=n_en, trainable_params=trainable,
        tokens_per_step=tokens_per_step, optimizer_steps=targs.max_steps, fp16=fp16, bf16=bf16,
        gpu=torch.cuda.get_device_name(0) if cuda else "cpu", train_seconds_this_session=time.time() - t0,
        final_eval=final))
    print("saved", adapter_dir)


if __name__ == "__main__":
    main()
